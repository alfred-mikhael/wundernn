"""Quantize and benchmark the packed GRU/FiLM pair on one CPU core.

Run from the starterpack directory with --source pointing to the FP32 ONNX
export. Calibration and evaluation use disjoint complete validation sequences.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
from onnxruntime.quantization import (
    CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static,
)

from models.data import load_batch
from utils import DataPoint, GlobalAccumulator, WARMUP


class StreamingGraph:
    """Run a streaming graph with prebound FP32 state and prediction buffers."""

    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        shapes = {x.name: tuple(x.shape) for x in self.session.get_inputs()}
        self.features = np.empty(shapes.pop('features'), np.float32)
        self.prediction = np.empty((1, 1, 2), np.float32)
        self.states = [{n: np.zeros(s, np.float32) for n, s in shapes.items()} for _ in range(2)]
        self.bindings = [self.bind(slot) for slot in range(2)]
        self.sequence, self.slot = None, 0

    def bind(self, slot):
        binding = self.session.io_binding()
        binding.bind_cpu_input('features', self.features)
        for name, array in self.states[slot].items():
            binding.bind_cpu_input(name, array)
        outputs = dict(prediction=self.prediction,
                       **{'next_'+n: a for n, a in self.states[1-slot].items()})
        for name, array in outputs.items():
            binding.bind_output(name, 'cpu', 0, np.float32, array.shape, array.ctypes.data)
        return binding

    def reset(self, sequence):
        self.sequence, self.slot = sequence, 0
        for array in self.states[0].values():
            array.fill(0)

    def predict(self, point):
        if point.seq_ix != self.sequence:
            self.reset(point.seq_ix)
        self.features[0, 0] = point.state
        self.session.run_with_iobinding(self.bindings[self.slot])
        self.slot = 1-self.slot
        return self.prediction[0, 0].copy() if point.need_prediction else None


class CalibrationSamples(CalibrationDataReader):
    def __init__(self, samples):
        self.samples = samples
        self.rewind()

    def rewind(self):
        self.iterator = iter(self.samples)

    def get_next(self):
        return next(self.iterator, None)


def collect_calibration(source, groups):
    stream, samples = StreamingGraph(source), []
    with pq.ParquetFile('datasets/valid.parquet') as parquet:
        for group in groups:
            features = load_batch(parquet, [group], True)[0][0]
            stream.reset(group)
            for step, row in enumerate(features):
                if step < 100 or step % 25 == 0:
                    feed = {n: a.copy() for n, a in stream.states[stream.slot].items()}
                    feed['features'] = row.reshape(1, 1, -1).copy()
                    samples.append(feed)
                stream.predict(DataPoint(group, step, False, row))
            print('Calibration sequence', group, flush=True)
    return samples


def graph_summary(path):
    model = onnx.load(path)
    onnx.checker.check_model(model)
    counts = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0)+1
    return dict(bytes=path.stat().st_size, operators=counts,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def quantize_variants(source, output, samples):
    matmuls = [n.name for n in onnx.load(source).graph.node if n.op_type == 'MatMul']
    selections = dict(all=matmuls, large=matmuls[:3], input=matmuls[:1], recurrent=matmuls[1:2])
    paths, reports = {}, {}
    for method in ('dynamic', 'static'):
        for selection, nodes in selections.items():
            name = f'{method}_{selection}'
            path = output/f'{name}.onnx'
            try:
                kwargs = dict(op_types_to_quantize=['MatMul'], nodes_to_quantize=nodes,
                              weight_type=QuantType.QInt8, per_channel=False)
                if method == 'dynamic':
                    quantize_dynamic(source, path, **kwargs)
                else:
                    quantize_static(source, path, CalibrationSamples(samples), **kwargs,
                                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8)
                report = graph_summary(path)
                stream = StreamingGraph(path)
                stream.predict(DataPoint(-1, 0, True, np.zeros(112, np.float32)))
                paths[name], reports[name] = path, report
                print('Converted', name, flush=True)
            except Exception as error:
                reports[name] = dict(error=repr(error))
                print('Conversion failed', name, repr(error), flush=True)
    return paths, reports


def server_reference():
    path = Path('submissions/gru_ema_std/solution.py')
    spec = importlib.util.spec_from_file_location('server_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


def quantize_refinements(source, output):
    """Test finer weight scales and reduced range for AVX2 integer kernels."""
    nodes = [n.name for n in onnx.load(source).graph.node if n.op_type == 'MatMul'][:3]
    paths, reports = {}, {}
    for per_channel, reduce_range in ((True, False), (False, True), (True, True)):
        suffix = ('_per_channel' if per_channel else '')+('_reduced' if reduce_range else '')
        name = 'dynamic_large'+suffix
        path = output/f'{name}.onnx'
        quantize_dynamic(source, path, op_types_to_quantize=['MatMul'], nodes_to_quantize=nodes,
                         weight_type=QuantType.QInt8, per_channel=per_channel, reduce_range=reduce_range)
        reports[name] = graph_summary(path)
        reports[name].update(per_channel=per_channel, reduce_range=reduce_range)
        try:
            stream = StreamingGraph(path)
            stream.predict(DataPoint(-1, 0, True, np.zeros(112, np.float32)))
            paths[name] = path
        except Exception as error:
            reports[name]['error'] = repr(error)
            print('Unsupported refinement', name, repr(error), flush=True)
    return paths, reports


def measure_block(stream, features, group, start, predictions):
    wall, cpu = time.perf_counter(), time.process_time()
    for step in range(start, start+500):
        value = stream.predict(DataPoint(group, step, step >= WARMUP, features[step]))
        if step < WARMUP:
            assert value is None
        else:
            assert value.shape == (2,) and value.dtype == np.float32
            predictions[step] = value
    return dict(wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu)


def evaluate_group(streams, features, group, samples):
    predictions = {name: np.zeros((len(features), 2), np.float32) for name in streams}
    names = list(streams)
    for start in range(0, len(features), 500):
        shift = start//500 % len(names)
        order = names[shift:]+names[:shift]
        if start//500 % 2:
            order.reverse()
        timings = {n: measure_block(streams[n], features, group, start, predictions[n]) for n in order}
        samples.append(dict(group=group, start=start, timings=timings))
    for name, stream in streams.items():
        repeated = np.zeros_like(predictions[name])
        measure_block(stream, features, -group-100, 0, repeated)
        np.testing.assert_array_equal(repeated[:500], predictions[name][:500])
    return predictions


def benchmark(paths, groups):
    streams = {name: StreamingGraph(path) for name, path in paths.items()}
    streams['reference'] = server_reference()
    scores = {name: GlobalAccumulator() for name in paths}
    errors, samples = {name: [] for name in paths}, []
    with pq.ParquetFile('datasets/valid.parquet') as parquet:
        for group in groups:
            features, targets, masks = load_batch(parquet, [group], True)
            predictions = evaluate_group(streams, features[0], group, samples)
            for name, accumulator in scores.items():
                prediction = predictions[name]
                valid = bool(np.isfinite(prediction[WARMUP:]).all())
                if valid:
                    accumulator.add(targets[0], prediction, masks[0])
                delta = prediction[WARMUP:]-predictions['fp32'][WARMUP:]
                errors[name].append(dict(group=group, finite=valid,
                    max_absolute_error=float(np.max(np.abs(delta))) if valid else None,
                    rmse=float(np.sqrt(np.mean(delta**2))) if valid else None))
            print('Evaluated', group, {n: round(a.result()['weighted_pearson'], 6)
                  for n, a in scores.items() if a.blocks_seen}, flush=True)
    us = {n: sum(s['timings'][n]['wall_seconds'] for s in samples)/(len(groups)*20000)*1e6
          for n in streams}
    return dict(groups=groups, rows_per_model=len(groups)*20000, onnxruntime_version=ort.__version__,
        statistics={n: dict(us_per_row=v, estimated_server_minutes=46*v/us['reference'])
                    for n, v in us.items()},
        scores={n: a.result() if a.blocks_seen == len(groups) else None for n, a in scores.items()},
        errors=errors, samples=samples, reset_repeatability_warmup_shape_dtype_checks='passed',
        note='One CPU core/thread, alternating 500-row windows. Server minutes calibrated to '
             'recorded 46-minute reference, not measured on server; excludes loading and scoring.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('analysis/gru_ensemble_optimization/film_pair/int8'))
    parser.add_argument('--groups', nargs='+', type=int, default=[0, 936, 1872])
    parser.add_argument('--variants', nargs='+', help='Benchmark existing variants instead of converting')
    parser.add_argument('--refine', action='store_true', help='Compare per-channel and reduced-range INT8')
    parser.add_argument('--report', default='screening.json')
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    args.output.mkdir(parents=True, exist_ok=True)
    calibration_groups = [1, 937, 1871]
    assert not set(calibration_groups).intersection(args.groups)
    if args.refine:
        if args.variants:
            parser.error('--refine and --variants are mutually exclusive')
        paths, conversions = quantize_refinements(args.source, args.output)
    elif args.variants:
        paths = {name: args.output/f'{name}.onnx' for name in args.variants}
        conversions = {name: graph_summary(path) for name, path in paths.items()}
    else:
        samples = collect_calibration(args.source, calibration_groups)
        paths, conversions = quantize_variants(args.source, args.output, samples)
        (args.output/'conversions.json').write_text(json.dumps(conversions, indent=2)+'\n')
    report = benchmark(dict(fp32=args.source, **paths), args.groups)
    report.update(conversions=conversions, calibration_groups=calibration_groups,
                  source=graph_summary(args.source))
    (args.output/args.report).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('samples', 'conversions')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
