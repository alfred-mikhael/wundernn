"""Compare compiled BF16/FP32 with the optimized ONNX pair on real sequences.

Run from the starterpack root. On the scoring CPU, use the same command; the
compiler generates code for that CPU. Local AVX2 timings are not BF16 server
projections. --save-samples creates a portable NPZ for --samples on the server.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from analysis.gru_ensemble_optimization.bf16_runtime import PredictionModel
from analysis.gru_ensemble_optimization.int8_benchmark import StreamingGraph, evaluate_group
from models.data import load_batch
from utils import GlobalAccumulator, WARMUP


def load_sequences(args):
    if args.samples:
        with np.load(args.samples) as saved:
            return [(int(g), saved[f'x_{g}'], saved[f'y_{g}'], saved[f'm_{g}']) for g in saved['groups']]
    with pq.ParquetFile('datasets/valid.parquet') as parquet:
        sequences = [(g, *(x[0] for x in load_batch(parquet, [g], True))) for g in args.groups]
    if args.save_samples:
        arrays = {f'{key}_{g}': x for g, *values in sequences for key, x in zip(('x', 'y', 'm'), values)}
        np.savez_compressed(args.save_samples, groups=np.array(args.groups), **arrays)
    return sequences


def make_streams(directory, backend, include_fp32=True):
    streams = dict(onnx_fp32=StreamingGraph(directory.parent/'int8/fp32.onnx'))
    initialization = {}
    for precision in (('fp32', 'bf16') if include_fp32 else ('bf16',)):
        start = time.perf_counter()
        streams[precision] = PredictionModel(directory, precision, backend)
        initialization[precision] = time.perf_counter()-start
    return streams, initialization


def evaluate(streams, sequences):
    scores = {name: GlobalAccumulator() for name in streams}
    errors, samples = {name: [] for name in streams}, []
    for group, features, targets, mask in sequences:
        predictions = evaluate_group(streams, features, group, samples)
        for name, accumulator in scores.items():
            accumulator.add(targets, predictions[name], mask)
            delta = predictions[name][WARMUP:]-predictions['onnx_fp32'][WARMUP:]
            errors[name].append(dict(group=group, max_absolute_error=float(np.max(np.abs(delta))),
                                     rmse=float(np.sqrt(np.mean(delta**2)))))
        print('Evaluated', group, {n: a.result()['weighted_pearson'] for n, a in scores.items()}, flush=True)
    rows = sum(len(x) for _, x, _, _ in sequences)
    times = {name: sum(s['timings'][name]['wall_seconds'] for s in samples)/rows*1e6 for name in streams}
    return dict(scores={n: a.result() for n, a in scores.items()}, errors=errors,
                us_per_row=times, timing_samples=samples, rows_per_model=rows,
                reset_repeatability_warmup_shape_dtype_checks='passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('analysis/gru_ensemble_optimization/film_pair/bf16'))
    parser.add_argument('--backend', choices=['compiled', 'scripted', 'eager'], default='compiled')
    parser.add_argument('--groups', type=int, nargs='+', default=[0, 936, 1872])
    parser.add_argument('--samples', type=Path)
    parser.add_argument('--save-samples', type=Path)
    parser.add_argument('--report', default='validation.json')
    parser.add_argument('--skip-compiled-fp32', action='store_true')
    parser.add_argument('--probe', action='store_true', help='Initialize and warm up only; use ONEDNN_VERBOSE=1 to inspect kernels')
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    streams, initialization = make_streams(args.directory, args.backend, not args.skip_compiled_fp32)
    if args.probe:
        print(json.dumps(dict(initialization_seconds=initialization, torch_version=torch.__version__)))
        return
    sequences = load_sequences(args)
    report = evaluate(streams, sequences)
    cpu = Path('/proc/cpuinfo').read_text()
    report.update(groups=[g for g, *_ in sequences], backend=args.backend,
                  torch_version=torch.__version__, initialization_seconds=initialization,
                  cpu_model=next(line for line in cpu.splitlines() if line.startswith('model name')),
                  avx512_bf16='avx512_bf16' in cpu,
                  note='Local measurements only. No CPU-to-CPU projection for BF16. '
                       'BF16 operands and output for three large BMMs; all persistent state and other math FP32.')
    (args.directory/args.report).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'timing_samples'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
