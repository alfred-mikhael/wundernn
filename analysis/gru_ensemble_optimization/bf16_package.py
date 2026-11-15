"""Build a portable benchmark archive; this is not a competition submission."""
import json
from pathlib import Path
import zipfile

import numpy as np
import pyarrow.parquet as pq
import torch

from models.data import load_batch


def main():
    root = Path('analysis/gru_ensemble_optimization')
    model_dir = root/'film_pair/bf16'
    samples = model_dir/'samples.npz'
    with pq.ParquetFile('datasets/valid.parquet') as parquet:
        x, y, mask = load_batch(parquet, [1257], True)
    np.savez_compressed(samples, groups=np.array([1257]), x_1257=x[0], y_1257=y[0], m_1257=mask[0])
    command = 'python -m analysis.gru_ensemble_optimization.bf16_benchmark --skip-compiled-fp32'
    metadata = dict(
        purpose='CPU benchmark bundle, not a submission; includes one complete validation sequence',
        tested_torch_version=torch.__version__,
        dependencies=['torch (export-compatible version)', 'numpy', 'onnx', 'onnxruntime', 'pyarrow', 'tqdm'],
        compiler='C++ toolchain required for compiled mode; scripted mode does not need compilation',
        target='AMD EPYC 9224; verify avx512_bf16 is exposed to the process',
        kernel_probe='ONEDNN_VERBOSE=1 '+command+' --probe',
        benchmark=command+' --samples samples.npz --report server.json',
        scripted_benchmark=command+' --backend scripted --samples samples.npz --report server_scripted.json',
        interpretation='Compare bf16 and onnx_fp32 us_per_row. On the scoring CPU only, '
            'us_per_row * 39.4 / 60 gives processing minutes for 39.4M rows; add initialization and other overhead. '
            'Look for an actual BF16 kernel in the probe log; a CPU flag alone does not verify dispatch.',
    )
    files = [root/name for name in ('bf16_runtime.py', 'bf16_ops.py', 'bf16_benchmark.py', 'int8_benchmark.py')]
    files += [Path('models/data.py'), Path('utils.py'), root/'film_pair/int8/fp32.onnx']
    files += [model_dir/name for name in ('bf16.pt2', 'bf16.pt', 'export.json')]
    archive = model_dir/'server_benchmark.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, str(path))
        bundle.write(samples, 'samples.npz')
        bundle.writestr('benchmark.json', json.dumps(metadata, indent=2)+'\n')
    print(archive, archive.stat().st_size, flush=True)
    submission = Path('submissions/gru_film_lag_profile_bf16_submission.zip')
    submission.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(submission, 'w', zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(root/'bf16_runtime.py', 'solution.py')
        bundle.write(model_dir/'bf16.pt', 'bf16.pt')
    print(submission, submission.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
