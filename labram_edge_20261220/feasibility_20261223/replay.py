import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
GPU = ROOT.parent / 'gpu_20261221'
sys.path.insert(0, str(ROOT.parent / 'three_days'))
from base import EDGE, read, save, sha, windows
from accelerator import run


def worker():
    os.fstat(int(os.environ['EXPERIMENT_GPU_LOCK_FD']))
    name, mode = os.environ['TRIAL'].split('_')
    assert name in ('fp32', 'input80', 'smooth') and mode in ('bench', 'day')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == read(GPU / 'build_launch.json')['card']['uuid']
    folder = ROOT if name == 'smooth' else GPU
    plan = folder / f'{name}.plan'
    assert sha(plan) == read(folder / f'{name}_build.json')['plan']
    assert sha(GPU / 'decoder') == read(GPU / 'input80_bench_1.json')['config']['binary']
    frames = windows() if mode == 'day' else np.load(GPU / 'screen.npy', mmap_mode='r')
    expected = read(EDGE / 'inputs.json')['signal']['sha256'] if mode == 'day' else read(GPU / 'models.json')['screen']
    assert sha(frames.filename) == expected and frames.flags.c_contiguous and np.isfinite(frames).all()
    prefix = ROOT / os.environ['TRIAL']
    args = [str(GPU / 'decoder'), str(plan), mode, '1', str(frames.filename), str(frames.offset), str(len(frames)), str(prefix)]
    os.execv(args[0], args)


def replay():
    export = read(ROOT / 'export.json')
    assert export['config'] == sha(ROOT / 'engine_protocol.json')
    assert export['digest'] == read(ROOT / 'smooth_build.json')['source'] == sha(ROOT / 'smooth.onnx')
    for trial in ['fp32_bench', 'input80_bench', 'smooth_bench', 'smooth_day']:
        name, mode = trial.split('_')
        if mode == 'day':
            for baseline in ['fp32', 'input80']:
                assert (ROOT / f'{baseline}_bench.bin').read_bytes() == (GPU / f'{baseline}_bench_1.bin').read_bytes()
        os.environ['TRIAL'] = trial
        run('replay', ROOT)
        outputs = np.fromfile(ROOT / f'{trial}.bin', np.float32).reshape(-1, 4)
        assert len(outputs) == (11641 if mode == 'day' else 240) and np.isfinite(outputs).all()
        folder = ROOT if name == 'smooth' else GPU
        files = {path.name: sha(path) for path in ROOT.glob(f'{trial}.*') if path.suffix in ('.bin', '.csv')}
        save(ROOT / f'{trial}.json', dict(launch=read(ROOT / 'replay_launch.json'), files=files, plan=sha(folder / f'{name}.plan'),
             decoder=sha(GPU / 'decoder'), followup=sha(ROOT / 'engine_protocol.json')))
        print(trial, len(outputs), flush=True)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        worker()
    else:
        replay()
