import argparse
import os
import subprocess
import sys

import numpy as np

from paths import EDGE, GPU, OLD, ROOT, SPEC, folder, launch, locked, read, save, sha
from base import windows


def execute():
    locked()
    name, mode, tag = (os.environ[key] for key in ('ENGINE', 'MODE', 'TAG'))
    plan = folder(name) / f'{name}.plan'
    assert sha(plan) == read(folder(name) / f'{name}_build.json')['plan']
    assert sha(GPU / 'decoder') == read(OLD / 'smooth_bench.json')['decoder']
    frames = windows() if mode == 'day' else np.load(GPU / 'screen.npy', mmap_mode='r')
    expected = read(EDGE / 'inputs.json')['signal']['sha256'] if mode == 'day' else read(GPU / 'models.json')['screen']
    assert sha(frames.filename) == expected and frames.flags.c_contiguous and np.isfinite(frames).all()
    if mode == 'day':
        assert read(ROOT / 'freeze.json')['name'] == name and read(ROOT / 'freeze.json')['plan'] == sha(plan)
    args = [str(GPU / 'decoder'), str(plan), mode, '1', str(frames.filename), str(frames.offset), str(len(frames)), str(ROOT / tag)]
    os.execv(args[0], args)


def measure(name, mode, suffix):
    tag = f'{name}_{mode}{suffix}'
    print('start', tag, flush=True)
    os.environ.update(ENGINE=name, MODE=mode, TAG=tag)
    receipt = ROOT / f'{tag}.json'
    plan = sha(folder(name) / f'{name}.plan')
    if receipt.exists():
        record = read(receipt)
        assert record['plan'] == plan and all(sha(ROOT / path) == digest for path, digest in record['files'].items())
        return
    if mode == 'profile':
        subprocess.run(['nsys', 'profile', '--sample=none', '--cpuctxsw=none', '--trace=cuda,nvtx', '--cuda-graph-trace=node',
                        '--capture-range=cudaProfilerApi', '--capture-range-end=stop', '--output=' + tag,
                        sys.executable, '-B', __file__, 'capture'], check=True, cwd=ROOT)
        subprocess.run(['nsys', 'export', '--type', 'sqlite', '--output', tag + '.sqlite', tag + '.nsys-rep'], check=True, cwd=ROOT)
    else:
        launch('measure')
    scores = np.fromfile(ROOT / f'{tag}.bin', np.float32).reshape(-1, 4)
    assert len(scores) == {'day': 11641, 'profile': 12, 'bench': 240}[mode] and np.isfinite(scores).all()
    if mode == 'profile' or (mode == 'bench' and suffix):
        reference = np.fromfile(ROOT / f'{name}_bench.bin', np.float32).reshape(-1, 4)
        np.testing.assert_array_equal(scores, reference[:len(scores)])
    if mode == 'bench' and name in ['fp32', 'input80', 'smooth']:
        np.testing.assert_array_equal(scores, np.fromfile(OLD / f'{name}_bench.bin', np.float32).reshape(-1, 4))
    files = {path.name: sha(path) for path in ROOT.glob(tag + '.*') if path.suffix in ('.csv', '.bin', '.sqlite', '.nsys-rep')}
    save(receipt, dict(plan=plan, files=files, decoder=sha(GPU / 'decoder'), launch=read(ROOT / 'measure_launch.json')))
    print('done', tag, flush=True)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        execute()
    elif sys.argv[1:] == ['capture']:
        launch('measure')
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument('mode', choices=['bench', 'profile', 'day'])
        parser.add_argument('names', nargs='*', default=SPEC['arms'])
        parser.add_argument('--suffix', default='')
        args = parser.parse_args()
        for engine in args.names:
            measure(engine, args.mode, args.suffix)
