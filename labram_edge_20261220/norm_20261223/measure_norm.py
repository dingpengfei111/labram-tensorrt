import os
import sys
import numpy as np

from norm_env import ROOT, EDGE, OLD, GPU, FC1, SPEC, ROUND, inputs, launch, locked, read, save, sha
from analyze import quality


def folder(name):
    return {'smooth': OLD, 'plugin': FC1}.get(name, ROOT)


def engine(name):
    assert name in SPEC['arms']
    base = folder(name)
    plan = base / f'{name}.plan'
    receipt = read(base / f'{name}_build.json')
    assert sha(plan) == receipt['plan']
    if base == ROOT:
        assert receipt['library'] == sha(ROOT / 'libnorm.so')
    return plan


def scores(name):
    directory = folder(name)
    path = directory / f'{name}_bench.bin'
    record = read(directory / f'{name}_bench.json')
    assert sha(path) == record['files'][path.name] and record['plan'] == read(directory / f'{name}_build.json')['plan']
    return path


def execute(mode, name, tag):
    from base import windows
    locked()
    frames = np.load(inputs()[1], mmap_mode='r')
    library = ROOT / 'libnorm.so'
    if mode == 'repeat':
        cmd = EDGE / 'fc2_20261223/repeat'
        assert sha(cmd) == read(FC1 / 'paired_config.json')['executable']
        args = [str(cmd), str(frames.filename), str(frames.offset)]
        for arm in SPEC['arms']:
            args.extend([str(engine(arm)), str(scores(arm))])
    else:
        if mode == 'day':
            freeze = read(ROOT / 'freeze.json')
            assert freeze['name'] == name and freeze['plan'] == sha(engine(name)) and freeze['library'] == sha(library)
            assert freeze['protocol'] == sha(ROOT / 'protocol.json') and not SPEC['use_test']
            assert SPEC['development'] == read(EDGE / 'three_days/protocol.json')['development']
            frames = windows()
            assert sha(frames.filename) == read(EDGE / 'inputs.json')['signal']['sha256']
        assert mode in ['bench', 'profile', 'day'] and name in ['norm', 'corrected']
        assert sha(GPU / 'decoder') == read(OLD / 'smooth_bench.json')['decoder']
        args = [str(GPU / 'decoder'), str(engine(name)), mode, '1', str(frames.filename), str(frames.offset),
                str(len(frames)), str(ROOT / tag)]
    os.execve(args[0], args, dict(os.environ, LD_PRELOAD=str(library)))


def main(mode, name):
    tag = 'repeat' if mode == 'repeat' else f'{name}_{mode}'
    receipt = ROOT / f'{tag}.json'
    if receipt.exists():
        raise FileExistsError(tag)
    if mode == 'day':
        assert name == read(ROOT / 'freeze.json')['name']
        with (ROOT / 'day_started').open('x') as marker:
            marker.write(sha(ROOT / 'freeze.json'))
    os.environ.update(NORM_MODE=mode, NORM_ENGINE=name, NORM_TAG=tag)
    launch('measure_norm')
    if mode != 'repeat':
        values = np.fromfile(ROOT / f'{tag}.bin', np.float32).reshape(-1, 4)
        assert np.isfinite(values).all() and len(values) == {'day': 11641, 'bench': 240, 'profile': 12}[mode]
        if mode == 'profile':
            np.testing.assert_array_equal(values, np.fromfile(scores(name), np.float32).reshape(240, 4)[:12])
        if mode == 'bench':
            print(name, quality(values, np.load(ROUND / 'fp_rank.npz')['scores']))
    files = {path.name: sha(path) for path in ROOT.glob(tag + '.*') if path.suffix in ('.bin', '.csv')}
    save(receipt, dict(plan=sha(engine(name)) if name else None, library=sha(ROOT / 'libnorm.so'), files=files,
                       launch=read(ROOT / 'measure_norm_launch.json')))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        execute(os.environ['NORM_MODE'], os.environ['NORM_ENGINE'], os.environ['NORM_TAG'])
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '')
