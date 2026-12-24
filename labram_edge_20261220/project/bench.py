import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'norm_20261223'))
import norm_env
from norm_env import EDGE, GPU, OLD, FC1, inputs, read, sha, save, locked

NORM = norm_env.ROOT
SPEC = read(ROOT / 'protocol.json')
PLANS = {'input80': GPU, 'smooth': OLD, 'plugin': FC1, 'norm': NORM}
assert list(PLANS) == SPEC['arms'] and SPEC['candidate'] == 'norm' and not SPEC['use_test']


def collect():
    locked()
    frames = np.load(inputs()[1], mmap_mode='r')
    assert frames.shape == (240, 128, 200) and frames.flags.c_contiguous and frames.dtype == np.float32
    binary = EDGE / 'fc2_20261223/repeat'
    library = NORM / 'libnorm.so'
    assert sha(binary) == read(FC1 / 'paired_config.json')['executable']
    assert sha(library) == read(NORM / 'freeze.json')['library']
    args = [str(binary), str(frames.filename), str(frames.offset)]
    for name, folder in PLANS.items():
        plan = folder / f'{name}.plan'
        directory = OLD if name == 'input80' else folder
        gold = directory / f'{name}_bench.bin'
        receipt = read(directory / f'{name}_bench.json')
        assert sha(plan) == receipt['plan'] == read(folder / f'{name}_build.json')['plan']
        assert sha(gold) == receipt['files'][gold.name] and gold.stat().st_size == 240 * 4 * 4
        args.extend([str(plan), str(gold)])
    os.execve(args[0], args, dict(os.environ, LD_PRELOAD=str(library)))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        collect()
    else:
        if any((ROOT / name).exists() for name in ('repeat.csv', 'run.json')):
            raise FileExistsError('Frozen report exists; use a new sibling directory for another run')
        paths = norm_env.setup_fusion.paths
        paths.ROOT = ROOT
        paths.launch('bench')
        save(ROOT / 'run.json', dict(launch=read(ROOT / 'bench_launch.json'), csv=sha(ROOT / 'repeat.csv'),
             binary=sha(EDGE / 'fc2_20261223/repeat'), library=sha(NORM / 'libnorm.so'), frames=sha(inputs()[1]),
             plans={name: sha(folder / f'{name}.plan') for name, folder in PLANS.items()}))
