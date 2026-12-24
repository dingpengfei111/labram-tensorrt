import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / 'fusion_20261223'
sys.path.insert(0, str(ROOT.parent / 'fc2_20261223'))
import paths
from paths import EDGE, GPU, OLD, locked, read, save, sha
from base import windows

SPEC = read(ROOT / 'protocol.json')


def validate():
    report = read(FUSION / 'audit.json')
    assert report['screen_pass'] and not SPEC['use_test']
    assert SPEC['development'] == read(EDGE / 'three_days/protocol.json')['development']
    assert SPEC['plan'] == report['plan'] == sha(FUSION / 'plugin.plan')
    assert SPEC['library'] == report['library'] == sha(FUSION / 'libfc1.so')
    assert sha(GPU / 'decoder') == read(OLD / 'smooth_bench.json')['decoder']
    return dict(protocol=sha(ROOT / 'protocol.json'), audit=sha(FUSION / 'audit.json'), decoder=sha(GPU / 'decoder'),
                script=sha(ROOT / 'accept.py'), plan=SPEC['plan'], library=SPEC['library'])


def execute():
    locked()
    assert validate() == read(ROOT / 'freeze.json')
    frames = windows()
    assert sha(frames.filename) == read(EDGE / 'inputs.json')['signal']['sha256'] and frames.flags.c_contiguous
    args = [str(GPU / 'decoder'), str(FUSION / 'plugin.plan'), 'day', '1', str(frames.filename), str(frames.offset),
            str(len(frames)), str(ROOT / 'plugin_day')]
    os.execve(args[0], args, dict(os.environ, LD_PRELOAD=str(FUSION / 'libfc1.so')))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        execute()
    else:
        if (ROOT / 'freeze.json').exists() or (ROOT / 'plugin_day.bin').exists():
            raise FileExistsError('Acceptance already started')
        save(ROOT / 'freeze.json', validate())
        paths.ROOT = ROOT
        paths.launch('accept')
        save(ROOT / 'receipt.json', dict(freeze=sha(ROOT / 'freeze.json'), scores=sha(ROOT / 'plugin_day.bin'),
             launch=sha(ROOT / 'accept_launch.json')))
