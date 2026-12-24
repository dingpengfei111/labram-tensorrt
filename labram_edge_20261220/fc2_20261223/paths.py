import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
EDGE = ROOT.parent
GPU = EDGE / 'gpu_20261221'
OLD = EDGE / 'feasibility_20261223'
ROUND = EDGE / 'round2'
sys.path[:0] = [str(GPU), str(EDGE / 'three_days')]
from base import read, save, sha
import accelerator

SPEC = read(ROOT / 'protocol.json')
UUID = read(GPU / 'build_launch.json')['card']['uuid']


def folder(name):
    return {'input80': GPU, 'fp32': GPU, 'smooth': OLD}.get(name, ROOT)


def locked():
    os.fstat(int(os.environ['EXPERIMENT_GPU_LOCK_FD']))
    if os.environ['CUDA_VISIBLE_DEVICES'] != UUID:
        raise RuntimeError('Original benchmark GPU not available')


def launch(script):
    idle = accelerator.idle
    accelerator.idle = lambda card: card['uuid'] == UUID and idle(card)
    try:
        for attempt in range(30):
            try:
                return accelerator.run(script, ROOT)
            except RuntimeError as error:
                if str(error) != 'No free A100' or attempt == 29:
                    raise
                time.sleep(2)
    finally:
        accelerator.idle = idle
