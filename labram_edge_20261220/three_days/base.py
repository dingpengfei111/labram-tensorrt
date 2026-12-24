import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
EDGE = OUT.parent
sys.path.insert(0, str(EDGE))
from source import HOME, LAB, sha, save, windows


def read(path):
    return json.loads(Path(path).read_text())


def artifact(name):
    if name in ('fp', 'pc'):
        return EDGE / f'd32_{name}.onnx'
    return OUT / f'{name}.onnx'


def validate():
    models = read(EDGE / 'd32_pc.json')
    for name, key in [('pc', 'sha256'), ('fp', 'source')]:
        if sha(artifact(name)) != models[key]:
            raise ValueError(name)
    if sha(windows().filename) != read(EDGE / 'inputs.json')['signal']['sha256']:
        raise ValueError('Signal digest mismatch')
    if read(EDGE / 'd32_export.json')['acceptance'] != read(EDGE / 'd48_export.json')['acceptance']:
        raise ValueError('Data split mismatch')


def dev_ids(full):
    dev = np.load(EDGE / 'dev.npz')
    if full:
        return np.arange(len(dev['labels']))
    generator = np.random.default_rng(12202026)
    return np.concatenate([generator.choice(np.flatnonzero(dev['records'] == record), 128, replace=False)
                           for record in range(7)])
