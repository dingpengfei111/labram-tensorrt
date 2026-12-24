import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
HOME = ROOT.parent
LAB = HOME / 'labram_serving_gemm_20261209_retry1'
CONFIG = json.loads((LAB / 'protocol.json').read_text())
RUNS = HOME / 'depth_scale_sweep_20261129/runs'


def sha(path):
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def windows():
    signal = np.load(CONFIG['signal'], mmap_mode='r')
    if signal.shape != (11641, 128, 200) or signal.dtype != np.float32:
        raise ValueError('Unexpected development signal')
    return signal


def checkpoint(depth):
    best = json.loads((RUNS / f'atom_h_d{depth}/best.json').read_text())
    return Path(best['checkpoint'])


def prepare():
    import torch

    receipt = json.loads((LAB / 'input_receipt.json').read_text())
    for name in ('reference', 'signal', 'checkpoint'):
        if sha(CONFIG[name]) != receipt[CONFIG[name]]['sha256']:
            raise ValueError(name)
    reference = torch.load(CONFIG['reference'], map_location='cpu', weights_only=True)
    records = reference['record'].numpy()
    generator = np.random.default_rng(20261220)
    ids = np.concatenate([generator.choice(np.flatnonzero(records == record), 64, replace=False)
                          for record in np.unique(records)])
    generator.shuffle(ids)
    np.savez(ROOT / 'dev.npz', labels=reference['y'].numpy(), records=records,
             rest=reference['baseline'].argmax(1).numpy() == 4, sample=ids)
    save(ROOT / 'inputs.json', {key: receipt[CONFIG[key]] for key in ('reference', 'signal', 'checkpoint')})


if __name__ == '__main__':
    prepare()
