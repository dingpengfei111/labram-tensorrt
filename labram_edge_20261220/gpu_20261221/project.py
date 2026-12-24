from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/'three_days'
SECOND = ROOT.parent/'round2'
sys.path.insert(0, str(PREV))
from base import EDGE, read, save, sha, validate, windows

SPEC = read(ROOT/'protocol.json')


def ranking():
    data = np.load(SECOND/'ranking.npy')
    np.testing.assert_equal(sha(SECOND/'ranking.npy'), read(SECOND/'fp_rank/config.json')['signal'])
    np.testing.assert_equal(data.shape, (240, 128, 200))
    return data


def store(name, scores, **metadata):
    if scores.shape != (11641, 4) or not np.isfinite(scores).all():
        raise ValueError(name)
    path = ROOT/f'{name}_day.npy'
    np.save(path, scores)
    save(ROOT/f'{name}_day.json', dict(**metadata, protocol=sha(ROOT/'protocol.json'),
         signal=read(EDGE/'inputs.json')['signal']['sha256'], scores=sha(path)))


def quantiles(values):
    return dict(zip(('p50','p95','p99','max'), np.percentile(values,[50,95,99,100]).tolist()))
