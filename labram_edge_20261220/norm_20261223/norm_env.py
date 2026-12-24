from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
FC1 = ROOT.parent / 'fusion_20261223'
sys.path.insert(0, str(FC1))
import setup_fusion
from setup_fusion import EDGE, OLD, ROUND, GPU, locked, read, save, sha

SPEC = read(ROOT / 'protocol.json')
FIXTURES = EDGE / 'docker_gpu_20261221/delivery/fixtures'


def launch(script):
    setup_fusion.paths.ROOT = ROOT
    setup_fusion.paths.launch(script)


def inputs():
    fit = FIXTURES / 'calibration.npy'
    rank = GPU / 'screen.npy'
    assert sha(fit) == read(FIXTURES / 'manifest.json')[fit.name]
    assert sha(rank) == read(GPU / 'models.json')['screen'] == read(ROUND / 'fp_rank/config.json')['signal']
    assert not set(read(EDGE / 'three_days/fit_indices.json')) & set(read(EDGE / 'three_days/rank_indices.json'))
    return fit, rank
