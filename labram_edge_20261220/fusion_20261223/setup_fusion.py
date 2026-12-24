import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'fc2_20261223'))
import paths
from paths import EDGE, GPU, OLD, ROUND, locked, read, save, sha

SPEC = read(ROOT / 'protocol.json')


def launch(script):
    paths.ROOT = ROOT
    paths.launch(script)
