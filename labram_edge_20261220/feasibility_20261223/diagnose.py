from collections import Counter
import csv
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'three_days'))
from base import EDGE, read, save


def gap_counts(path):
    layers = read(path)
    gaps = Counter()
    for index, layer in enumerate(layers):
        if '/mlp/fc1/MatMul' not in layer['Name']:
            continue
        end = next(number for number in range(index + 1, len(layers)) if layers[number]['LayerType'] == 'gemm')
        assert '/mlp/fc2/MatMul' in layers[end]['Name']
        key = ','.join(item['LayerType'] for item in layers[index+1:end]) or 'adjacent'
        gaps[key] += 1
    assert sum(gaps.values()) == 32
    return gaps


def independent_check(name, scores, truth, labels, summary):
    counts = Counter((label, max(range(4), key=score.__getitem__)) for label, score in zip(labels, scores, strict=True))
    ba = sum(counts[category, category] / sum(counts[category, other] for other in range(4)) for category in range(4)) * 25
    errors = scores.astype('float64') - truth
    mse = sum(np.square(errors[:, left] - errors[:, right]).sum() for left in range(4) for right in range(left)) / (16 * len(errors))
    np.testing.assert_allclose([mse, ba], [summary['day']['centered_mse'], summary['day']['ba']], rtol=1e-10)
    with (ROOT / f'{name}_bench.csv').open() as handle:
        graph = [row for row in csv.DictReader(handle) if row['mode'] == 'graph']
    rounds = [sorted(float(row['wall_ms']) for row in graph if row['run'] == run) for run in {row['run'] for row in graph}]
    assert sorted(map(len, rounds)) == [240, 240]
    p99 = max(0.39 * times[236] + 0.61 * times[237] for times in rounds)
    np.testing.assert_allclose([statistics.median(rounds[0] + rounds[1]), p99],
                               [summary['timing']['p50'], summary['timing']['p99']])


def main():
    results = read(ROOT / 'results.json')['engines']
    truth = np.load(EDGE / 'three_days/fp_day.npz')['scores']
    labels = np.load(EDGE / 'dev.npz')['labels']
    margins = -np.diff(np.sort(truth, axis=1)[:, ::-1], axis=1)[:, 0]
    bounds = [0, 0.5, 1, 2, 5, np.inf]
    buckets = [(margins >= low) & (margins < high) for low, high in zip(bounds, bounds[1:])]
    diagnostic = dict(bins=['[0,0.5)', '[0.5,1)', '[1,2)', '[2,5)', '[5,+inf)'], windows=[int(mask.sum()) for mask in buckets])
    for name, summary in results.items():
        folder = ROOT if name == 'smooth' else EDGE / 'gpu_20261221'
        scores = (np.fromfile(ROOT / 'smooth_day.bin', np.float32).reshape(-1, 4) if name == 'smooth'
                  else np.load(folder / f'trt_{name}_day.npy'))
        independent_check(name, scores, truth, labels, summary)
        changed = scores.argmax(1) != truth.argmax(1)
        per_bin = [int(changed[mask].sum()) for mask in buckets]
        assert sum(per_bin) == summary['day']['changes']
        diagnostic[name] = dict(changes=per_bin, fc1_fc2=gap_counts(folder / f'{name}_layers.json'))
    save(ROOT / 'diagnostics.json', diagnostic)
    print(diagnostic)


if __name__ == '__main__':
    main()
