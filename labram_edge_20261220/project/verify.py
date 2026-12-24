from decimal import Decimal
import argparse
import csv
import statistics
import struct

import numpy as np

from bench import ROOT, PLANS, NORM, EDGE, OLD, GPU, FC1, read, save, sha, inputs
from evaluate_norm import timing
from fusion_20261223.audit import trace, reduction


def predictions(name, plan):
    if name == 'plugin':
        directory = EDGE / 'fusion_accept_20261223'
        path = directory / 'plugin_day.bin'
        receipt = read(directory / 'receipt.json')
        assert receipt['scores'] == sha(path) and receipt['freeze'] == sha(directory / 'freeze.json')
        assert read(directory / 'freeze.json')['plan'] == plan
    else:
        path = PLANS[name] / ('input80_day_1.bin' if name == 'input80' else f'{name}_day.bin')
        receipt = read(path.with_suffix('.json'))
        assert receipt['files'][path.name] == sha(path)
        assert (receipt['config']['engine'] if name == 'input80' else receipt['plan']) == plan
    return path


def summarize():
    receipt = read(ROOT / 'run.json')
    launch = receipt['launch']
    assert launch['card']['uuid'] == read(GPU / 'build_launch.json')['card']['uuid']
    assert launch['script'] == sha(ROOT / 'bench.py') and launch['protocol'] == sha(ROOT / 'protocol.json')
    assert receipt['frames'] == sha(inputs()[1]) and receipt['csv'] == sha(ROOT / 'repeat.csv')
    assert receipt['library'] == sha(NORM / 'libnorm.so') and receipt['binary'] == sha(EDGE / 'fc2_20261223/repeat')
    rows = np.genfromtxt(ROOT / 'repeat.csv', delimiter=',', names=True)
    assert len(rows) == 13440 and np.isfinite(rows['wall_ms']).all() and min(rows['wall_ms']) > 0
    with (ROOT / 'repeat.csv').open() as source:
        independent = list(csv.DictReader(source))
    reference = np.load(EDGE / 'three_days/fp_day.npz')
    assert str(reference['digest']) == sha(EDGE / 'd32_fp.onnx')
    np.testing.assert_array_equal(reference['ids'], np.arange(11641))
    teacher = reference['scores']
    data = np.load(EDGE / 'dev.npz')
    labels, records = data['labels'], data['records']
    assert (labels != 4).sum() == 8262 and len(np.unique(records)) == 7
    metrics = {}
    for index, (name, folder) in enumerate(PLANS.items()):
        path = folder / f'{name}.plan'
        digest = sha(path)
        assert digest == receipt['plans'][name] == read(folder / f'{name}_build.json')['plan']
        day = predictions(name, digest)
        scores = np.fromfile(day, np.float32).reshape(11641, 4)
        assert np.isfinite(scores).all()
        predicted = scores.argmax(1)
        wrong = predicted != teacher.argmax(1)
        literal = [row.index(max(row)) != ref.index(max(ref)) for row, ref in
                   zip(struct.iter_unpack('<4f', day.read_bytes()), teacher.tolist(), strict=True)]
        np.testing.assert_array_equal(wrong, literal)
        counts = np.bincount(labels.astype(int) * 4 + predicted, minlength=20).reshape(5, 4)
        ba = 25 * sum(counts[:4].diagonal() / counts[:4].sum(1))
        recalls = [(predicted[labels == key] == key).mean() for key in range(4)]
        np.testing.assert_allclose(ba, 100 * np.mean(recalls))
        current = rows[rows['engine'] == index]
        stats = timing(current)
        for stage in ['short', 'long']:
            block = current[(current['round'] == 4) == (stage == 'long')]['wall_ms']
            values = sorted(Decimal(row['wall_ms']) for row in independent if int(row['engine']) == index
                            and (int(row['round']) == 4) == (stage == 'long'))
            stats[stage + '_over_4ms'] = int((block > 4).sum())
            assert stats[stage + '_over_4ms'] == sum(item > 4 for item in values)
            np.testing.assert_allclose(np.median(block), float(statistics.median(values)), rtol=1e-12)
            if stage == 'long':
                rank = Decimal('0.99') * (len(values) - 1)
                lower = int(rank)
                quantile = values[lower] + (rank - lower) * (values[lower + 1] - values[lower])
                np.testing.assert_allclose(stats['long_p99'], float(quantile), rtol=1e-12)
        trace_path = (EDGE / f'fc2_20261223/{name}_profile.sqlite' if name in ['input80', 'smooth']
                      else folder / f'{name}_trace.sqlite')
        groups = trace(trace_path, 32)
        assert all(group == groups[0] for group in groups)
        if name == 'norm':
            assert groups[0].count('specialized') == groups[0].count('norm_quant') == 32
        metrics[name] = dict(**stats, plan_mib=path.stat().st_size / 2**20, kernels=len(groups[0]),
                             disagreements=int(wrong.sum()), action=int(wrong[labels != 4].sum()), ba=float(ba),
                             by_record=[int(wrong[records == key].sum()) for key in np.unique(records)])
    gaps = {}
    for name in ['input80', 'smooth', 'plugin']:
        before, after = metrics[name], metrics['norm']
        gaps[name] = {key: reduction(before[key], after[key]) for key in ('p50', 'disagreements')}
        for key, value in gaps[name].items():
            original, final = [Decimal(str(item[key])) for item in (before, after)]
            assert abs(value - float((original - final) * 100 / original)) < 1e-10
    return dict(metrics=metrics, reduction_pct=gaps, run=sha(ROOT / 'run.json'))


def acceptance(report):
    freeze = read(NORM / 'freeze.json')
    assert freeze['protocol'] == sha(NORM / 'protocol.json')
    assert freeze['name'] == 'norm' and freeze['plan'] == read(ROOT / 'run.json')['plans']['norm']
    assert not read(NORM / 'protocol.json')['use_test']
    with np.load(EDGE / 'dev.npz') as data, np.load(EDGE / 'three_days/fp_day.npz') as reference:
        labels = data['labels']
        teacher = reference['scores'].argmax(1)
    teacher_ba = 25 * sum(np.mean(teacher[labels == key] == key) for key in range(4))
    np.testing.assert_allclose(teacher_ba, read(EDGE / 'fusion_accept_20261223/results.json')['fp32_ba'])
    final = report['metrics']['norm']
    checks = {
        'plan MiB': (final['plan_mib'], 300),
        'short P50 ms': (final['p50'], 3),
        'worst short P99 ms': (final['worst_p99'], 4),
        'action BA loss vs FP32 (pp)': (teacher_ba - final['ba'], 0.1),
        'development disagreements': (final['disagreements'], 11),
    }
    for name, (value, limit) in checks.items():
        print(f"{'PASS' if value <= limit else 'FAIL'} | {name}: {value:.6g} (limit {limit})")
    return all(value <= limit for value, limit in checks.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--strict', action='store_true', help='exit 2 if any development gate fails')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Verification requires assertions; disable Python optimization')
    output = ROOT / 'results.json'
    if ROOT == EDGE / 'project' and not output.is_file():
        raise FileNotFoundError(output)
    report = summarize()
    if output.exists():
        assert report == read(output)
    else:
        save(output, report)
    print('Evidence verified:', output)
    for key, item in report['metrics'].items():
        print(f"{key:8} | P50 {item['p50']:.4f} ms | kernels {item['kernels']} | disagreements {item['disagreements']}")
    passed = acceptance(report)
    print('Development gates:', 'PASS' if passed else 'NO-GO', '| independent test: NOT RUN')
    if args.strict and not passed:
        raise SystemExit(2)
