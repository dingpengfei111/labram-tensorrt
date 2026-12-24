import statistics
import sys

import numpy as np

from norm_env import ROOT, FC1, GPU, OLD, EDGE, ROUND, SPEC, read, save, sha
from measure_norm import engine, scores, folder
from analyze import quality
sys.path.insert(0, str(EDGE))
from fusion_20261223.audit import trace, reduction


def verify(tag):
    receipt = read(ROOT / f'{tag}.json')
    assert receipt['library'] == sha(ROOT / 'libnorm.so')
    assert receipt['launch']['card']['uuid'] == read(GPU / 'build_launch.json')['card']['uuid']
    assert receipt['launch']['protocol'] == sha(ROOT / 'protocol.json')
    assert receipt['launch']['script'] == sha(ROOT / 'measure_norm.py')
    for file, digest in receipt['files'].items():
        assert sha(ROOT / file) == digest
    if tag != 'repeat':
        assert receipt['plan'] == sha(engine(tag.split('_')[0]))


def timing(rows):
    parts = [rows[rows['round'] == number] for number in range(5)]
    assert sorted(int(np.unique(part['position']).item()) for part in parts[:4]) == list(range(4))
    for index, part in enumerate(parts):
        np.testing.assert_array_equal(part['request'], np.arange(2400 if index == 4 else 240))
    short = np.stack([part['wall_ms'] for part in parts[:4]])
    long = parts[-1]['wall_ms']
    metrics = [float(np.median(short)), float(np.percentile(short, 99, axis=1).max()),
               float(np.median(long)), float(np.percentile(long, 99))]
    np.testing.assert_allclose(metrics, [statistics.median(short.ravel().tolist()),
        max(statistics.quantiles(part.tolist(), n=100, method='inclusive')[98] for part in short),
        statistics.median(long.tolist()), statistics.quantiles(long.tolist(), n=100, method='inclusive')[98]])
    return dict(p50=metrics[0], worst_p99=metrics[1], long_p50=metrics[2], long_p99=metrics[3],
                rounds=np.median(short, axis=1).tolist())


def inspect(name):
    if name in ('norm', 'corrected'):
        verify(name + '_bench')
        verify(name + '_profile')
        path = ROOT / f'{name}_trace.sqlite'
    else:
        path = FC1 / 'plugin_trace.sqlite' if name == 'plugin' else EDGE / 'fc2_20261223/smooth_profile.sqlite'
    groups = trace(path, 32)
    assert all(group == groups[0] for group in groups)
    group = groups[0]
    if name in ('norm', 'corrected'):
        assert group.count('specialized') == group.count('norm_quant') == 32
        assert all(group[index - 1] == 'norm_quant' for index, kernel in enumerate(group) if kernel == 'specialized')
        assert 'copyVectorizedKernel' not in group
        layers = read(ROOT / f'{name}_layers.json')
        plugins = [row for row in layers if row['LayerType'] == 'PluginV2']
        assert len(plugins) == 32 and all(row['PluginType'] == 'LabramNormFc1Sm80' and
            'FP32' in row['Inputs'][0]['Format/Datatype'] and 'Int8' in row['Outputs'][0]['Format/Datatype'] for row in plugins)
    elif name == 'plugin':
        assert group.count('copyVectorizedKernel') == group.count('specialized') == 32
    return dict(kernels=len(group), copies=group.count('copyVectorizedKernel'), trace=sha(path))


def screen():
    verify('repeat')
    rows = np.genfromtxt(ROOT / 'repeat.csv', names=True, delimiter=',')
    assert len(rows) == 13440 and np.isfinite(rows['wall_ms']).all() and (rows['wall_ms'] > 0).all()
    archive = np.load(ROUND / 'fp_rank.npz')
    np.testing.assert_array_equal(archive['ids'], np.arange(240))
    ref = archive['scores']
    results = {}
    for index, name in enumerate(SPEC['arms']):
        build = read(folder(name) / f'{name}_build.json')
        assert build['plan'] == sha(engine(name))
        predicted = np.fromfile(scores(name), np.float32).reshape(240, 4)
        grouped = [quality(left, right) for left, right in zip(np.split(predicted, 2), np.split(ref, 2), strict=True)]
        rank = quality(predicted, ref)
        np.testing.assert_allclose(rank['mse'], statistics.mean(row['mse'] for row in grouped))
        results[name] = dict(**timing(rows[rows['engine'] == index]), **inspect(name), rank=rank,
                             dates=grouped, mib=build['mib'], plan=build['plan'])
        print(name, results[name])
    prior = results['plugin']
    eligible = [name for name in ('norm', 'corrected') if results[name]['p50'] <= prior['p50']
                and results[name]['rank']['mse'] <= prior['rank']['mse'] * 1.05]
    winner = min(eligible, key=lambda key: (results[key]['rank']['mse'], results[key]['rank']['changes']), default=None)
    check = read(ROOT / 'norm_check.json')
    assert check['choices'] == sha(ROOT / 'chosen.json') and check['split_mismatches'] == 0
    for item in check['rank'].values():
        assert sum(item['by_layer']) == item['mismatch'] <= item['elements'] * 1e-4 and item['maximum'] <= 1
    fused, split = np.median(check['us'], axis=0).tolist()
    np.testing.assert_allclose([fused, split], [statistics.median(series) for series in zip(*check['us'])])
    reconstruction = read(ROOT / 'reconstruction.json')
    assert reconstruction['shifts'] == sha(ROOT / 'shifts.npy') and reconstruction['script'] == sha(ROOT / 'reconstruct.py')
    layers = reconstruction['layers']
    assert len(layers) == 32 and np.load(ROOT / 'shifts.npy').shape == (32, 800)
    report = dict(results=results, eligible=eligible, winner=winner, protocol=sha(ROOT / 'protocol.json'),
        micro=dict(fused=fused, split=split, reduction_pct=reduction(split, fused)),
        layer_improvements=sum(row['corrected'] < row['propagated'] for row in layers),
        final_nmse_reduction_pct=reduction(layers[-1]['propagated'], layers[-1]['corrected']),
        p50_vs_plugin_pct={name: reduction(prior['p50'], results[name]['p50']) for name in ('norm', 'corrected')})
    output = ROOT / 'screen.json'
    if output.exists():
        assert read(output) == report
    else:
        save(output, report)
    if winner:
        freeze = dict(name=winner, plan=results[winner]['plan'], protocol=report['protocol'],
                      library=sha(ROOT / 'libnorm.so'), screen=sha(output))
        if (ROOT / 'freeze.json').exists():
            assert freeze == read(ROOT / 'freeze.json')
        else:
            save(ROOT / 'freeze.json', freeze)
    print('Eligible:', eligible, 'frozen:', winner)


def day():
    from sklearn.metrics import balanced_accuracy_score
    freeze = read(ROOT / 'freeze.json')
    assert freeze['screen'] == sha(ROOT / 'screen.json') and (ROOT / 'day_started').read_text() == sha(ROOT / 'freeze.json')
    name = freeze['name']
    verify(name + '_day')
    prior_dir = EDGE / 'fusion_accept_20261223'
    assert sha(prior_dir / 'plugin_day.bin') == read(prior_dir / 'receipt.json')['scores']
    previous = read(prior_dir / 'results.json')
    ref = np.load(EDGE / 'three_days/fp_day.npz')
    np.testing.assert_array_equal(ref['ids'], np.arange(11641))
    archive = np.load(EDGE / 'dev.npz')
    labels, records = archive['labels'], archive['records']
    active = labels != 4
    assert active.sum() == 8262
    metrics, masks = {}, {}
    for arm, base in [('plugin', prior_dir), (name, ROOT)]:
        values = np.fromfile(base / f'{arm}_day.bin', np.float32).reshape(11641, 4)
        predicted = values.argmax(1)
        stat = quality(values, ref['scores'])
        ba = float(100 * balanced_accuracy_score(labels[active], predicted[active]))
        np.testing.assert_allclose(ba, 25 * sum(np.mean(predicted[labels == group] == group) for group in range(4)))
        mask = predicted != ref['scores'].argmax(1)
        masks[arm] = mask
        by_record = [int(mask[records == record].sum()) for record in np.unique(records)]
        assert sum(by_record) == stat['changes'] and len(by_record) == 7
        metrics[arm] = dict(**stat, ba=ba, by_record=by_record, actions=int(mask[active].sum()), rest=int(mask[~active].sum()))
    for key in ('mse', 'changes', 'ba'):
        np.testing.assert_allclose(metrics['plugin'][key], previous['metrics']['plugin'][key])
    removed = int((masks['plugin'] & ~masks[name]).sum())
    added = int((~masks['plugin'] & masks[name]).sum())
    assert removed - added == metrics['plugin']['changes'] - metrics[name]['changes']
    times = read(ROOT / 'screen.json')['results']
    current = times[name]
    gain = reduction(times['plugin']['p50'], current['p50'])
    improvement = reduction(metrics['plugin']['mse'], metrics[name]['mse'])
    gates = dict(engineering=(gain > 0 and improvement >= -5) or (gain >= 0 and improvement >= 10),
                 size=current['mib'] <= 300, latency=current['p50'] <= 3 and current['worst_p99'] <= 4,
                 agreement=metrics[name]['changes'] <= 11, ba=metrics[name]['ba'] >= previous['fp32_ba'] - .1)
    result = dict(name=name, metrics=metrics, p50_gain_pct=gain, mse_reduction_pct=improvement,
                  removed=removed, added=added, gates=gates, freeze=sha(ROOT / 'freeze.json'))
    print(result)
    save(ROOT / 'results.json', result)


if __name__ == '__main__':
    if sys.argv[1:] == ['day']:
        day()
    else:
        screen()
