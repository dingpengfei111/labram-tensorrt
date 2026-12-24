from collections import Counter
import statistics

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from paths import ROOT, GPU, OLD, EDGE, UUID, folder, read, save, sha
from analyze import quality, trace, verify_files


def timing(names):
    record = read(ROOT / 'repeat_receipt.json')
    config = read(ROOT / 'repeat_config.json')
    assert record['launch']['card']['uuid'] == UUID and record['config'] == sha(ROOT / 'repeat_config.json')
    assert config['freeze'] == sha(ROOT / 'freeze.json') and config['executable'] == sha(ROOT / 'repeat')
    assert config['source'] == sha(ROOT / 'repeat.cpp') and config['lane'] == sha(GPU / 'lane.hpp')
    assert record['csv'] == sha(ROOT / 'repeat.csv') and list(config['engines']) == names
    data = np.genfromtxt(ROOT / 'repeat.csv', names=True, delimiter=',')
    assert len(data) == 13440 and np.isfinite(data['wall_ms']).all() and (data['wall_ms'] > 0).all()
    results = {}
    for index, name in enumerate(names):
        assert config['engines'][name] == sha(folder(name) / f'{name}.plan')
        rows = data[data['engine'] == index]
        positions, rounds = [], []
        for number in range(5):
            subset = rows[rows['round'] == number]
            np.testing.assert_array_equal(subset['request'], np.arange(2400 if number == 4 else 240))
            positions.append(int(np.unique(subset['position']).item()))
            rounds.append(subset['wall_ms'])
        assert sorted(positions[:4]) == list(range(4))
        short, extended = np.stack(rounds[:4]), rounds[4]
        pooled = float(np.median(short))
        worst = float(np.percentile(short, 99, axis=1).max())
        np.testing.assert_allclose(pooled, statistics.median(short.flatten().tolist()))
        np.testing.assert_allclose(worst, max(statistics.quantiles(part.tolist(), n=100, method='inclusive')[98] for part in short))
        np.testing.assert_allclose(np.percentile(extended, 99), statistics.quantiles(extended.tolist(), n=100, method='inclusive')[98])
        results[name] = dict(p50=pooled, p99=worst, round_medians=np.median(short, axis=1).tolist(),
             round_p99=np.percentile(short, 99, axis=1).tolist(), long_p50=float(np.median(extended)),
             long_p99=float(np.percentile(extended, 99)), long_max=float(extended.max()))
    return results


def main():
    freeze = read(ROOT / 'freeze.json')
    assert freeze['ranking'] == sha(ROOT / 'ranking.json') and freeze['protocol'] == sha(ROOT / 'protocol.json')
    name = freeze['name']
    names = ['fp32', 'input80', 'smooth', name]
    times = timing(names)
    archive = np.load(EDGE / 'three_days/fp_day.npz')
    np.testing.assert_array_equal(archive['ids'], np.arange(11641))
    reference = archive['scores']
    dev = np.load(EDGE / 'dev.npz')
    labels, records = dev['labels'], dev['records']
    active = labels != 4
    assert active.sum() == 8262 and len(np.unique(records)) == 7
    metrics, masks = {}, {}
    for key in names:
        build = read(folder(key) / f'{key}_build.json')
        if key in ['fp32', 'input80']:
            path = GPU / f'trt_{key}_day.npy'
            receipt = read(path.with_suffix('.json'))
            assert sha(path) == receipt['scores'] and receipt['config']['engine'] == build['plan']
            scores = np.load(path)
        else:
            path = folder(key) / f'{key}_day.bin'
            receipt = read(path.with_suffix('.json'))
            assert receipt['plan'] == build['plan'] and sha(path) == receipt['files'][path.name]
            if key == name:
                assert verify_files(name + '_day', name)['plan'] == freeze['plan']
            scores = np.fromfile(path, np.float32).reshape(11641, 4)
        predicted = scores.argmax(1)
        correct = predicted == labels
        changes = predicted != reference.argmax(1)
        masks[key] = changes
        daily = quality(scores, reference)
        ba = 100 * balanced_accuracy_score(labels[active], predicted[active])
        counts = Counter(zip(labels.tolist(), predicted.tolist(), strict=True))
        np.testing.assert_allclose(ba, 25 * sum(counts[group, group] / (labels == group).sum() for group in range(4)))
        grouped = [int(changes[records == record].sum()) for record in np.unique(records)]
        assert sum(grouped) == daily['changes']
        metrics[key] = dict(**daily, ba=ba, mib=build['mib'], actions=int(changes[active].sum()), rest=int(changes[~active].sum()),
                      by_record=grouped, to_right=int((changes & correct).sum()), to_wrong=int((changes & (reference.argmax(1) == labels)).sum()))
        if key != name:
            old = read(OLD / 'results.json')['engines'][key]['day']
            np.testing.assert_allclose([daily['mse'], ba, daily['changes']], [old['centered_mse'], old['ba'], old['changes']])
        print(key, metrics[key], times[key])
    pairs = {}
    for key in ['input80', 'smooth']:
        removed = int((masks[key] & ~masks[name]).sum())
        added = int((masks[name] & ~masks[key]).sum())
        assert removed - added == metrics[key]['changes'] - metrics[name]['changes']
        pairs[key] = dict(removed=removed, added=added, common=int((masks[key] & masks[name]).sum()))
    ratios = {}
    for field in ['p50', 'long_p50']:
        original, full, candidate = [times[key][field] for key in ['input80', 'smooth', name]]
        assert full > original
        recovery = (full - candidate) / (full - original)
        np.testing.assert_allclose(recovery, 1 - (candidate - original) / (full - original))
        ratios[field] = recovery
    increase = metrics[name]['mse'] / metrics['smooth']['mse'] - 1
    np.testing.assert_allclose(increase, (metrics[name]['mse'] - metrics['smooth']['mse']) / metrics['smooth']['mse'])
    outcomes = dict(performance=bool(ratios['p50'] >= .5 and increase <= .05),
         quality=bool(increase <= -.15 and metrics[name]['changes'] <= metrics['smooth']['changes']),
         size=metrics[name]['mib'] <= 300, agreement=metrics[name]['changes'] <= 11,
         ba=bool(metrics[name]['ba'] >= metrics['fp32']['ba'] - .1), latency=times[name]['p50'] <= 3 and times[name]['p99'] <= 4)
    print(pairs, ratios, increase, outcomes)
    profile = trace(name, read(ROOT / 'ranking.json')[name]['split'])
    print({key: value for key, value in profile.items() if key != 'all_graph_kernel_ns'})
    save(ROOT / 'results.json', dict(candidate=name, day=metrics, timing=times, pairs=pairs, recovery=ratios,
         mse_increase=increase, gates=outcomes, trace=profile))


if __name__ == '__main__':
    main()
