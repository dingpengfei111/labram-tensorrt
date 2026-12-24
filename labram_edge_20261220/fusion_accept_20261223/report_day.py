import numpy as np
from sklearn.metrics import balanced_accuracy_score

from accept import ROOT, EDGE, OLD, FUSION, SPEC, read, save, sha, validate
from analyze import quality


def main():
    receipt = read(ROOT / 'receipt.json')
    assert validate() == read(ROOT / 'freeze.json') and receipt['freeze'] == sha(ROOT / 'freeze.json')
    assert receipt['launch'] == sha(ROOT / 'accept_launch.json') and receipt['scores'] == sha(ROOT / 'plugin_day.bin')
    assert read(ROOT / 'accept_launch.json')['protocol'] == sha(ROOT / 'protocol.json')
    assert read(OLD / 'smooth_day.json')['files']['smooth_day.bin'] == sha(OLD / 'smooth_day.bin')
    prior = read(EDGE / 'fc2_20261223/results.json')['day']
    reference = np.load(EDGE / 'three_days/fp_day.npz')
    np.testing.assert_array_equal(reference['ids'], np.arange(11641))
    scores = reference['scores']
    truth = scores.argmax(1)
    dev = np.load(EDGE / 'dev.npz')
    labels, records = dev['labels'], dev['records']
    active = labels != 4
    assert active.sum() == 8262 and len(np.unique(records)) == 7
    stats, predictions = {}, {}
    for name, path in [('smooth', OLD / 'smooth_day.bin'), ('plugin', ROOT / 'plugin_day.bin')]:
        values = np.fromfile(path, np.float32).reshape(11641, 4)
        predicted = values.argmax(1)
        predictions[name] = predicted
        changed = predicted != truth
        metrics = quality(values, scores)
        ba = float(100 * balanced_accuracy_score(labels[active], predicted[active]))
        recalls = [float(np.mean(predicted[labels == group] == group)) for group in range(4)]
        np.testing.assert_allclose(ba, 25 * sum(recalls))
        by_record = [int(changed[records == record].sum()) for record in np.unique(records)]
        assert sum(by_record) == metrics['changes']
        stats[name] = dict(**metrics, ba=ba, actions=int(changed[active].sum()), rest=int(changed[~active].sum()),
                           by_record=by_record, recalls=recalls, agreement_pct=100 * float(np.mean(~changed)))
    for field in ('mse', 'ba', 'changes', 'actions', 'rest'):
        np.testing.assert_allclose(stats['smooth'][field], prior['smooth'][field])
    smooth = predictions['smooth'] != truth
    plugin = predictions['plugin'] != truth
    removed, added = int((smooth & ~plugin).sum()), int((~smooth & plugin).sum())
    assert removed - added == stats['smooth']['changes'] - stats['plugin']['changes']
    paired = dict(removed=removed, added=added, common=int((smooth & plugin).sum()),
                  different_top1=int((predictions['smooth'] != predictions['plugin']).sum()))
    full = read(FUSION / 'audit.json')['full']
    candidate = full['plugin']
    limit = SPEC['strict']
    increase = 100 * (stats['plugin']['mse'] / stats['smooth']['mse'] - 1)
    np.testing.assert_allclose(increase, 100 * (stats['plugin']['mse'] - stats['smooth']['mse']) / stats['smooth']['mse'])
    gates = dict(engineering=increase <= 5 and candidate['p50'] <= (full['smooth']['p50'] + full['input80']['p50']) / 2,
                 agreement=stats['plugin']['changes'] <= limit['max_changes'],
                 ba=stats['plugin']['ba'] >= prior['fp32']['ba'] - limit['max_ba_drop_pp'],
                 size=candidate['mib'] <= limit['max_plan_mib'],
                 latency=candidate['p50'] <= limit['max_p50_ms'] and candidate['worst_p99'] <= limit['max_worst_p99_ms'])
    print(stats, paired, increase, gates)
    save(ROOT / 'results.json', dict(metrics=stats, paired=paired, mse_increase_pct=increase,
         fp32_ba=prior['fp32']['ba'], gates=gates, receipt=sha(ROOT / 'receipt.json')))


if __name__ == '__main__':
    main()
