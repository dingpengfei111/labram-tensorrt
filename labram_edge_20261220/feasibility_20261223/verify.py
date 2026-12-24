from collections import Counter
import statistics

import numpy as np
import onnxruntime as ort
from sklearn.metrics import balanced_accuracy_score

from probe import EDGE, ROUND, ROOT, compare, read, save, sha

GPU = EDGE / 'gpu_20261221'


def verify_timing(name):
    rows = np.genfromtxt(ROOT / f'{name}_bench.csv', delimiter=',', names=True, dtype=None, encoding='utf8')
    graph = rows[rows['mode'] == 'graph']
    latency = graph['wall_ms']
    rounds = []
    assert len(graph) == 480
    for run in np.unique(graph['run']):
        subset = graph[graph['run'] == run]
        np.testing.assert_array_equal(subset['request'], np.arange(240))
        values = subset['wall_ms']
        assert (values > 0).all()
        tail = float(np.percentile(values, 99))
        np.testing.assert_allclose(tail, statistics.quantiles(values.tolist(), n=100, method='inclusive')[98])
        rounds.append(tail)
    assert len(rounds) == 2
    np.testing.assert_allclose(np.median(latency), statistics.median(latency.tolist()))
    return dict(p50=float(np.median(latency)), p99=max(rounds), p99_by_round=rounds)


def verify_quality(scores, reference, labels, records):
    results = compare(scores, reference)
    previous, current = reference.argmax(1), scores.argmax(1)
    action = labels != 4
    assert action.sum() == 8262 and scores.shape == (11641, 4)
    recall = [float(np.mean(current[labels == label] == label)) for label in range(4)]
    ba = 100 * float(np.mean(recall))
    np.testing.assert_allclose(ba, 100 * balanced_accuracy_score(labels[action], current[action]))
    changed = current != previous
    groups = [int(changed[records == record].sum()) for record in np.unique(records)]
    good = int(((current == labels) & changed).sum())
    bad = int(((previous == labels) & changed).sum())
    assert sum(groups) == results['changes'] == sum(int(np.argmax(left) != np.argmax(right))
                                                     for left, right in zip(scores, reference, strict=True))
    return dict(**results, ba=ba, recalls=recall, changes_by_record=groups, action_changes=int(changed[action].sum()),
                rest_changes=int(changed[~action].sum()), right_to_wrong=bad, wrong_to_right=good)


def verify():
    export = read(ROOT / 'export.json')
    assert export['digest'] == sha(ROOT / 'smooth.onnx') and export['config'] == sha(ROOT / 'engine_protocol.json')
    for trial in ['fp32_bench', 'input80_bench', 'smooth_bench', 'smooth_day']:
        receipt = read(ROOT / f'{trial}.json')
        assert receipt['launch']['card']['uuid'] == read(ROOT / 'engine_launch.json')['card']['uuid']
        assert receipt['followup'] == export['config']
        assert all(sha(ROOT / name) == digest for name, digest in receipt['files'].items())
    selection = np.load(ROUND / 'fp_rank.npz')['scores']
    archive = np.load(EDGE / 'three_days/fp_day.npz')
    np.testing.assert_array_equal(archive['ids'], np.arange(11641))
    reference = archive['scores']
    dev = np.load(EDGE / 'dev.npz')
    predictions = {}
    summary = {}
    for name in ['fp32', 'input80', 'smooth']:
        folder = ROOT if name == 'smooth' else GPU
        info = read(folder / f'{name}_build.json')
        assert info['plan'] == sha(folder / f'{name}.plan') == read(ROOT / f'{name}_bench.json')['plan']
        layers = read(folder / f'{name}_layers.json')
        gemm = [row for row in layers if row['LayerType'] == 'gemm']
        counts = Counter(row['Inputs'][0]['Format/Datatype'] for row in gemm)
        assert counts['Int8'] == sum('i8' in row.get('TacticName', '') and row['Inputs'][0]['Format/Datatype'] == 'Int8'
                                     for row in gemm) == (0 if name == 'fp32' else 128)
        rank = np.fromfile(ROOT / f'{name}_bench.bin', np.float32).reshape(240, 4)
        if name == 'smooth':
            assert read(ROOT / 'smooth_day.json')['plan'] == info['plan']
            scores = np.fromfile(ROOT / 'smooth_day.bin', np.float32).reshape(11641, 4)
        else:
            path = GPU / f'trt_{name}_day.npy'
            day = read(path.with_suffix('.json'))
            assert sha(path) == day['scores'] and day['config']['engine'] == info['plan']
            scores = np.load(path)
        predictions[name] = scores.argmax(1)
        summary[name] = dict(mib=info['mib'], gemm=counts, layers=len(layers), rank=compare(rank, selection),
                             timing=verify_timing(name), day=verify_quality(scores, reference, dev['labels'], dev['records']))
        print(name, summary[name], flush=True)
    assert summary['fp32']['day']['changes'] == 0 and summary['input80']['day']['changes'] == 324
    old = predictions['input80'] != reference.argmax(1)
    new = predictions['smooth'] != reference.argmax(1)
    pairs = dict(removed=int((old & ~new).sum()), introduced=int((~old & new).sum()), shared=int((old & new).sum()))
    assert pairs['removed'] - pairs['introduced'] == int(old.sum()) - int(new.sum())
    print(pairs, flush=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ROOT / 'smooth.onnx'), options, providers=['CPUExecutionProvider'])
    scores = np.concatenate([session.run(None, {'window': frame[None]})[0] for frame in np.load(ROUND / 'ranking.npy')])
    np.save(ROOT / 'ort_rank.npy', scores)
    simulated = np.load(ROOT / 'rank_scores.npz')['all_sq_0.75']
    checks = dict(ort_version=ort.__version__, ort_vs_fp=compare(scores, selection), trt_vs_ort=compare(rank, scores),
                  sim_vs_ort=compare(simulated, scores), trt_vs_sim=compare(rank, simulated))
    print(checks)
    save(ROOT / 'results.json', dict(engines=summary, paired=pairs, diagnostics=checks))


if __name__ == '__main__':
    verify()
