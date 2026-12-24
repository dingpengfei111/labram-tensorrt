from collections import Counter, defaultdict
import csv
import sqlite3
import statistics
import sys

import numpy as np

from paths import EDGE, GPU, OLD, ROOT, ROUND, SPEC, UUID, folder, read, save, sha


def verify_files(tag, name):
    record = read(ROOT / f'{tag}.json')
    assert record['launch']['card']['uuid'] == UUID and record['launch']['protocol'] == sha(ROOT / 'protocol.json')
    assert record['decoder'] == sha(GPU / 'decoder')
    assert record['plan'] == read(folder(name) / f'{name}_build.json')['plan']
    assert all(sha(ROOT / filename) == digest for filename, digest in record['files'].items())
    return record


def quality(scores, reference):
    assert scores.shape == reference.shape and np.isfinite(scores).all()
    difference = scores.astype('float64') - reference
    changes = int(np.count_nonzero(scores.argmax(1) != reference.argmax(1)))
    mse = float(np.var(difference, axis=1).mean())
    pair_sum = sum(np.square(difference[:, left] - difference[:, right]).sum() for left in range(4) for right in range(left))
    np.testing.assert_allclose(mse, pair_sum / (16 * len(scores)), atol=1e-14)
    assert changes == sum(list(row).index(max(row)) != list(other).index(max(other)) for row, other in zip(scores, reference, strict=True))
    return dict(changes=changes, mse=mse)


def inspect(name):
    info = read(folder(name) / f'{name}_build.json')
    assert info['runtime'] == '10.13.3.9' and info['plan'] == sha(folder(name) / f'{name}.plan')
    if folder(name) == ROOT:
        assert info['source'] == read(ROOT / f'{name}_export.json')['digest'] == sha(ROOT / f'{name}.onnx')
    layers = read(folder(name) / f'{name}_layers.json')
    gemms = [layer for layer in layers if layer['LayerType'] == 'gemm']
    integer = [row for row in gemms if row['Inputs'][0]['Format/Datatype'] == 'Int8']
    assert len(gemms) == 193 and len(integer) == 128 and all('i8' in row['TacticName'] for row in integer)
    expected = {'input80': [], 'smooth': list(range(32))}.get(name)
    if expected is None:
        expected = read(ROOT / f'{name}_export.json')['keep']
    separate = []
    for block in range(32):
        prefix = f'/blocks_{block}/mlp/'
        begin, end = [next(index for index, layer in enumerate(layers) if layer['Name'].startswith(prefix + role + '/MatMul'))
                      for role in ['fc1', 'fc2']]
        first = layers[begin]
        if end - begin == 2:
            middle = layers[begin+1]
            assert middle['LayerType'] == 'kgen' and 'DivErf' in middle['Name']
            assert first['Outputs'][0]['Format/Datatype'] == 'Float' and middle['Outputs'][0]['Format/Datatype'] == 'Int8'
            separate.append(block)
        else:
            assert end - begin == 1 and 'gelu_erf' in first['TacticName'] and first['Outputs'][0]['Format/Datatype'] == 'Int8'
    assert separate == expected
    return dict(split=len(separate), layers=len(layers), int8=len(integer), mib=info['mib'], context_bytes=info['context_bytes'])


def timing(tag):
    rounds = defaultdict(list)
    with (ROOT / f'{tag}.csv').open() as handle:
        for row in csv.DictReader(handle):
            if row['mode'] == 'graph':
                times = rounds[row['run']]
                assert len(times) == int(row['request'])
                times.append(float(row['wall_ms']))
    assert sorted(map(len, rounds.values())) == [240, 240]
    array = np.array(list(rounds.values()))
    assert (array > 0).all() and np.isfinite(array).all()
    result = dict(p50=float(np.median(array)), p99=float(np.percentile(array, 99, axis=1).max()))
    np.testing.assert_allclose(result['p50'], statistics.median(sum(rounds.values(), [])))
    np.testing.assert_allclose(result['p99'], max(statistics.quantiles(part, n=100, method='inclusive')[98] for part in rounds.values()))
    return result


def summarize(name):
    tag = f'{name}_bench'
    verify_files(tag, name)
    scores = np.fromfile(ROOT / f'{tag}.bin', np.float32).reshape(240, 4)
    reference = np.load(ROUND / 'fp_rank.npz')
    np.testing.assert_array_equal(reference['ids'], np.arange(240))
    assert str(reference['digest']) == read(ROUND / 'input80.json')['parent']
    assert sha(GPU / 'screen.npy') == read(ROUND / 'fp_rank/config.json')['signal']
    target = reference['scores']
    dates = [quality(left, right) for left, right in zip(np.split(scores, 2), np.split(target, 2), strict=True)]
    row = dict(**inspect(name), **timing(tag), **quality(scores, target), dates=dates)
    np.testing.assert_allclose(row['mse'], np.mean([part['mse'] for part in dates]))
    print(name, row, flush=True)
    return row


def trace(name, split):
    tag = f'{name}_profile'
    verify_files(tag, name)
    groups = defaultdict(list)
    with sqlite3.connect(f'file:{ROOT / tag}.sqlite?mode=ro', uri=True) as database:
        for correlation, kernel, duration in database.execute('''SELECT correlationId, value, end-start
            FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id WHERE graphId IS NOT NULL ORDER BY start'''):
            groups[correlation].append((kernel, duration))
        counts = dict(database.execute('SELECT graphId IS NOT NULL, COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY 1'))
        runtime = dict(database.execute('''SELECT value,count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME
            JOIN StringIds ON nameId=id GROUP BY value'''))
        assert sum(value for key, value in runtime.items() if 'GraphLaunch' in key) == len(groups) == 32
        assert sum(value for key, value in runtime.items() if 'LaunchKernel' in key) == counts[0] == counts[1]
        total = database.execute('''SELECT sum(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId IS NOT NULL''').fetchone()[0]
    assert sum(duration for group in groups.values() for _, duration in group) == total
    assert len(set(map(len, groups.values()))) == 1
    per_request = []
    for group in groups.values():
        durations = Counter()
        labels = []
        for kernel, duration in group:
            kind = 'other'
            if 'gemm_i8i8' in kernel and 'gelu_erf' in kernel:
                kind = 'fused'
            elif 'gemm_i8f32' in kernel and 'tilesize128x64x64' in kernel:
                kind = 'fc1_float'
            elif 'DivErfAddMulMulMulMinMaxRounCast' in kernel:
                kind = 'gelu_scale_q'
            labels.append(kind)
            durations[kind] += duration
        assert labels.count('fused') == 32 - split and labels.count('fc1_float') == labels.count('gelu_scale_q') == split
        assert all(labels[index-1] == 'fc1_float' for index, kind in enumerate(labels) if kind == 'gelu_scale_q')
        per_request.append([sum(durations.values()), durations['fused'], durations['fc1_float'], durations['gelu_scale_q']])
    selected = np.array(per_request[20:]) / 1000
    assert len(selected) == 12
    average = selected.mean(0)
    return dict(kernels=counts[1] // len(groups), graph_launch=1, kernel_sum_us=float(average[0]), fused_us=float(average[1]),
                fc1_float_us=float(average[2]), gelu_scale_q_us=float(average[3]), ff_path_us=float(average[1:].sum()),
                all_graph_kernel_ns=per_request)


def select():
    assert sha(ROOT / 'masks.json') == read(ROOT / 'sensitivity.json')['masks']
    masks = read(ROOT / 'masks.json')
    rows = {name: summarize(name) for name in SPEC['arms'] + list(masks)}
    for name, mask in masks.items():
        assert sorted(mask) == read(ROOT / f'{name}_export.json')['keep']
    candidates = [name for name in [*masks, 'nofc2'] if rows[name]['split'] <= 16]
    name = min(candidates, key=lambda key: (rows[key]['mse'], rows[key]['changes']))
    save(ROOT / 'ranking.json', rows)
    choice = dict(name=name, plan=read(ROOT / f'{name}_build.json')['plan'], ranking=sha(ROOT / 'ranking.json'),
                  protocol=sha(ROOT / 'protocol.json'), sensitivity=sha(ROOT / 'sensitivity.json'))
    if (ROOT / 'freeze.json').exists():
        assert read(ROOT / 'freeze.json') == choice
    else:
        save(ROOT / 'freeze.json', choice)
    print('selected', name)


if __name__ == '__main__':
    if sys.argv[1:] == ['select']:
        select()
    else:
        results = {}
        for name in SPEC['arms']:
            row = summarize(name)
            row['trace'] = trace(name, row['split'])
            print(name, {key: value for key, value in row['trace'].items() if key != 'all_graph_kernel_ns'})
            results[name] = row
        save(ROOT / 'ablation.json', results)
