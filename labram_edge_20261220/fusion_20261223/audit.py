import sqlite3
import statistics
from collections import Counter, defaultdict

import numpy as np

from setup_fusion import ROOT, EDGE, GPU, OLD, ROUND, SPEC, read, save, sha
from analyze import quality


def check(name):
    receipt = read(ROOT / f'{name}.json')
    assert receipt['launch']['card']['uuid'] == read(GPU / 'build_launch.json')['card']['uuid']
    assert receipt['launch']['protocol'] == sha(ROOT / 'protocol.json')
    assert receipt['launch']['script'] == sha(ROOT / 'full_run.py')
    assert all(sha(ROOT / file) == digest for file, digest in receipt['files'].items())
    assert receipt['plan'] == sha(ROOT / 'plugin.plan')


def trace(path, expected):
    groups = defaultdict(list)
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as database:
        for correlation, kernel in database.execute('''SELECT correlationId, value FROM CUPTI_ACTIVITY_KIND_KERNEL
            JOIN StringIds ON shortName=id WHERE graphId IS NOT NULL ORDER BY start'''):
            groups[correlation].append(kernel)
        launches = database.execute('''SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id
                                        WHERE value LIKE '%GraphLaunch%' ''').fetchone()[0]
        assert launches == len(groups) == expected
        counts = database.execute('''SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId IS NOT NULL
                                     GROUP BY correlationId ORDER BY MIN(start)''').fetchall()
        assert list(map(len, groups.values())) == [row[0] for row in counts]
    return list(groups.values())


def reduction(before, after):
    ratio = 100 * (before - after) / before
    np.testing.assert_allclose(ratio, 100 - 100 * after / before)
    return ratio


def micro():
    report = read(ROOT / 'compare.json')
    assert report['freeze'] == sha(ROOT / 'freeze.json') and report['segments'] == sha(ROOT / 'segments.json')
    rows = report['rounds']
    assert len(rows) == SPEC['rounds']
    stats = {}
    traces = trace(ROOT / 'fc1_trace.sqlite', 48)
    for index, mode in enumerate(['native', 'smooth', 'split', 'fused']):
        times = np.array([row[mode] for row in rows])
        assert times.shape == (6, 40) and np.all(times > 0)
        median = statistics.median(times.ravel().tolist())
        np.testing.assert_allclose(median, np.percentile(times, 50))
        groups = traces[index * 12: (index + 1) * 12]
        count = 32 if mode in ['native', 'fused'] else 64
        assert all(len(group) == count and group == groups[0] for group in groups)
        if mode == 'fused':
            assert groups[0] == ['specialized'] * 32
        if mode == 'split':
            assert groups[0] == ['specialized', 'separate'] * 32
        stats[mode] = dict(p50_us=median, medians=np.median(times, axis=1).tolist(), kernels=count)
    for name, item in report['stats'].items():
        assert item['elements'] == 10 * 32 * 129 * 3200 and sum(item['by_block']) == item['mismatches']
        assert item['maximum'] <= 1 and item['mismatches'] / item['elements'] <= 1e-4
    assert report['stats']['split_vs_fused']['mismatches'] == 0
    return dict(modes=stats, vs_split_pct=reduction(stats['split']['p50_us'], stats['fused']['p50_us']),
                vs_smooth_pct=reduction(stats['smooth']['p50_us'], stats['fused']['p50_us']))


def main():
    for name in ['plugin_bench', 'plugin_profile', 'repeat']:
        check(name)
    config = read(ROOT / 'paired_config.json')
    assert config['library'] == sha(ROOT / 'libfc1.so') == read(ROOT / 'plugin_export.json')['library']
    assert config['executable'] == sha(EDGE / 'fc2_20261223/repeat')
    rows = np.genfromtxt(ROOT / 'repeat.csv', delimiter=',', names=True)
    assert len(rows) == 13440 and np.isfinite(rows['wall_ms']).all() and np.all(rows['wall_ms'] > 0)
    ref = np.load(ROUND / 'fp_rank.npz')
    np.testing.assert_array_equal(ref['ids'], np.arange(240))
    results = {}
    for index, (name, directory) in enumerate([('fp32', GPU), ('input80', GPU), ('smooth', OLD), ('plugin', ROOT)]):
        model = read(directory / f'{name}_build.json')
        assert config['engines'][name] == sha(directory / f'{name}.plan') == model['plan']
        selected = rows[rows['engine'] == index]
        parts = [selected[selected['round'] == number] for number in range(5)]
        assert sorted(int(np.unique(part['position']).item()) for part in parts[:4]) == [0, 1, 2, 3]
        for number, part in enumerate(parts):
            np.testing.assert_array_equal(part['request'], np.arange(2400 if number == 4 else 240))
        short = np.stack([part['wall_ms'] for part in parts[:4]])
        long = parts[4]['wall_ms']
        values = [np.median(short), np.percentile(short, 99, axis=1).max(), np.median(long), np.percentile(long, 99)]
        np.testing.assert_allclose(values, [statistics.median(short.flatten()),
            max(statistics.quantiles(part, n=100, method='inclusive')[98] for part in short),
            statistics.median(long), statistics.quantiles(long, n=100, method='inclusive')[98]])
        scores = np.fromfile((ROOT if name == 'plugin' else OLD) / f'{name}_bench.bin', np.float32).reshape(240, 4)
        results[name] = dict(mib=model['mib'], p50=values[0], worst_p99=values[1], long_p50=values[2],
                             long_p99=values[3], medians=np.median(short, axis=1).tolist(), rank=quality(scores, ref['scores']))
    groups = trace(ROOT / 'plugin_trace.sqlite', 32)
    assert all(group == groups[0] and group.count('specialized') == 32 for group in groups)
    baseline = trace(EDGE / 'fc2_20261223/smooth_profile.sqlite', 32)
    post = '__myl_DivErfAddMulMulMulMinMaxRounCast_'
    assert all(len(group) == 439 and sum(kernel.startswith(post) for kernel in group) == 32 for group in baseline)
    assert all(not any(kernel.startswith(post) for kernel in group) for group in groups)
    before = Counter(groups[0][index - 1] for index, name in enumerate(groups[0]) if name == 'specialized')
    assert before == {'copyVectorizedKernel': 32}
    layers = read(ROOT / 'plugin_layers.json')
    plugins = [row for row in layers if row['LayerType'] == 'PluginV2']
    assert len(plugins) == 32 and all('Int8' in row[role][0]['Format/Datatype'] for row in plugins for role in ['Inputs', 'Outputs'])
    native, smooth, plugin = [results[key] for key in ('input80', 'smooth', 'plugin')]
    delta = {key: reduction(smooth[key], plugin[key]) for key in ['p50', 'long_p50', 'worst_p99', 'long_p99']}
    rank_delta = -reduction(smooth['rank']['mse'], plugin['rank']['mse'])
    passed = bool(plugin['p50'] <= (smooth['p50'] + native['p50']) / 2 and rank_delta <= 5)
    record = dict(micro=micro(), full=results, vs_smooth_pct=delta, vs_input80_pct=reduction(native['p50'], plugin['p50']),
                  rank_mse_increase_pct=rank_delta, screen_pass=passed, kernels=len(groups[0]), pre_plugin=before,
                  graph_kernels=Counter(groups[0]), plan=config['engines']['plugin'], library=config['library'])
    save(ROOT / 'audit.json', record)
    print(results, delta, rank_delta, passed, len(groups[0]), before)


if __name__ == '__main__':
    main()
