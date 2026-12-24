import numpy as np
import onnx
from onnx import numpy_helper

from norm_env import ROOT, ROUND, FC1, read, save, sha
from analyze import quality


def main():
    shifts = np.load(ROOT / 'shifts.npy')
    graphs, tactics = [], []
    for name in ['norm', 'corrected']:
        path = ROOT / f'{name}.onnx'
        build = read(ROOT / f'{name}_build.json')
        assert sha(path) == build['source'] and build['script'] == sha(ROOT / 'build_norm.py')
        graphs.append(onnx.load(path).graph)
        layers = read(ROOT / f'{name}_layers.json')
        tactics.append([(row['LayerType'], row.get('TacticName'), row.get('TacticValue')) for row in layers])
    assert graphs[0].node == graphs[1].node
    changed = []
    for left, right in zip(graphs[0].initializer, graphs[1].initializer, strict=True):
        assert left.name == right.name
        if left != right:
            index = int(left.name.split('.')[2])
            assert left.name == f'encoder.blocks.{index}.mlp.fc2.bias'
            np.testing.assert_array_equal(numpy_helper.to_array(left) + shifts[index], numpy_helper.to_array(right))
            changed.append(index)
    assert sorted(changed) == list(range(32))
    chosen = read(ROOT / 'chosen.json')
    assert chosen['binary'] == sha(ROOT / 'norm.cubin') == read(ROOT / 'offline/compile.json')[str(chosen['best'])]['sha']
    assert sha(FC1 / 'plugin.cpp') == read(FC1 / 'plugin_export.json')['source']
    cpu = {}
    for name in ['smooth', 'corrected']:
        receipt = read(ROOT / f'cpu_{name}.json')
        path = ROOT / f'cpu_{name}.npy'
        assert receipt['scores'] == sha(path) and receipt['script'] == sha(ROOT / 'cpu_rank.py')
        assert receipt['reference'] == sha(ROUND / 'fp_rank.npz')
        assert receipt['shifts'] == (sha(ROOT / 'shifts.npy') if name == 'corrected' else None)
        metrics = quality(np.load(path), np.load(ROUND / 'fp_rank.npz')['scores'])
        assert metrics == receipt['metrics']
        cpu[name] = metrics
    screen = read(ROOT / 'screen.json')
    measured = screen['results']
    gains = {}
    for name in ['plugin', 'smooth']:
        times = measured[name]
        new = measured['norm']
        gains[name] = dict(us=(times['p50'] - new['p50']) * 1000, pct=100 * (1 - new['p50'] / times['p50']),
                           win_rounds=sum(left < right for left, right in zip(new['rounds'], times['rounds'], strict=True)))
    assert read(ROOT / 'results.json')['freeze'] == sha(ROOT / 'freeze.json')
    summary = dict(changed_bias_layers=sorted(changed), same_inspector_tactics=tactics[0] == tactics[1], cpu=cpu,
                   gpu_gains=gains, screen=sha(ROOT / 'screen.json'), acceptance=sha(ROOT / 'results.json'),
                   source={path.name: sha(path) for pattern in ['*.py', '*.cpp', '*.sh'] for path in ROOT.glob(pattern)})
    save(ROOT / 'evidence.json', summary)
    print(gains, 'same reported tactics:', summary['same_inspector_tactics'])


if __name__ == '__main__':
    main()
