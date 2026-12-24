import os
import shutil

import onnx
from onnx import numpy_helper
import numpy as np

from paths import ROOT, ROUND, OLD, locked, launch, read, save, sha


def export(name, keep, other):
    baseline = ROUND / 'input80.onnx'
    smooth = OLD / 'smooth.onnx'
    assert sha(baseline) == read(ROUND / 'input80.json')['sha256'] == read(OLD / 'export.json')['parent']
    assert sha(smooth) == read(OLD / 'export.json')['digest']
    assert len(set(keep)) == len(keep) and set(keep) <= set(range(32))
    model = onnx.load(smooth if other else baseline)
    donor = onnx.load(baseline if other else smooth)
    graph = model.graph
    weights = {value.name: value for value in graph.initializer}
    source = {value.name: value for value in donor.graph.initializer}
    nodes = {node.name: node for node in graph.node}
    donor_nodes = {node.name: node for node in donor.graph.node}
    producers = {out: node for node in graph.node for out in node.output}
    remove = set()
    insert = {}
    replacements = set()
    for block in range(32):
        if (block in keep) == other:
            continue
        first = f'/blocks.{block}/mlp/act/Mul_1_output_0'
        matmul = nodes[f'/blocks.{block}/mlp/fc2/MatMul']
        dequant = producers[matmul.input[1]]
        quant = nodes[first + '_QuantizeLinear']
        assert dequant.op_type == 'DequantizeLinear' and list(weights[dequant.input[0]].dims) == [3200, 800]
        for key in [quant.input[1], dequant.input[0], dequant.input[1]]:
            assert key not in replacements and list(weights[key].dims) == list(source[key].dims)
            weights[key].CopyFrom(source[key])
            replacements.add(key)
        for key in [quant.input[2], dequant.input[2]]:
            assert not np.any(numpy_helper.to_array(weights[key])) and not np.any(numpy_helper.to_array(source[key]))
        quant.CopyFrom(donor_nodes[quant.name])
        if other:
            remove.update([first + '_mul', first + '_inverse'])
        else:
            graph.initializer.append(source[first + '_inverse'])
            insert[quant.name] = donor_nodes[first + '_mul']
    ordered = []
    for node in graph.node:
        if node.name in insert:
            ordered.append(insert[node.name])
        if node.name not in remove:
            ordered.append(node)
    del graph.node[:]
    graph.node.extend(ordered)
    for tensor in list(graph.initializer):
        if tensor.name in remove:
            graph.initializer.remove(tensor)
    assert len(graph.node) == 1898 + 32 * int(other) + len(keep)
    assert sum(node.op_type == 'QuantizeLinear' for node in graph.node) == 128
    assert len(replacements) == 3 * (32 - len(keep) if other else len(keep))
    onnx.checker.check_model(model)
    path = ROOT / f'{name}.onnx'
    if path.exists():
        raise FileExistsError(path)
    onnx.save(model, path)
    record = dict(path=str(path), digest=sha(path), keep=sorted(keep), other=other, protocol=sha(ROOT / 'protocol.json'))
    save(ROOT / f'{name}_export.json', record)
    return record


def build_variants():
    locked()
    import build
    build.ROOT = ROOT
    build.torch.cuda.init()
    build.trt.init_libnvinfer_plugins(build.LOGGER, '')
    if not (ROOT / 'tactics.cache').exists():
        shutil.copyfile(OLD / 'tactics.cache', ROOT / 'tactics.cache')
    groups = {'onlyfc2': (list(range(32)), False), 'nofc2': ([], True)}
    if 'MASKS' in os.environ:
        groups = {key: (keep, True) for key, keep in read(ROOT / 'masks.json').items()}
    for name, (keep, other) in groups.items():
        print('building', name, flush=True)
        if (ROOT / f'{name}_export.json').exists():
            record = read(ROOT / f'{name}_export.json')
            assert record['keep'] == sorted(keep) and record['other'] == other and record['protocol'] == sha(ROOT / 'protocol.json')
        else:
            record = export(name, keep, other)
        build.build(name, record)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        build_variants()
    else:
        launch('variants')
