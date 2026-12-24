import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

from setup_fusion import ROOT, EDGE, GPU, OLD, ROUND, SPEC, read, save, sha


def slice_graph(model, start, end, prefix, unsmoothed):
    needed = {end}
    selected = []
    for node in reversed(model.graph.node):
        if not needed.intersection(node.output):
            continue
        if node.op_type == 'QuantizeLinear' and unsmoothed:
            node = helper.make_node('QuantizeLinear', [prefix, *node.input[1:]], [end], name=node.name)
        needed.update(value for value in node.input if value != start)
        selected.append(node)
    params = [item for item in model.graph.initializer if item.name in needed]
    if unsmoothed:
        params = [unsmoothed.get(item.name, item) for item in params]
    graph = helper.make_graph(selected[::-1], 'fc1',
                              [helper.make_tensor_value_info(start, TensorProto.INT8, [1, 129, 800])],
                              [helper.make_tensor_value_info(end, TensorProto.INT8, [1, 129, 3200])], params)
    segment = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(segment)
    return segment


def main():
    source = OLD / 'smooth.onnx'
    assert sha(source) == read(OLD / 'smooth_build.json')['source']
    original = ROUND / 'input80.onnx'
    assert sha(original) == read(GPU / 'input80_build.json')['source']
    original_steps = {item.name: item for item in onnx.load(original).graph.initializer
                      if item.name.endswith('/mlp/act/Mul_1_output_0_scale')}
    assert len(original_steps) == 32
    model = onnx.load(source)
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    producers = {value: node for node in graph.node for value in node.output}
    tensors = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    weights, names = [], []
    for index in range(SPEC['layers']):
        prefix = f'/blocks.{index}/mlp/'
        first, second = [nodes[prefix + layer + '/MatMul'] for layer in ('fc1', 'fc2')]
        weight = producers[first.input[1]]
        assert any(attr.name == 'axis' and attr.i == 1 for attr in weight.attribute)
        assert not tensors[weight.input[2]].any()
        for layer, width in [(first, 800), (second, 3200)]:
            dequant = producers[layer.input[0]]
            quant = producers[dequant.input[0]]
            assert quant.op_type == 'QuantizeLinear' and dequant.op_type == 'DequantizeLinear'
            assert quant.input[1:] == dequant.input[1:] and not tensors[quant.input[2]].any()
            assert tensors[quant.input[1]].shape == ()
            names.append(quant.output[0])
            graph.output.append(helper.make_tensor_value_info(names[-1], TensorProto.INT8, [1, 129, width]))
        post = prefix + 'act/Mul_1_output_0'
        assert producers[quant.input[0]].input[:] == [post, post + '_inverse']
        for mode, steps in [('smooth', {}), ('native', original_steps)]:
            segment = slice_graph(model, *names[-2:], post, steps)
            onnx.save(segment, ROOT / f'{mode}_{index}.onnx')
        step = tensors[producers[first.input[0]].input[1]]
        weights.append((tensors[weight.input[0]].T, step * tensors[weight.input[1]],
                        tensors[f'encoder.blocks.{index}.mlp.fc1.bias'],
                        tensors[post + '_inverse'] / tensors[quant.input[1]]))
    params = dict(zip(['weight', 'deq', 'bias', 'post'], map(np.stack, zip(*weights)), strict=True))
    assert params['weight'].shape == (32, 3200, 800) and params['weight'].dtype == np.int8
    assert all(np.isfinite(value).all() for value in params.values())
    np.savez(ROOT / 'params.npz', **params)
    fixtures = EDGE / 'docker_gpu_20261221/delivery/fixtures'
    fit, rank = fixtures / 'calibration.npy', GPU / 'screen.npy'
    assert sha(fit) == read(fixtures / 'manifest.json')[fit.name]
    assert sha(rank) == read(GPU / 'models.json')['screen']
    assert not set(read(EDGE / 'three_days/fit_indices.json')) & set(read(EDGE / 'three_days/rank_indices.json'))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    for split, path in [('fit', fit), ('rank', rank)]:
        samples = np.load(path)[SPEC[split]]
        results = [session.run(names, {'window': frame[None]}) for frame in samples]
        inputs, outputs = [np.stack([np.concatenate(row[offset::2]) for row in results]) for offset in (0, 1)]
        print(split, inputs.shape, outputs.shape)
        np.savez(ROOT / f'{split}.npz', inputs=inputs, outputs=outputs)
    save(ROOT / 'extract.json', dict(ort=ort.__version__, source=sha(source), original=sha(original),
         fit=sha(fit), rank=sha(rank), files={path.name: sha(path) for pattern in ('*.npz', '*.onnx', 'protocol.json', 'extract_fc1.py')
                                             for path in ROOT.glob(pattern)}))


if __name__ == '__main__':
    main()
