from collections import Counter
import os
import shutil
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch

from probe import EDGE, ROOT, ROUND, inputs, load, projections, tokens, forward, read, save, sha, start

GPU = EDGE / 'gpu_20261221'
sys.path.insert(0, str(GPU))
CONFIG = read(ROOT / 'engine_protocol.json')


@torch.inference_mode()
def export():
    pilot = read(ROOT / 'pilot.json')['results']
    selected = min((name for name in pilot if '_sq_' in name),
                   key=lambda name: (pilot[name]['changes'], pilot[name]['centered_mse']))
    assert selected == CONFIG['choice'] == f"all_sq_{CONFIG['alpha']}"
    encoder = load().cuda()
    layers = [layer for block in encoder.encoder.blocks for layer in projections(block)]
    maxima = {}

    def collect(layer, args):
        maximum = args[0].abs().amax((0, 1))
        maxima[layer] = torch.maximum(maxima.get(layer, maximum), maximum)

    hooks = [layer.register_forward_pre_hook(collect) for layer in layers]
    calibration, _ = inputs()
    for batch in tokens(encoder, calibration).split(16):
        forward(encoder, batch, set(), {})
    for hook in hooks:
        hook.remove()
    source = ROUND / 'input80.onnx'
    receipt = read(ROUND / 'input80.json')
    assert sha(source) == receipt['sha256'] and receipt['parent'] == read(ROUND / 'collection.json')['source']
    model = onnx.load(source)
    graph = model.graph
    initial = {tensor.name: tensor for tensor in graph.initializer}
    producer = {output: node for node in graph.node for output in node.output}
    consumers = Counter(value for node in graph.node for value in node.input)
    matmuls = [node for node in graph.node if node.op_type == 'MatMul' and node.input[1] in producer
               and producer[node.input[1]].op_type == 'DequantizeLinear']
    assert len(matmuls) == len(layers) == 128
    inserted = {}

    def replace(name, value):
        tensor = initial[name]
        assert list(tensor.dims) == list(value.shape) and np.isfinite(value).all()
        tensor.CopyFrom(numpy_helper.from_array(value, name))

    for index, (node, layer) in enumerate(zip(matmuls, layers, strict=True)):
        role = ('attn', 'attn/proj', 'mlp/fc1', 'mlp/fc2')[index % 4]
        assert node.name == f'/blocks.{index // 4}/{role}/MatMul'
        quant = producer[producer[node.input[0]].input[0]]
        dequant = producer[node.input[1]]
        assert quant.op_type == 'QuantizeLinear' and helper.get_attribute_value(dequant.attribute[0]) == 1
        weight = layer.weight
        maximum = maxima[layer].clamp_min(1e-5)
        alpha = CONFIG['alpha']
        scale = maximum.pow(alpha) / weight.abs().amax(0).clamp_min(1e-5).pow(1 - alpha)
        smoothed = weight * scale
        step = smoothed.abs().amax(1).clamp_min(1e-12) / 127
        packed = (smoothed / step[:, None]).round().clamp(-127, 127).to(torch.int8)
        replace(dequant.input[0], packed.T.contiguous().cpu().numpy())
        replace(dequant.input[1], step.cpu().numpy())
        replace(quant.input[1], ((maximum / scale).max() / 127).cpu().numpy())
        first = quant.input[0]
        inverse = scale.reciprocal().cpu().numpy()
        if index % 4 in (0, 2):
            norm = producer[first]
            assert norm.op_type == 'LayerNormalization' and consumers[first] == 1
            for param in norm.input[1:]:
                assert consumers[param] == 1
                replace(param, numpy_helper.to_array(initial[param]) * inverse)
        else:
            graph.initializer.append(numpy_helper.from_array(inverse, first + '_inverse'))
            quant.input[0] = first + '_smooth'
            inserted[quant.name] = helper.make_node('Mul', [first, first + '_inverse'], [quant.input[0]], name=first + '_mul')
    assert len(inserted) == 64 and sum(node.op_type == 'QuantizeLinear' for node in graph.node) == 128
    ordered = []
    for node in graph.node:
        if node.name in inserted:
            ordered.append(inserted[node.name])
        ordered.append(node)
    del graph.node[:]
    graph.node.extend(ordered)
    path = ROOT / 'smooth.onnx'
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return dict(path=str(path), digest=sha(path), parent=receipt['sha256'], pilot=sha(ROOT / 'pilot.json'),
                config=sha(ROOT / 'engine_protocol.json'), folded=64, explicit=len(inserted))


if __name__ == '__main__':
    import build
    start()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == read(GPU / 'build_launch.json')['card']['uuid']
    build.ROOT = ROOT
    build.trt.init_libnvinfer_plugins(build.LOGGER, '')
    if not (ROOT / 'tactics.cache').exists():
        shutil.copyfile(GPU / 'tactics.cache', ROOT / 'tactics.cache')
    record = export()
    save(ROOT / 'export.json', record)
    build.build('smooth', record)
