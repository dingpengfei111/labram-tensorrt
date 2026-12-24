import ctypes
import json
import os
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper

from norm_env import ROOT, FC1, OLD, locked, launch, read, save, sha


def export(name):
    source = FC1 / 'plugin.onnx'
    assert sha(source) == read(FC1 / 'plugin_export.json')['digest']
    assert sha(ROOT / 'norm_params.npy') == read(ROOT / 'collected.json')['files']['norm_params.npy']
    parameters = np.load(ROOT / 'norm_params.npy')
    model = onnx.load(source)
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    params = {item.name: item for item in graph.initializer}
    if name == 'corrected':
        reconstruction = read(ROOT / 'reconstruction.json')
        assert reconstruction['shifts'] == sha(ROOT / 'shifts.npy') and reconstruction['protocol'] == sha(ROOT / 'protocol.json')
        shifts = np.load(ROOT / 'shifts.npy')
        assert shifts.shape == (32, 800) and np.isfinite(shifts).all()
    else:
        assert name == 'norm'
    remove = set()
    for index in range(32):
        norm = nodes[f'/blocks.{index}/norm2/LayerNormalization']
        quant = nodes[norm.output[0] + '_QuantizeLinear']
        plugin = nodes[f'/blocks.{index}/mlp/fused']
        assert plugin.input[0] == quant.output[0] and plugin.op_type == 'LabramFc1Sm80'
        for position, key in enumerate([*norm.input[1:], quant.input[1]]):
            np.testing.assert_array_equal(parameters[index, position], numpy_helper.to_array(params[key]))
        payload = plugin.attribute[0].t.raw_data + parameters[index].ravel()[:1601].tobytes()
        assert len(payload) == 2598400 + 6404
        plugin.CopyFrom(helper.make_node('LabramNormFc1Sm80', [norm.input[0]], list(plugin.output), domain='labram',
                        name=f'/blocks.{index}/mlp/norm_fc1', payload=numpy_helper.from_array(np.frombuffer(payload, np.int8))))
        remove.update([norm.name, quant.name])
        if name == 'corrected':
            item = params[f'encoder.blocks.{index}.mlp.fc2.bias']
            item.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(item) + shifts[index], item.name))
    kept = [node for node in graph.node if node.name not in remove]
    needed = {value for node in kept for value in node.input}
    tensors = [tensor for tensor in graph.initializer if tensor.name in needed]
    del graph.node[:], graph.initializer[:]
    graph.node.extend(kept)
    graph.initializer.extend(tensors)
    onnx.checker.check_model(model)
    path = ROOT / f'{name}.onnx'
    onnx.save(model, path)
    return path


def build_engine(name):
    import build
    trt = build.trt
    path = export(name)
    builder = trt.Builder(build.LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, build.LOGGER)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError([str(parser.get_error(index)) for index in range(parser.num_errors)])
    plugins = [layer for layer in network if layer.type == trt.LayerType.PLUGIN_V2]
    assert len(plugins) == 32
    for layer in plugins:
        layer.set_output_type(0, trt.int8)
        layer.precision = trt.float32
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = 3
    cache = config.create_timing_cache((OLD / 'tactics.cache').read_bytes())
    assert config.set_timing_cache(cache, False)
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    runtime = trt.Runtime(build.LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))['Layers']
    kinds = Counter(row['LayerType'] for row in layers)
    assert kinds['PluginV2'] == 32
    plan = ROOT / f'{name}.plan'
    plan.write_bytes(bytes(serialized))
    save(ROOT / f'{name}_layers.json', layers)
    save(ROOT / f'{name}_build.json', dict(plan=sha(plan), source=sha(path), runtime=trt.__version__, kinds=kinds,
         mib=plan.stat().st_size / 2**20, library=sha(ROOT / 'libnorm.so'), script=sha(ROOT / 'build_norm.py'),
         context_bytes=engine.device_memory_size_v2, launch=read(ROOT / 'build_norm_launch.json')))
    print(name, kinds)


def main():
    locked()
    import build
    build.torch.cuda.init()
    chosen = read(ROOT / 'chosen.json')
    assert sha(ROOT / 'chosen.json') == read(ROOT / 'norm_check.json')['choices']
    assert chosen['binary'] == sha(ROOT / 'norm.cubin') and chosen['config'] == sha(ROOT / 'launch_config.hpp')
    assert sha(FC1 / 'fused.cubin') == read(FC1 / 'plugin_export.json')['binary']
    library = ctypes.CDLL(str(ROOT / 'libnorm.so'), mode=ctypes.RTLD_GLOBAL)
    assert library and build.trt.get_plugin_registry().get_plugin_creator('LabramNormFc1Sm80', '1', '')
    for name in os.environ.get('BUILD_ARMS', 'norm corrected').split():
        if (ROOT / f'{name}_build.json').exists():
            raise FileExistsError(name)
        build_engine(name)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('build_norm')
