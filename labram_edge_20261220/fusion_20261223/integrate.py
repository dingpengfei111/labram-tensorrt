import ctypes
import os
import json
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper

from setup_fusion import ROOT, OLD, launch, locked, read, save, sha


def export():
    record = read(ROOT / 'compare.json')
    assert record['config'] == [64, 64, 64, 4, 4, 1, False]
    assert all(np.median(row['fused']) < np.median(row['smooth']) for row in record['rounds'])
    assert sha(OLD / 'smooth.onnx') == read(ROOT / 'extract.json')['source']
    assert sha(ROOT / 'params.npz') == read(ROOT / 'extract.json')['files']['params.npz']
    model = onnx.load(OLD / 'smooth.onnx')
    model.opset_import.append(helper.make_opsetid('labram', 1))
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    producers = {out: node for node in graph.node for out in node.output}
    with np.load(ROOT / 'params.npz') as arrays:
        params = [arrays[key] for key in ['weight', 'deq', 'bias', 'post']]
    for index in range(32):
        prefix = f'/blocks.{index}/mlp/'
        start = producers[nodes[prefix + 'fc1/MatMul'].input[0]].input[0]
        end = nodes[prefix + 'act/Mul_1_output_0_QuantizeLinear']
        payload = b''.join(array[index].tobytes() for array in params)
        assert len(payload) == 2598400
        end.CopyFrom(helper.make_node('LabramFc1Sm80', [start], list(end.output), domain='labram', name=prefix + 'fused',
                                     payload=numpy_helper.from_array(np.frombuffer(payload, np.int8))))
    needed = {value.name for value in graph.output}
    kept = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(node.input)
    tensors = [tensor for tensor in graph.initializer if tensor.name in needed]
    del graph.node[:], graph.initializer[:]
    graph.node.extend(kept[::-1])
    graph.initializer.extend(tensors)
    assert sum(node.op_type == 'LabramFc1Sm80' for node in graph.node) == 32
    onnx.checker.check_model(model)
    path = ROOT / 'plugin.onnx'
    onnx.save(model, path)
    return dict(path=str(path), digest=sha(path), library=sha(ROOT / 'libfc1.so'), binary=sha(ROOT / 'fused.cubin'),
                compare=sha(ROOT / 'compare.json'), source=sha(ROOT / 'plugin.cpp'))


def main():
    locked()
    import build
    build.ROOT = ROOT
    build.torch.cuda.init()
    library = ctypes.CDLL(str(ROOT / 'libfc1.so'), mode=ctypes.RTLD_GLOBAL)
    assert library and build.trt.get_plugin_registry().get_plugin_creator('LabramFc1Sm80', '1', '')
    record = export()
    save(ROOT / 'plugin_export.json', record)
    trt = build.trt
    builder = trt.Builder(build.LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, build.LOGGER)
    if not parser.parse_from_file(record['path']):
        raise RuntimeError([str(parser.get_error(index)) for index in range(parser.num_errors)])
    plugins = [layer for layer in network if layer.type == trt.LayerType.PLUGIN_V2]
    assert len(plugins) == 32
    for layer in plugins:
        layer.set_output_type(0, trt.int8)
        layer.precision = trt.int8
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
    plan = ROOT / 'plugin.plan'
    plan.write_bytes(bytes(serialized))
    save(ROOT / 'plugin_layers.json', layers)
    kinds = Counter(row['LayerType'] for row in layers)
    save(ROOT / 'plugin_build.json', dict(plan=sha(plan), source=record['digest'], runtime=trt.__version__,
         kinds=kinds, flags=int(config.flags), mib=plan.stat().st_size / 2**20, context_bytes=engine.device_memory_size_v2))
    print(kinds)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('integrate')
