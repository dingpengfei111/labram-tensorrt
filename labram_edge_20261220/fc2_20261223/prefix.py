import os
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch

from paths import ROOT, GPU, OLD, read, save, sha, launch, locked


def extract():
    source = OLD / 'smooth.onnx'
    assert sha(source) == read(OLD / 'smooth_build.json')['source']
    model = onnx.load(source)
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    by_output = {value: node for node in graph.node for value in node.output}
    tensors = {item.name: item for item in graph.initializer}
    multiply = nodes['/blocks.0/attn/MatMul']
    dequant = by_output[multiply.input[0]]
    quant = by_output[dequant.input[0]]
    norm = by_output[quant.input[0]]
    weight = by_output[multiply.input[1]]
    assert norm.op_type == 'LayerNormalization' and quant.op_type == 'QuantizeLinear'
    assert not numpy_helper.to_array(tensors[quant.input[2]]).any() and not numpy_helper.to_array(tensors[weight.input[2]]).any()
    arrays = [numpy_helper.to_array(tensors[key]).copy() for key in [quant.input[1], weight.input[0], weight.input[1]]]
    outputs = [norm.input[0], norm.output[0], dequant.output[0], multiply.output[0]]
    names = set(outputs)
    selected = []
    for node in reversed(graph.node):
        if names.intersection(node.output):
            selected.append(node)
            names.update(node.input)
    prefix = helper.make_graph(list(reversed(selected)), 'first_qkv_diagnostic', list(graph.input),
             [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 129, 2400 if index == 3 else 800])
              for index, name in enumerate(outputs)], [value for value in graph.initializer if value.name in names])
    probe = helper.make_model(prefix, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(probe)
    return probe.SerializeToString(), outputs, arrays


def infer(graph, names, inputs, half):
    import tensorrt_bindings as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph):
        raise ValueError([str(parser.get_error(index)) for index in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.INT8)
    if half:
        config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = 3
    cache = config.create_timing_cache((OLD / 'tactics.cache').read_bytes())
    assert config.set_timing_cache(cache, False)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    import json
    detail = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))['Layers']
    save(ROOT / f'prefix_{int(half)}_layers.json', detail)
    buffers = {}
    for key in ['window', *names]:
        assert engine.get_tensor_dtype(key) == trt.float32 and engine.get_tensor_format(key) == trt.TensorFormat.LINEAR
        buffers[key] = torch.empty(tuple(context.get_tensor_shape(key)), device='cuda', dtype=torch.float32)
        assert context.set_tensor_address(key, buffers[key].data_ptr())
    outputs = []
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for frame in inputs:
            buffers['window'].copy_(torch.from_numpy(frame[None]))
            assert context.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            outputs.append([buffers[key].cpu().numpy().copy()[0] for key in names])
    return [np.stack(items) for items in zip(*outputs)], dict(Counter(row['Inputs'][0]['Format/Datatype']
             for row in detail if row['LayerType'] == 'CaskConvolution'))


@torch.inference_mode()
def main():
    locked()
    import onnxruntime as ort
    torch.backends.cuda.matmul.allow_tf32 = False
    graph, names, (scale, matrix, steps) = extract()
    assert sha(GPU / 'screen.npy') == read(GPU / 'models.json')['screen']
    indices = np.arange(0, 240, 24)
    inputs = np.load(GPU / 'screen.npy')[indices]
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(graph, options, providers=['CPUExecutionProvider'])
    outputs = [session.run(names, {'window': frame[None]}) for frame in inputs]
    reference = [np.concatenate(items) for items in zip(*outputs)]
    ref_codes = np.rint(reference[2] / scale).astype(np.int32)
    assert matrix.shape == (800, 2400) and np.max(abs(matrix.astype(np.int32))) <= 127
    packed = torch.from_numpy(matrix).float().cuda()
    results = {}
    for mode in ['ort', 'trt_half_allowed', 'trt_half_disabled']:
        tensors, conv = (reference, {}) if mode == 'ort' else infer(graph, names, inputs, mode == 'trt_half_allowed')
        codes = np.rint(tensors[2] / scale).astype(np.int32)
        direct = np.clip(np.rint(tensors[1] / scale), -128, 127).astype(np.int32)
        restored = (torch.from_numpy(codes).float().cuda() @ packed).cpu().numpy() * scale * steps
        assert np.isfinite(restored).all() and (codes >= -128).all() and (codes <= 127).all()
        first = codes[0, :2].astype(np.int64) @ matrix.astype(np.int64)
        np.testing.assert_allclose(restored[0, :2], first * float(scale) * steps, rtol=1e-6, atol=1e-7)
        stats = dict(conv=conv, elements=codes.size, changed=int((codes != ref_codes).sum()),
                     changed_per_window=(codes != ref_codes).sum((1, 2)).tolist(),
                     self_round_mismatch=int((codes != direct).sum()), max_code_delta=int(abs(codes-ref_codes).max()),
                     max_abs_vs_ort=[float(abs(left-right).max()) for left, right in zip(tensors, reference, strict=True)],
                     same_code_mm_max_abs=float(abs(tensors[3]-restored).max()))
        print(mode, stats, flush=True)
        results[mode] = stats
    save(ROOT / 'prefix.json', dict(outputs=names, rank_indices=indices.tolist(), results=results, ort=ort.__version__, scale=float(scale)))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('prefix')
