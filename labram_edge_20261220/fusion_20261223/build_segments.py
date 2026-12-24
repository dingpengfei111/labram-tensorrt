import json
import os
from collections import Counter

from setup_fusion import ROOT, OLD, SPEC, launch, locked, read, save, sha


def main():
    locked()
    import tensorrt_bindings as trt
    files = read(ROOT / 'extract.json')['files']
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    runtime = trt.Runtime(logger)
    cache = builder.create_builder_config().create_timing_cache((OLD / 'tactics.cache').read_bytes())
    info = {}
    for index in range(SPEC['layers']):
        for mode in ['smooth', 'native']:
            name = f'{mode}_{index}'
            source = ROOT / f'{name}.onnx'
            assert sha(source) == files[source.name]
            network = builder.create_network(0)
            parser = trt.OnnxParser(network, logger)
            if not parser.parse(source.read_bytes()):
                raise ValueError([str(parser.get_error(num)) for num in range(parser.num_errors)])
            config = builder.create_builder_config()
            config.clear_flag(trt.BuilderFlag.TF32)
            config.set_flag(trt.BuilderFlag.INT8)
            config.set_flag(trt.BuilderFlag.FP16)
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            config.builder_optimization_level = 3
            assert config.set_timing_cache(cache, False)
            plan = builder.build_serialized_network(network, config)
            assert plan is not None
            path = ROOT / f'{name}.plan'
            path.write_bytes(bytes(plan))
            engine = runtime.deserialize_cuda_engine(plan)
            for position in (0, 1):
                key = engine.get_tensor_name(position)
                assert engine.get_tensor_dtype(key) == trt.int8 and engine.get_tensor_format(key) == trt.TensorFormat.LINEAR
            inspector = engine.create_engine_inspector()
            layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))['Layers']
            info[name] = dict(plan=sha(path), layers=layers)
            if index == 0:
                print(name, [(layer['LayerType'], layer.get('TacticName')) for layer in layers])
    print(Counter(tuple(layer['LayerType'] for layer in item['layers']) for item in info.values()))
    save(ROOT / 'segments.json', dict(version=trt.__version__, engines=info))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('build_segments')
