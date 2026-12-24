import json
import os
from collections import Counter

import numpy as np

from paths import ROOT, OLD, ROUND, locked, launch, read, save, sha
from analyze import quality, timing, verify_files


def build():
    locked()
    import tensorrt_bindings as trt
    import torch
    torch.cuda.init()
    path = OLD / 'smooth.onnx'
    assert sha(path) == read(OLD / 'smooth_build.json')['source']
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, '')
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError([str(parser.get_error(index)) for index in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.clear_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = 3
    cache = config.create_timing_cache((OLD / 'tactics.cache').read_bytes())
    assert config.set_timing_cache(cache, False)
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    plan = ROOT / 'nohalf.plan'
    plan.write_bytes(serialized)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    inspector = engine.create_engine_inspector()
    context = engine.create_execution_context()
    inspector.execution_context = context
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))['Layers']
    save(ROOT / 'nohalf_layers.json', layers)
    counts = Counter(row['Inputs'][0]['Format/Datatype'] for row in layers if row['LayerType'] == 'gemm')
    assert counts == {'Int8': 128, 'Float': 65}
    conv = [row['Inputs'][0]['Format/Datatype'] for row in layers if row['LayerType'] == 'CaskConvolution']
    save(ROOT / 'nohalf_build.json', dict(plan=sha(plan), source=sha(path), flags=int(config.flags),
         runtime=trt.__version__, mib=plan.stat().st_size/2**20, gemm=counts, conv=conv))


def compare():
    verify_files('nohalf_bench', 'nohalf')
    ort = np.load(OLD / 'ort_rank.npy')
    fp = np.load(ROUND / 'fp_rank.npz')['scores']
    summary = {}
    for name in ['smooth', 'nohalf']:
        data = np.fromfile(ROOT / f'{name}_bench.bin', np.float32).reshape(-1, 4)
        summary[name] = dict(vs_ort=quality(data, ort), vs_fp=quality(data, fp), timing=timing(name + '_bench'))
    np.testing.assert_allclose(summary['smooth']['vs_ort']['mse'], read(OLD / 'results.json')['diagnostics']['trt_vs_ort']['centered_mse'])
    save(ROOT / 'precision_check.json', summary)
    print(summary)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        build()
    else:
        from measure import measure
        if not (ROOT / 'nohalf_build.json').exists():
            launch('precision_check')
        measure('nohalf', 'bench', '')
        compare()
