from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import tensorrt_bindings as trt
import torch

from project import ROOT, SPEC, read, save, sha

LOGGER = trt.Logger(trt.Logger.WARNING)


def build(name, record):
    path = Path(record['path'])
    np.testing.assert_equal(sha(path), record['digest'])
    plan = ROOT/f'{name}.plan'
    receipt = ROOT/f'{name}_build.json'
    if receipt.exists() and plan.exists():
        data = read(receipt)
        if data['plan'] == sha(plan) and data['source'] == record['digest'] and data['script'] == sha(__file__):
            print('reuse',name,flush=True)
            return
        raise ValueError('Stale engine: use a new experiment directory')
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError([str(parser.get_error(index)) for index in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2<<30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = 3
    if name != 'fp32':
        config.set_flag(trt.BuilderFlag.FP16)
    if name not in ('fp32','fp16','dynamic'):
        config.set_flag(trt.BuilderFlag.INT8)
    if name == 'dynamic':
        profile = builder.create_optimization_profile()
        profile.set_shape('window', *((batch,128,200) for batch in SPEC['profile']))
        config.add_optimization_profile(profile)
    cache_file = ROOT/'tactics.cache'
    cache = config.create_timing_cache(cache_file.read_bytes() if cache_file.exists() else b'')
    if not config.set_timing_cache(cache, False):
        raise RuntimeError('Timing cache incompatible')
    begin = time.monotonic()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError('Builder rejected graph')
    elapsed = time.monotonic()-begin
    plan.write_bytes(serialized)
    cache_file.write_bytes(config.get_timing_cache().serialize())
    runtime = trt.Runtime(LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError('Invalid plan')
    inspector = engine.create_engine_inspector()
    context = engine.create_execution_context()
    if name == 'dynamic' and not context.set_input_shape('window',(1,128,200)):
        raise RuntimeError('Dynamic dimensions not set')
    inspector.execution_context = context
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))['Layers']
    save(ROOT/f'{name}_layers.json',layers)
    formats = Counter(value.get('Format/Datatype','') for layer in layers for value in layer.get('Inputs',[]))
    kinds = Counter(layer['LayerType'] for layer in layers)
    save(receipt,dict(name=name, runtime=trt.__version__, gpu=torch.cuda.get_device_name(), plan=sha(plan),
         source=record['digest'], mib=plan.stat().st_size/2**20, build_s=elapsed, script=sha(__file__),
         layers=len(layers), kinds=kinds, inputs=formats, context_bytes=engine.device_memory_size_v2,
         profile=SPEC['profile'] if name=='dynamic' else [1,1,1], flags=int(config.flags)))
    print('built',name, round(elapsed,2), len(layers),formats.most_common(6),flush=True)


def main():
    os.fstat(int(os.environ['EXPERIMENT_GPU_LOCK_FD']))
    torch.cuda.init()
    trt.init_libnvinfer_plugins(LOGGER, '')
    models = read(ROOT/'models.json')
    np.testing.assert_equal(models['protocol'], sha(ROOT/'protocol.json'))
    errors = {}
    for name in ['fp16','fp32','input80','min80','pct80','entropy80','dynamic']:
        print('start', name, flush=True)
        try:
            build(name, models['models'][name])
        except RuntimeError as error:
            errors[name] = str(error)
            print(name, error, flush=True)
    save(ROOT/'build_errors.json', errors)
    if errors:
        raise RuntimeError(list(errors))


if __name__ == '__main__':
    main()
