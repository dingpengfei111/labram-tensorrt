import os
from setup_fusion import ROOT, SPEC, launch, locked, read, save, sha


class Segments:
    def __init__(self, mode, buffers):
        import tensorrt_bindings as trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engines = []
        self.contexts = []
        records = read(ROOT / 'segments.json')['engines']
        for index in range(32):
            name = f'{mode}_{index}'
            path = ROOT / f'{name}.plan'
            assert sha(path) == records[name]['plan']
            engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            self.engines.append(engine)
            context = engine.create_execution_context()
            self.contexts.append(context)
            for position, tensor in enumerate((buffers.inputs[index], buffers.outputs[index])):
                key = engine.get_tensor_name(position)
                assert engine.get_tensor_mode(key) == (trt.TensorIOMode.INPUT, trt.TensorIOMode.OUTPUT)[position]
                assert tuple(engine.get_tensor_shape(key)) == (1, *tensor.shape)
                assert context.set_tensor_address(key, tensor.data_ptr())

    def run(self):
        import torch
        stream = torch.cuda.current_stream().cuda_stream
        for context in self.contexts:
            assert context.execute_async_v3(stream)


def validate(buffers, graphs, function, config):
    import numpy as np
    import torch
    from bench_utils import data
    inputs, ort = data('rank')
    weights, deq, bias, post = buffers.params
    samples = [-200, -128.5, -127.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 126.5, 127.5, 200]
    factors = torch.tensor(samples, device='cuda').repeat(267)[:3200].contiguous()
    function(torch.zeros_like(buffers.inputs[0]), weights[0], deq[0], torch.full_like(bias[0], 8),
             factors / 8, buffers.outputs[0], buffers.temp, config, True)
    assert torch.equal(buffers.outputs[0], factors.round().clamp(-128, 127).to(torch.int8).expand(129, -1))
    results = {}
    for name, graph in graphs.items():
        results[name] = torch.empty_like(ort)
        for position, source in enumerate(inputs):
            buffers.inputs.copy_(source)
            buffers.outputs.fill_(99)
            graph.replay()
            results[name][position].copy_(buffers.outputs)
    assert torch.equal(results['fused'], results['split'])
    reference = torch.empty_like(ort)
    for index in range(32):
        matrix = inputs[:, index].contiguous().view(-1, 800)
        packed = weights[index].T.contiguous()
        acc = torch._int_mm(matrix, packed)
        assert acc.dtype == torch.int32
        independent = matrix[[0, 128, -1]].cpu().numpy().astype(np.int64) @ packed.cpu().numpy().astype(np.int64)
        np.testing.assert_array_equal(acc[[0, 128, -1]].cpu().numpy(), independent)
        value = acc.float() * deq[index] + bias[index]
        gelu = value * (1 + torch.erf(value / np.sqrt(2.0))) * 0.5
        reference[:, index] = (gelu * post[index]).round().clamp(-128, 127).to(torch.int8).view(-1, 129, 3200)
    stats = {}
    for name, left, right in [('fused_vs_int32', results['fused'], reference), ('fused_vs_ort', results['fused'], ort),
                              ('fused_vs_smooth', results['fused'], results['smooth']), ('smooth_vs_ort', results['smooth'], ort),
                              ('split_vs_fused', results['split'], results['fused'])]:
        delta = (left.short() - right).abs()
        changes = torch.count_nonzero(delta, dim=(0, 2, 3)).tolist()
        stats[name] = dict(elements=delta.numel(), mismatches=sum(changes), by_block=changes,
                           last_row=torch.count_nonzero(delta[:, :, -1]).item(), maximum=delta.max().item())
        print(name, sum(changes), stats[name]['maximum'])
        if name in ('fused_vs_int32', 'fused_vs_ort'):
            assert stats[name]['maximum'] <= 1 and sum(changes) / delta.numel() <= 0.0001
    return stats


def compare():
    import numpy as np
    import torch
    from bench_utils import Buffers, capture, data, timings
    from fc1_kernel import run_fc1
    from tail_kernel import run_tail
    freeze = read(ROOT / 'freeze.json')
    tuning = read(ROOT / 'tuning.json')
    assert freeze['tail'] == sha(ROOT / 'tail_kernel.py') and freeze['tuning'] == sha(ROOT / 'tuning.json')
    assert freeze['protocol'] == sha(ROOT / 'protocol.json') == read(ROOT / 'extract.json')['files']['protocol.json']
    assert tuning['kernel'] == sha(ROOT / 'fc1_kernel.py') and tuning['utils'] == sha(ROOT / 'bench_utils.py')
    config = freeze['winner']
    function = run_tail if len(config) == 7 else run_fc1
    buffers = Buffers()
    buffers.inputs.copy_(data('fit')[0][0])

    def custom(fused):
        for args in buffers.calls:
            compiled = function(*args, buffers.temp, config, fused)
        return compiled

    engines = {mode: Segments(mode, buffers) for mode in ['native', 'smooth']}
    graphs = {mode: capture(engine.run) for mode, engine in engines.items()}
    graphs.update(split=capture(lambda: custom(False)), fused=capture(lambda: custom(True)))
    if os.getenv('TRACE_FC1'):
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for name, graph in graphs.items():
            with torch.cuda.nvtx.range(name):
                for _ in range(12):
                    graph.replay()
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    compiled = custom(True)
    (ROOT / 'fused.cubin').write_bytes(compiled.asm['cubin'])
    (ROOT / 'fused.ptx').write_text(compiled.asm['ptx'])
    assert 's32.s8.s8.s32' in compiled.asm['ptx']
    stats = validate(buffers, graphs, function, config)
    rounds = []
    names = list(graphs)
    for step in range(SPEC['rounds']):
        buffers.inputs.copy_(data('rank')[0][step])
        order = names[step // 2:] + names[:step // 2]
        if step % 2:
            order.reverse()
        ordered = [graphs[name] for name in order]
        timings(ordered, SPEC['warmup'])
        raw = timings(ordered, SPEC['samples'])
        rounds.append(dict(zip(order, raw.T.tolist(), strict=True)))
        print('us/32', {key: round(np.median(times), 2) for key, times in rounds[-1].items()})
    save(ROOT / 'compare.json', dict(config=config, gpu=torch.cuda.get_device_name(), freeze=sha(ROOT / 'freeze.json'),
         segments=sha(ROOT / 'segments.json'), regs=compiled.n_regs, spills=compiled.n_spills, stats=stats, rounds=rounds))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        locked()
        import torch
        with torch.cuda.stream(torch.cuda.Stream()):
            compare()
    else:
        launch('compare_fc1')
