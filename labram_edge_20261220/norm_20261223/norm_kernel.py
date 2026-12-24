import os
from norm_env import ROOT, FC1, locked, launch, read, save, sha

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def norm_quant(source, affine, target, FUSED: tl.constexpr):
    positions = tl.arange(0, 1024)
    valid = positions < 800
    offsets = tl.program_id(0) * 800 + positions
    values = tl.load(source + offsets, valid, other=0.0)
    mean = tl.sum(values, axis=0) / 800.0
    centered = tl.where(valid, values - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / 800.0
    gamma = tl.load(affine + positions, valid, other=0.0)
    bias = tl.load(affine + 800 + positions, valid, other=0.0)
    output = centered * tl.rsqrt(variance + 1.0e-6) * gamma + bias
    if FUSED:
        step = tl.load(affine + 1600)
        codes = tl.clamp(libdevice.rint(output / step), -128.0, 127.0).to(tl.int8)
        tl.store(target + offsets, codes, valid)
    else:
        tl.store(target + offsets, output, valid)


@triton.jit
def quant_only(source, affine, target):
    offsets = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    valid = offsets < 103200
    values = tl.load(source + offsets, valid, other=0.0)
    step = tl.load(affine + 1600)
    tl.store(target + offsets, tl.clamp(libdevice.rint(values / step), -128.0, 127.0).to(tl.int8), valid)


def main():
    from bench_utils import capture, timings
    record = read(ROOT / 'collected.json')['files']

    def load(name):
        path = ROOT / f'{name}.npy'
        assert sha(path) == record[path.name]
        return torch.from_numpy(np.load(path)).cuda()

    params = load('norm_params')
    fit = load('fit')
    sample = fit[0].clone()
    target = torch.empty_like(sample, dtype=torch.int8)
    work = torch.empty_like(sample[0])
    calls = list(zip(sample, params, target, strict=True))

    def run(warps, fused=True):
        for source, packed, output in calls:
            compiled = norm_quant[(129,)](source, packed, output if fused else work, fused, num_warps=warps)
            if not fused:
                quant_only[(101,)](work, packed, output)
        return compiled

    def verify(split, frames, graph):
        path = FC1 / f'{split}.npz'
        assert sha(path) == read(FC1 / 'extract.json')['files'][path.name]
        ort = torch.from_numpy(np.load(path)['inputs']).cuda()
        output = torch.empty_like(ort)
        for position, frame in enumerate(frames):
            sample.copy_(frame)
            graph.replay()
            output[position].copy_(target)
        mean = frames.double().mean(dim=-1, keepdim=True)
        centered = frames.double() - mean
        normalized = centered / (centered.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        reference = ((normalized * params[:, 0, None] + params[:, 1, None]) / params[:, 2, None]).round().clamp(-128, 127)
        errors = {}
        for name, expected in [('ort', ort), ('fp64', reference)]:
            delta = (output.short() - expected.short()).abs()
            changed = torch.count_nonzero(delta, dim=(0, 2, 3)).tolist()
            maximum = delta.max().item()
            assert maximum <= 1 and sum(changed) <= 1e-4 * delta.numel()
            errors[name] = dict(elements=delta.numel(), mismatch=sum(changed), maximum=maximum, by_layer=changed)
        return errors, output

    warps = [1, 2, 4, 8]
    graphs = [capture(lambda: run(count)) for count in warps]
    errors = [verify('fit', fit, graph)[0] for graph in graphs]
    timings(graphs, 600)
    times = np.vstack([timings(graphs, 100), timings(graphs[::-1], 100)[:, ::-1]])
    chosen = int(np.argmin(np.median(times, axis=0)))
    best = warps[chosen]
    compiled = run(best)
    meta = compiled.metadata
    assert meta.global_scratch_size == meta.profile_scratch_size == 0
    binary = ROOT / 'norm.cubin'
    binary.write_bytes(compiled.asm['cubin'])
    (ROOT / 'norm.ptx').write_text(compiled.asm['ptx'])
    header = ROOT / 'launch_config.hpp'
    launch_params = f'constexpr unsigned normThreads = {32 * best};\nconstexpr unsigned normShared = {meta.shared};\n'
    header.write_text(launch_params)
    save(ROOT / 'chosen.json', dict(warps=warps, best=best, shared=meta.shared, regs=compiled.n_regs,
         spills=compiled.n_spills, fit=errors, us=times.tolist(), binary=sha(binary), config=sha(header)))
    rank = load('rank')
    fused = graphs[chosen]
    split = capture(lambda: run(best, False))
    rank_errors, actual = verify('rank', rank, fused)
    split_errors, split_codes = verify('rank', rank, split)
    assert torch.equal(actual, split_codes) and split_errors == rank_errors
    timings([fused, split], 700)
    raw = np.vstack([timings([fused, split], 150), timings([split, fused], 150)[:, ::-1]])
    save(ROOT / 'norm_check.json', dict(rank=rank_errors, split_mismatches=0, choices=sha(ROOT / 'chosen.json'),
         columns=['fused', 'split'], us=raw.tolist()))
    print('usec/32', np.median(times, axis=0), best, meta.shared, np.median(raw, axis=0))
    print({key: item['mismatch'] for key, item in rank_errors.items()})


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        locked()
        with torch.cuda.stream(torch.cuda.Stream()):
            main()
    else:
        launch('norm_kernel')
