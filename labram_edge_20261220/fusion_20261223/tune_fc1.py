import os
from setup_fusion import ROOT, launch, locked, save, sha


def main():
    locked()
    import numpy as np
    import torch
    import triton
    from bench_utils import Buffers, capture, data, timings
    with torch.cuda.stream(torch.cuda.Stream()):
        buffers = Buffers()
        inputs, outputs = data('fit')
        candidates = []
        for tile_rows, tile_cols, warps in [(32, 64, 2), (32, 128, 4), (64, 32, 2), (64, 64, 4),
                                             (64, 128, 4), (128, 32, 4), (128, 64, 4), (128, 128, 8),
                                             (64, 64, 2), (32, 64, 4), (16, 128, 2), (16, 64, 2)]:
            for tile_depth, stages in [(32, 3), (64, 3), (64, 4)]:
                config = [tile_rows, tile_cols, tile_depth, warps, stages]
                buffers.inputs.copy_(inputs[0])
                compiled = buffers.run(config)
                graph = capture(lambda: buffers.run(config))
                errors = []
                for source, reference in zip(inputs, outputs, strict=True):
                    buffers.inputs.copy_(source)
                    graph.replay()
                    delta = (buffers.outputs.short() - reference).abs()
                    assert delta.max().item() <= 1
                    errors.append(torch.count_nonzero(delta).item())
                assert sum(errors) / outputs.numel() <= 0.0001
                times = timings([graph], 25)[:, 0]
                row = dict(config=config, median_us=float(np.median(times)), errors=errors,
                           regs=compiled.n_regs, spills=compiled.n_spills, samples=times.tolist())
                candidates.append(row)
                print(config, round(row['median_us'], 2), sum(errors), row['regs'], row['spills'])
        finalists = sorted(candidates, key=lambda row: row['median_us'])[:5]
        graphs = [capture(lambda: buffers.run(row['config'])) for row in finalists]
        paired = np.vstack([timings(graphs, 40), timings(graphs[::-1], 40)[:, ::-1]])
        for row, times in zip(finalists, paired.T, strict=True):
            row['recheck_us'] = float(np.median(times))
            row['recheck'] = times.tolist()
        winner = min(finalists, key=lambda row: row['recheck_us'])['config']
        print('Frozen', winner)
        save(ROOT / 'tuning.json', dict(winner=winner, candidates=candidates, torch=torch.__version__,
             triton=triton.__version__, kernel=sha(ROOT / 'fc1_kernel.py'), utils=sha(ROOT / 'bench_utils.py')))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('tune_fc1')
