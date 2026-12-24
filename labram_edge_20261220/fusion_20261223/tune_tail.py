import os
from setup_fusion import ROOT, launch, locked, read, save, sha


def main():
    locked()
    import numpy as np
    import torch
    from bench_utils import Buffers, capture, data, timings
    from tail_kernel import run_tail
    from fc1_kernel import run_fc1
    original = read(ROOT / 'tuning.json')
    assert original['kernel'] == sha(ROOT / 'fc1_kernel.py')
    with torch.cuda.stream(torch.cuda.Stream()):
        buffers = Buffers()
        inputs, outputs = data('fit')
        buffers.inputs.copy_(inputs[0])
        buffers.run(original['winner'])
        reference = buffers.outputs.clone()

        def run(config):
            function = run_tail if len(config) == 7 else run_fc1
            for args in buffers.calls:
                compiled = function(*args, buffers.temp, config, True)
            return compiled

        trials = []
        for shape in [(64, 64, 4), (128, 64, 4), (32, 128, 4), (64, 128, 4), (32, 64, 4), (64, 64, 2)]:
            for depth, stages, unroll, grouped in [(64, 3, 1, True), (64, 4, 1, False), (64, 4, 1, True),
                                                    (64, 3, 2, True), (128, 3, 1, True), (64, 5, 1, True)]:
                config = [*shape[:2], depth, shape[-1], stages, unroll, grouped]
                compiled = run(config)
                assert torch.equal(reference, buffers.outputs)
                graph = capture(lambda: run(config))
                times = timings([graph], 25)[:, 0]
                trials.append(dict(config=config, median_us=float(np.median(times)), regs=compiled.n_regs,
                                   spills=compiled.n_spills, samples=times.tolist()))
                print(config, round(np.median(times), 2), compiled.n_regs, compiled.n_spills)
        shortlist = [original['winner']] + [row['config'] for row in sorted(trials, key=lambda row: row['median_us'])[:5]]
        graphs = [capture(lambda: run(config)) for config in shortlist]
        for source, expected in zip(inputs, outputs, strict=True):
            buffers.inputs.copy_(source)
            graphs[0].replay()
            reference.copy_(buffers.outputs)
            assert (reference.short() - expected).abs().max().item() <= 1
            for graph in graphs[1:]:
                graph.replay()
                assert torch.equal(reference, buffers.outputs)
        times = np.vstack([timings(graphs, 60), timings(graphs[::-1], 60)[:, ::-1]])
        winner = shortlist[np.argmin(np.median(times, axis=0))]
        print('Frozen', winner, np.median(times, axis=0))
        save(ROOT / 'freeze.json', dict(winner=winner, trials=trials, shortlist=shortlist, paired_us=times.tolist(),
             tail=sha(ROOT / 'tail_kernel.py'), tuning=sha(ROOT / 'tuning.json'), protocol=sha(ROOT / 'protocol.json')))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('tune_tail')
