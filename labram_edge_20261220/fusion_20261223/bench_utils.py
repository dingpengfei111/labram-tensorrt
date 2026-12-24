import numpy as np
import torch

from setup_fusion import ROOT, SPEC, read, sha
from fc1_kernel import run_fc1


def data(name):
    path = ROOT / f'{name}.npz'
    assert sha(path) == read(ROOT / 'extract.json')['files'][path.name]
    with np.load(path) as arrays:
        return [torch.from_numpy(np.ascontiguousarray(arrays[key])).cuda() for key in arrays.files]


class Buffers:
    def __init__(self):
        self.params = data('params')
        self.inputs = torch.empty((32, 129, 800), device='cuda', dtype=torch.int8)
        self.outputs = torch.empty((32, 129, 3200), device='cuda', dtype=torch.int8)
        self.temp = torch.empty((129, 3200), device='cuda', dtype=torch.float32)
        self.calls = list(zip(self.inputs, *self.params, self.outputs, strict=True))

    def run(self, config, fused=True):
        for args in self.calls:
            compiled = run_fc1(*args, self.temp, config, fused)
        return compiled


def capture(function):
    graph = torch.cuda.CUDAGraph()
    function()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        function()
    for _ in range(SPEC['warmup']):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def timings(graphs, samples):
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(len(graphs) + 1)] for _ in range(samples)]
    for row in events:
        row[0].record()
        for graph, event in zip(graphs, row[1:], strict=True):
            graph.replay()
            event.record()
    torch.cuda.synchronize()
    return np.array([[left.elapsed_time(right) * 1000 for left, right in zip(row, row[1:])] for row in events])
