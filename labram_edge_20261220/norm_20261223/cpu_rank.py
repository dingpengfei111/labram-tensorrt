import sys
import time
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

from norm_env import ROOT, OLD, ROUND, FC1, inputs, read, save, sha
from analyze import quality


def main(mode):
    assert mode in ('smooth', 'corrected')
    path = OLD / 'smooth.onnx'
    assert sha(path) == read(FC1 / 'extract.json')['source']
    model = onnx.load(path)
    digest = None
    if mode == 'corrected':
        digest = sha(ROOT / 'shifts.npy')
        assert digest == read(ROOT / 'reconstruction.json')['shifts']
        shifts = np.load(ROOT / 'shifts.npy')
        tensors = {item.name: item for item in model.graph.initializer}
        assert shifts.shape == (32, 800)
        for index, shift in enumerate(shifts):
            bias = tensors[f'encoder.blocks.{index}.mlp.fc2.bias']
            bias.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(bias) + shift, bias.name))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    rank = np.load(inputs()[1])
    ref = np.load(ROUND / 'fp_rank.npz')
    np.testing.assert_array_equal(ref['ids'], np.arange(240))
    start = time.monotonic()
    rows = []
    for index, frame in enumerate(rank):
        rows.append(session.run(['logits'], {'window': frame[None]})[0])
        if index % 60 == 59:
            print(mode, index + 1, round(time.monotonic() - start, 2))
    scores = np.concatenate(rows)
    assert scores.shape == (240, 4)
    metrics = quality(scores, ref['scores'])
    grouped = [quality(left, right) for left, right in zip(np.split(scores, 2), np.split(ref['scores'], 2), strict=True)]
    np.testing.assert_allclose(metrics['mse'], np.mean([item['mse'] for item in grouped]))
    result = ROOT / f'cpu_{mode}.npy'
    np.save(result, scores)
    save(ROOT / f'cpu_{mode}.json', dict(ort=ort.__version__, metrics=metrics, dates=grouped, shifts=digest,
        source=sha(path), scores=sha(result), reference=sha(ROUND / 'fp_rank.npz'), script=sha(ROOT / 'cpu_rank.py')))
    print(mode, metrics, grouped)


if __name__ == '__main__':
    main(sys.argv[1])
