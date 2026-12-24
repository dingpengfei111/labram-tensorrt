from collections import Counter
import numpy as np
import onnx
import onnxruntime as ort
import torch

from project import EDGE, ROOT, SECOND, SPEC, PREV, ranking, read, save, sha, validate, windows
from model import load


def main():
    validate()
    torch.set_num_threads(4)
    net = load()
    data = ranking()
    target = ROOT/'dynamic.onnx'
    torch.onnx.export(net, torch.from_numpy(data[:2]), target, opset_version=17, dynamo=False,
                      input_names=['window'], output_names=['logits'],
                      dynamic_axes={'window':{0:'batch'},'logits':{0:'batch'}})
    del net
    models = {}
    for name in SPEC['trt']:
        if name in ('fp32','fp16'):
            path = EDGE/'d32_fp.onnx'
        elif name == 'dynamic':
            path = target
        else:
            path = SECOND/f'{name}.onnx'
            np.testing.assert_equal(sha(path), read(SECOND/'selection.json')['metrics'][name]['digest'])
        onnx.checker.check_model(str(path))
        graph = onnx.load(path).graph
        counts = Counter(node.op_type for node in graph.node)
        block = [dict(name=node.name, op=node.op_type, inputs=list(node.input), outputs=list(node.output))
                 for node in graph.node if node.name.startswith('/blocks.0/')]
        save(ROOT/f'{name}_block0.json', block)
        models[name] = dict(path=str(path), digest=sha(path), ops=counts, block0=len(block))
        print(name, counts['MatMul'], counts['QuantizeLinear'],len(block),flush=True)
        del graph
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    session = ort.InferenceSession(str(target), options, providers=['CPUExecutionProvider'])
    reference = np.load(SECOND/'fp_rank.npz')['scores']
    checks = {}
    for batch in SPEC['batches']:
        out = session.run(['logits'], {'window':data[:batch]})[0]
        np.testing.assert_equal(out.shape, (batch,4))
        np.testing.assert_allclose(out, reference[:batch], rtol=1e-3, atol=2e-3)
        checks[batch] = float(np.abs(out-reference[:batch]).max())
    prior = np.load(PREV/'fp_day.npz')
    np.testing.assert_array_equal(prior['ids'],np.arange(len(windows())))
    np.testing.assert_equal(str(prior['digest']),models['fp32']['digest'])
    np.save(ROOT/'screen.npy',data)
    save(ROOT/'models.json',dict(models=models, dynamic_ort_max_error=checks, reference=sha(PREV/'fp_day.npz'),
                                protocol=sha(ROOT/'protocol.json'), screen=sha(ROOT/'screen.npy')))
    print(checks)


if __name__ == '__main__':
    main()
