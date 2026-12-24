import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

from norm_env import ROOT, FC1, OLD, inputs, read, save, sha


def main():
    source = OLD / 'smooth.onnx'
    assert sha(source) == read(FC1 / 'extract.json')['source']
    model = onnx.load(source)
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    tensors = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    names, parameters = [], []
    for index in range(32):
        norm = nodes[f'/blocks.{index}/norm2/LayerNormalization']
        quant = nodes[norm.output[0] + '_QuantizeLinear']
        assert norm.input[0] == f'/blocks.{index}/Add_output_0' and not tensors[quant.input[2]].any()
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in norm.attribute}
        assert attrs['axis'] == -1 and attrs['epsilon'] == np.float32(1e-6)
        gamma, bias, step = [tensors[name] for name in [*norm.input[1:], quant.input[1]]]
        assert gamma.shape == bias.shape == (800,) and step.shape == () and step > 0
        parameters.append(np.stack((gamma, bias, np.full_like(gamma, step))))
        names.append(norm.input[0])
        graph.output.append(helper.make_tensor_value_info(names[-1], TensorProto.FLOAT, [1, 129, 800]))
    np.save(ROOT / 'norm_params.npy', np.stack(parameters))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    for split, path in zip(['fit', 'rank'], inputs(), strict=True):
        indices = read(FC1 / 'protocol.json')[split]
        frames = np.load(path)[indices]
        samples = np.stack([np.concatenate(session.run(names, {'window': frame[None]})) for frame in frames])
        assert samples.shape == (len(frames), 32, 129, 800) and np.isfinite(samples).all()
        np.save(ROOT / f'{split}.npy', samples)
        print(split, samples.shape)
    save(ROOT / 'collected.json', dict(source=sha(source), files={path.name: sha(path) for path in ROOT.glob('*.npy')}))


if __name__ == '__main__':
    main()
