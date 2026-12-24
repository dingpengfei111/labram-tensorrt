import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

from norm_env import ROOT, EDGE, FC1, OLD, inputs, read, save, sha


def segment(model, start, end, shape):
    needed = {end}
    selected = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            selected.append(node)
            needed.update(key for key in node.input if key != start)
    tensors = [item for item in model.graph.initializer if item.name in needed]
    graph = helper.make_graph(selected[::-1], 'block',
        [helper.make_tensor_value_info(start, TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info(end, TensorProto.FLOAT, [1, 129, 800])], tensors)
    part = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(part)
    return part


def run(part, frames):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(part.SerializeToString(), opts, providers=['CPUExecutionProvider'])
    name = part.graph.input[0].name
    result = np.empty((len(frames), 129, 800), dtype=np.float32)
    for position, frame in enumerate(frames):
        result[position] = session.run(None, {name: frame[None]})[0][0]
    assert np.isfinite(result).all()
    return result


def nmse(values, target):
    return float(np.mean(np.square(values - target), dtype=np.float64) / np.mean(np.square(target), dtype=np.float64))


def main():
    teacher_path, quant_path = EDGE / 'd32_fp.onnx', OLD / 'smooth.onnx'
    assert sha(teacher_path) == read(EDGE / 'd32_pc.json')['source']
    assert sha(quant_path) == read(FC1 / 'extract.json')['source']
    teacher, student = onnx.load(teacher_path), onnx.load(quant_path)
    tensors = {item.name: numpy_helper.to_array(item) for item in student.graph.initializer}
    fit, rank = inputs()
    training = np.load(fit)
    screening = np.load(rank)[::24]
    assert len(training) == 80 and len(screening) == 10
    frames = np.concatenate([training, screening])
    first = '/ScatterND_1_output_0'
    target = run(segment(teacher, 'window', first, [1, 128, 200]), frames)
    baseline = run(segment(student, 'window', first, [1, 128, 200]), frames)
    np.testing.assert_array_equal(target, baseline)
    corrected = baseline
    metrics, shifts = [], []
    for index in range(32):
        end = f'/blocks.{index}/Add_1_output_0'
        reference = run(segment(teacher, first, end, [1, 129, 800]), target)
        block = segment(student, first, end, [1, 129, 800])
        stacked = run(block, np.concatenate((baseline, corrected, target[80:])))
        baseline, raw, isolated = np.split(stacked, [90, 180])
        gamma = tensors[f'encoder.blocks.{index}.gamma_2'].astype(np.float64)
        error = np.mean(reference[:80] - raw[:80], axis=(0, 1), dtype=np.float64)
        shift = (error * gamma / (np.square(gamma) + 1e-4)).astype(np.float32)
        np.testing.assert_allclose(gamma * (error - gamma * shift), shift * 1e-4, atol=1e-7, rtol=1e-4)
        shifts.append(shift)
        updated = (raw + (gamma * shift).astype(np.float32))
        assert nmse(updated[:80], reference[:80]) <= nmse(raw[:80], reference[:80]) + 1e-10
        item = next(tensor for tensor in block.graph.initializer if tensor.name == f'encoder.blocks.{index}.mlp.fc2.bias')
        item.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(item) + shift, item.name))
        corrected = run(block, corrected)
        np.testing.assert_allclose(updated, corrected, atol=1e-4, rtol=1e-5)
        metrics.append(dict(layer=index, isolated=nmse(isolated, reference[80:]), propagated=nmse(baseline[80:], reference[80:]),
                            corrected=nmse(corrected[80:], reference[80:]), calibration_before=nmse(raw[:80], reference[:80]),
                            calibration_after=nmse(corrected[:80], reference[:80]), max_abs_shift=float(abs(shift).max())))
        print(index, metrics[-1], flush=True)
        target, first = reference, end
    np.save(ROOT / 'shifts.npy', np.stack(shifts))
    save(ROOT / 'reconstruction.json', dict(layers=metrics, shifts=sha(ROOT / 'shifts.npy'), fit=sha(fit), rank=sha(rank),
         protocol=sha(ROOT / 'protocol.json'), source=sha(quant_path), teacher=sha(teacher_path), script=sha(ROOT / 'reconstruct.py')))


if __name__ == '__main__':
    main()
