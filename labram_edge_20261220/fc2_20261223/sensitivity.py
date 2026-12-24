import os

import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch.nn import functional

from paths import EDGE, OLD, ROOT, ROUND, launch, locked, read, save, sha
from model import load, start, step, tokens


def fc2_weights(path):
    graph = onnx.load(path).graph
    tensors = {item.name: item for item in graph.initializer}
    nodes = {node.name: node for node in graph.node}
    producers = {output: node for node in graph.node for output in node.output}

    def tensor(key):
        return torch.from_numpy(numpy_helper.to_array(tensors[key]).copy()).float().cuda()

    result = []
    for index in range(32):
        matmul = nodes[f'/blocks.{index}/mlp/fc2/MatMul']
        weight = producers[matmul.input[1]]
        activation = producers[matmul.input[0]]
        inverse = f'/blocks.{index}/mlp/act/Mul_1_output_0_inverse'
        assert not tensor(weight.input[2]).any() and not tensor(activation.input[2]).any()
        matrix = tensor(weight.input[0]) * tensor(weight.input[1])
        assert matrix.shape == (3200, 800)
        result.append((matrix.T.contiguous(), tensor(activation.input[1]), tensor(inverse) if inverse in tensors else 1.0))
    return result


def nmse(value, reference):
    return (value - reference).square().sum() / reference.square().sum().clamp_min(1e-20)


@torch.inference_mode()
def main():
    locked()
    start()
    model = load().cuda()
    fixtures = EDGE / 'docker_gpu_20261221/delivery/fixtures'
    signal = fixtures / 'calibration.npy'
    assert sha(signal) == read(fixtures / 'manifest.json')[signal.name]
    assert not set(read(EDGE / 'three_days/fit_indices.json')) & set(read(EDGE / 'three_days/rank_indices.json'))
    assert sha(ROUND / 'input80.onnx') == read(OLD / 'export.json')['parent']
    assert sha(OLD / 'smooth.onnx') == read(OLD / 'export.json')['digest']
    choices = [fc2_weights(path) for path in [ROUND / 'input80.onnx', OLD / 'smooth.onnx']]
    batches = torch.from_numpy(np.load(signal)).cuda().split(16)
    assert len(batches) == 5 and len(batches[-1]) == 16
    losses = torch.zeros((5, 32, 2, 3), device='cuda', dtype=torch.float64)
    for batch_id, batch in enumerate(batches):
        values = [tokens(model, batch)]
        hidden = []

        def collect(layer, args):
            hidden.append(args[0])

        for index, block in enumerate(model.encoder.blocks):
            handle = block.mlp.fc2.register_forward_pre_hook(collect)
            values.append(step(block, values[-1], index, set(), {}))
            handle.remove()
        reference = model.encoder.norm(values[-1])[:, 1:]
        logits = model.readout(reference)
        torch.testing.assert_close(logits, model(batch), rtol=0.001, atol=0.01)
        for index, block in enumerate(model.encoder.blocks):
            actual = block.mlp.fc2(hidden[index])
            variants = []
            for weights in choices:
                matrix, scale, inverse = weights[index]
                codes = (hidden[index] * inverse / scale).round().clamp(-128, 127)
                projected = functional.linear(codes * scale, matrix, block.mlp.fc2.bias)
                variants.append(values[index+1] + block.gamma_2 * (projected - actual))
            state = torch.cat(variants)
            for suffix in range(index + 1, 32):
                state = step(model.encoder.blocks[suffix], state, suffix, set(), {})
            features = model.encoder.norm(state)[:, 1:]
            for side, final in enumerate(features.chunk(2)):
                drift = model.readout(final) - logits
                losses[batch_id, index, side] = torch.stack([nmse(variants[side], values[index+1]),
                     nmse(final, reference), drift.var(1, unbiased=False).mean()])
        print('finished calibration batch', batch_id, flush=True)
    data = losses.cpu().numpy()
    assert np.isfinite(data).all() and (data >= 0).all()
    np.save(ROOT / 'losses.npy', data)
    averages = data.mean(0)
    gain = averages[:, 0] - averages[:, 1]
    order = np.argsort(-gain, axis=0, kind='stable')
    masks = {f'logit{budget}': order[:budget, 2].tolist() for budget in (8, 12, 16)}
    masks.update(local16=order[:16, 0].tolist(), global16=order[:16, 1].tolist(),
                 random16=np.random.default_rng(20261223).permutation(32)[:16].tolist())
    save(ROOT / 'masks.json', masks)
    save(ROOT / 'sensitivity.json', dict(metrics=['local_nmse', 'global_nmse', 'centered_mse'],
         average=averages.tolist(), gain=gain.tolist(), sorted_layers=order.T.tolist(), calibration=sha(signal),
         losses=sha(ROOT / 'losses.npy'), masks=sha(ROOT / 'masks.json')))
    print('masks', masks, flush=True)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('sensitivity')
