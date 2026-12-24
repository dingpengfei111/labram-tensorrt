from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
EDGE = ROOT.parent
sys.path.insert(0, str(EDGE / 'three_days'))
from base import read, save, sha
from model import forward, load, projections, start, tokens, weight_qdq

SPEC = read(ROOT / 'protocol.json')
ROUND = EDGE / 'round2'
FIXTURES = EDGE / 'docker_gpu_20261221/delivery/fixtures'


def compare(scores, reference):
    assert scores.shape == reference.shape and np.isfinite(scores).all()
    delta = scores.astype(np.float64) - reference
    mse = np.var(delta, axis=1).mean()
    pairs = delta[:, :, None] - delta[:, None, :]
    np.testing.assert_allclose(mse, np.square(pairs).mean() / 2, atol=1e-14)
    changes = int(np.count_nonzero(scores.argmax(1) != reference.argmax(1)))
    return dict(changes=changes, centered_mse=float(mse), max_abs=float(abs(delta).max()))


def inputs():
    manifest = read(FIXTURES / 'manifest.json')
    for name in ['calibration.npy', 'acceptance.npy']:
        assert sha(FIXTURES / name) == manifest[name]
    assert sha(ROUND / 'ranking.npy') == manifest['acceptance.npy']
    assert sha(ROUND / 'observations.npz') == read(ROUND / 'input80.json')['calibration']
    calibration = np.load(FIXTURES / 'calibration.npy')
    ranking = np.load(ROUND / 'ranking.npy')
    assert calibration.shape == (80, 128, 200) and ranking.shape == (240, 128, 200)
    assert not set(read(EDGE / 'three_days/fit_indices.json')) & set(read(EDGE / 'three_days/rank_indices.json'))
    return torch.from_numpy(calibration).cuda(), torch.from_numpy(ranking).cuda()


def activation_hook(mode, scale, divisor):
    def transform(module, args):
        value = args[0]
        if divisor is not None:
            value = value / divisor
        if mode == 'fp16':
            return (value.half().float(),)
        if mode == 'fp32':
            return (value,)
        step = scale if mode == 'static' else value.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        return ((value / step).round().clamp(-128, 127) * step,)
    return transform


def quantize(weight, bits):
    if bits == 32:
        return weight
    if bits == 16:
        return weight.half().float()
    if bits == 8:
        return weight_qdq(weight)
    assert bits == 4 and weight.shape[1] % 32 == 0
    grouped = weight.reshape(-1, 32)
    step = grouped.abs().amax(1, keepdim=True).clamp_min(1e-12) / 7
    return ((grouped / step).round().clamp(-7, 7) * step).reshape_as(weight)


@torch.inference_mode()
def main():
    start()
    encoder = load().cuda()
    layers = [layer for block in encoder.encoder.blocks for layer in projections(block)]
    assert len(layers) == 128 and all(layer.bias is None for layer in layers[::4])
    original = [layer.weight for layer in layers]
    calibration, ranking = inputs()
    reference = np.load(ROUND / 'fp_rank.npz')['scores']
    observed = np.load(ROUND / 'observations.npz')
    peaks = torch.tensor(observed['min80'][::2], device='cuda')
    channel_max = [weight.new_zeros(weight.shape[1]) for weight in original]

    def collect(index):
        def record(module, args):
            maximum = args[0].abs().amax((0, 1))
            channel_max[index] = torch.maximum(channel_max[index], maximum)
        return record

    def predict(states):
        return torch.cat([forward(encoder, batch, set(), {}) for batch in states.split(SPEC['batch'])]).cpu().numpy()

    hooks = [layer.register_forward_pre_hook(collect(index)) for index, layer in enumerate(layers)]
    predict(tokens(encoder, calibration))
    for hook in hooks:
        hook.remove()
    measured = torch.stack([value.max() for value in channel_max])
    peak_error = float((measured / peaks - 1).abs().max())
    print('Calibration peak max relative difference', peak_error)
    assert peak_error < 0.01
    states = tokens(encoder, ranking)
    results = {}
    batch_scores = {}

    def evaluate(name, bits, activation, alpha=None, roles=(), restore=()):
        handles = []
        for index, layer in enumerate(layers):
            weight = original[index]
            scale = peaks[index] / 127
            divisor = None
            if alpha is not None and index % 4 in roles:
                maximum = channel_max[index].clamp_min(1e-5)
                divisor = maximum.pow(alpha) / weight.abs().amax(0).clamp_min(1e-5).pow(1 - alpha)
                weight = weight * divisor
                scale = (maximum / divisor).max() / 127
            high = index % 4 in restore
            layer.weight = torch.nn.Parameter(quantize(weight, 16 if high else bits), requires_grad=False)
            handles.append(layer.register_forward_pre_hook(activation_hook('fp16' if high else activation, scale, divisor)))
        scores = predict(states)
        for hook in handles:
            hook.remove()
        batch_scores[name] = scores
        results[name] = compare(scores, reference)
        print(name, results[name], flush=True)

    evaluate('fp32', 32, 'fp32')
    assert results['fp32']['changes'] == 0 and results['fp32']['centered_mse'] < 1e-4
    for bits, mode in [(16, 'fp16'), (8, 'fp32'), (32, 'static'), (8, 'fp16'), (16, 'static'),
                       (8, 'static'), (8, 'token'), (4, 'fp16')]:
        evaluate(f'w{bits}_{mode}', bits, mode)
    for role, name in enumerate(SPEC['roles']):
        evaluate('restore_' + name, 8, 'static', restore=(role,))
    for scope, roles in [('ln', (0, 2)), ('all', (0, 1, 2, 3))]:
        evaluate(f'{scope}_identity', 32, 'fp32', 0.5, roles)
        assert results[f'{scope}_identity']['centered_mse'] < 1e-4
        for alpha in SPEC['alpha']:
            evaluate(f'{scope}_sq_{alpha}', 8, 'static', alpha, roles)
    ort = np.load(ROUND / 'input80_rank.npz')['scores']
    checks = dict(ort_against_ref=compare(ort, reference), simulated_against_ort=compare(batch_scores['w8_static'], ort))
    print(checks)
    np.savez(ROOT / 'rank_scores.npz', **batch_scores)
    save(ROOT / 'pilot.json', dict(results=results, checks=checks, peak_error=peak_error, torch=torch.__version__,
         checkpoint=read(EDGE / 'd32_export.json')['sha256'], fixtures=read(FIXTURES / 'manifest.json'),
         reference=sha(ROUND / 'fp_rank.npz'), scores=sha(ROOT / 'rank_scores.npz')))


if __name__ == '__main__':
    main()
