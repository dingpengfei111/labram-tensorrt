from functools import partial
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as functional

from base import EDGE, LAB, OUT, read, save, sha

PROTOCOL = read(OUT / 'protocol.json')
SUFFIXES = ('attn', 'attn/proj', 'mlp/fc1', 'mlp/fc2')
ALL = set(range(128))


def start():
    os.fstat(int(os.environ['EXPERIMENT_GPU_LOCK_FD']))
    torch.manual_seed(PROTOCOL['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)


def load():
    sys.path.insert(0, str(LAB / 'vendor/depth'))
    import depth_models
    from strategy_models import StrategyModel
    depth_models.VENDOR_SOURCE = LAB / 'vendor/labram_vendor.py'
    details = read(EDGE / 'd32_export.json')
    if sha(details['checkpoint']) != details['sha256']:
        raise ValueError('Checkpoint mismatch')
    state = torch.load(details['checkpoint'], mmap=True, map_location='cpu', weights_only=False)
    if state['protocol']['train_dates'] != PROTOCOL['fit_dates'] + PROTOCOL['rank_dates']:
        raise ValueError('Train dates mismatch')
    source = depth_models._vendor_module()
    normalizer = partial(nn.LayerNorm, eps=1e-6)
    encoder = source.NeuralTransformer(patch_size=200, embed_dim=800, depth=32, num_heads=16,
        mlp_ratio=4, out_chans=32, qk_norm=normalizer, norm_layer=normalizer, num_classes=0,
        use_abs_pos_emb=True, use_mean_pooling=False, drop_path_rate=0., use_grad_checkpoint=False,
        init_values=.1)
    model = StrategyModel(encoder, 'rank16')
    model.load_state_dict(state['model'], strict=True, assign=True)
    return model.eval().requires_grad_(False)


def dataset(group):
    config = read(LAB / 'vendor/depth/base/config.json')
    dates = PROTOCOL[f'{group}_dates']
    if not set(dates) <= set(config['train_dates']) or set(dates) & set(config['test_dates']):
        raise ValueError('Only training days permitted')
    generator = np.random.default_rng(PROTOCOL['seed'])
    count = PROTOCOL[f'{group}_per_class_date']
    examples, targets, receipt = [], [], {}
    for date in dates:
        folder = Path(config['cache_root']) / date
        labels = np.load(folder / 'y.npy')
        signal = np.load(folder / 'signal.npy', mmap_mode='r')
        indices = np.concatenate([generator.choice(np.flatnonzero(labels == label), count, replace=False)
                                  for label in range(5)])
        examples.append(signal[indices])
        targets.append(labels[indices])
        receipt[date] = indices.tolist()
    save(OUT / f'{group}_indices.json', receipt)
    data = np.concatenate(examples)
    if not np.isfinite(data).all() or data.dtype != np.float32:
        raise ValueError('Unexpected training signal')
    return torch.from_numpy(data).cuda(), torch.from_numpy(np.concatenate(targets)).long().cuda()


def projections(block):
    return block.attn.qkv, block.attn.proj, block.mlp.fc1, block.mlp.fc2


def weight_qdq(weight):
    raw = weight.detach()
    step = raw.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    restored = (raw / step).round().clamp(-127, 127) * step
    return restored + (weight - raw) if weight.requires_grad else restored


def activation_qdq(value):
    raw = value.detach()
    lower = raw.amin((1, 2), keepdim=True).clamp_max(0)
    upper = raw.amax((1, 2), keepdim=True).clamp_min(0)
    step = (upper - lower).clamp_min(1e-12) / 255
    zero = (-lower / step).round().clamp(0, 255)
    restored = (((raw / step).round() + zero).clamp(0, 255) - zero) * step
    return restored + (value - raw) if value.requires_grad else restored


def tokens(model, signals):
    encoder = model.encoder
    blocks, norm = encoder.blocks, encoder.norm
    encoder.blocks, encoder.norm = nn.ModuleList(), nn.Identity()
    try:
        return encoder.forward_features(signals.unsqueeze(2) * 0.01, return_all_tokens=True)
    finally:
        encoder.blocks, encoder.norm = blocks, norm


def cache_weights(model):
    return {4 * index + offset: weight_qdq(layer.weight) for index, block in enumerate(model.encoder.blocks)
            for offset, layer in enumerate(projections(block)) if not layer.weight.requires_grad}


def step(block, value, index, low, cache, collect=None):
    def linear(offset, inputs):
        number = index * 4 + offset
        layer = projections(block)[offset]
        if number not in low:
            return layer(inputs)
        weight = cache[number] if number in cache else weight_qdq(layer.weight)
        return functional.linear(activation_qdq(inputs), weight, layer.bias)

    batch, length, width = value.shape
    fused = linear(0, block.norm1(value)).reshape(batch, length, 3, 16, 50)
    query, key, values = fused.permute(2, 0, 3, 1, 4).unbind(0)
    attention = block.attn
    attended = functional.scaled_dot_product_attention(attention.q_norm(query), attention.k_norm(key),
                                                        values, scale=attention.scale)
    residual = value + block.gamma_1 * linear(1, attended.transpose(1, 2).reshape(batch, length, width))
    hidden = block.mlp.act(linear(2, block.norm2(residual)))
    if collect is not None:
        collect[index] += hidden.detach().square().sum((0, 1))
    return residual + block.gamma_2 * linear(3, hidden)


def forward(model, state, low, cache, begin=0, end=32, collect=None):
    for index in range(begin, end):
        state = step(model.encoder.blocks[index], state, index, low, cache, collect)
    if end < 32:
        return state
    return model.readout(model.encoder.norm(state)[:, 1:])
