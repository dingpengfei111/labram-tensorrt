import triton
import triton.language as tl
from fc1_kernel import encode, separate


@triton.jit
def tile_fc1(inputs, weights, deq, bias, post, outputs, origin, columns,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SINGLE: tl.constexpr,
             FUSED: tl.constexpr, UNROLL: tl.constexpr):
    rows = origin + tl.arange(0, BM)
    reads = tl.minimum(rows, 128) if SINGLE else rows
    depth = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for offset in tl.range(0, 768, BK, loop_unroll_factor=UNROLL):
        indices = offset + depth
        left = tl.load(inputs + reads[:, None] * 800 + indices[None, :])
        right = tl.load(weights + columns[None, :] * 800 + indices[:, None])
        acc = tl.dot(left, right, acc, out_dtype=tl.int32)
    tail = 768 + tl.arange(0, 32)
    left_end = tl.load(inputs + reads[:, None] * 800 + tail[None, :])
    right_end = tl.load(weights + columns[None, :] * 800 + tail[:, None])
    acc = tl.dot(left_end, right_end, acc, out_dtype=tl.int32)
    value = acc.to(tl.float32) * tl.load(deq + columns)[None, :] + tl.load(bias + columns)[None, :]
    if FUSED:
        result = encode(value, tl.load(post + columns)[None, :])
    else:
        result = value
    pointers = outputs + rows[:, None] * 3200 + columns[None, :]
    if SINGLE:
        tl.store(pointers, result, rows[:, None] == 128)
    else:
        tl.store(pointers, result)


@triton.jit
def specialized(inputs, weights, deq, bias, post, outputs, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr, FUSED: tl.constexpr, UNROLL: tl.constexpr, GROUPED: tl.constexpr):
    block = tl.program_id(0)
    if GROUPED:
        row = block % (128 // BM + 1)
        col = block // (128 // BM + 1)
    else:
        row = block // (3200 // BN)
        col = block % (3200 // BN)
    columns = col * BN + tl.arange(0, BN)
    if row == 128 // BM:
        tile_fc1(inputs, weights, deq, bias, post, outputs, 128, columns, 16, BN, BK, True, FUSED, UNROLL)
    else:
        tile_fc1(inputs, weights, deq, bias, post, outputs, row * BM, columns, BM, BN, BK, False, FUSED, UNROLL)


def run_tail(inputs, weight, deq, bias, post, outputs, workspace, config, fused):
    tile_rows, tile_cols, tile_depth, warps, stages, unroll, grouped = config
    grid = ((128 // tile_rows + 1) * (3200 // tile_cols),)
    compiled = specialized[grid](inputs, weight, deq, bias, post, outputs if fused else workspace,
                                 tile_rows, tile_cols, tile_depth, fused, unroll, grouped,
                                 num_warps=warps, num_stages=stages)
    if not fused:
        separate[(triton.cdiv(129 * 3200, 1024),)](workspace, post, outputs, 3200, 129 * 3200, 1024)
    return compiled
