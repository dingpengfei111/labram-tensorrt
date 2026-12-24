import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def encode(value, factor):
    gelu = (value * (1.0 + tl.erf(value * 0.7071067811865476))) * 0.5
    return tl.clamp(libdevice.rint(gelu * factor), -128.0, 127.0).to(tl.int8)


@triton.jit
def project(inputs, weights, deq, bias, post, outputs,
            ROWS: tl.constexpr, DEPTH: tl.constexpr, WIDTH: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, FUSED: tl.constexpr):
    tile = tl.program_id(0)
    rows = tile // (WIDTH // BN) * BM + tl.arange(0, BM)
    columns = tile % (WIDTH // BN) * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for offset in range(0, tl.cdiv(DEPTH, BK)):
        indices = offset * BK + depth
        left = tl.load(inputs + rows[:, None] * DEPTH + indices[None, :],
                       (rows[:, None] < ROWS) & (indices[None, :] < DEPTH), other=0)
        right = tl.load(weights + columns[None, :] * DEPTH + indices[:, None],
                        indices[:, None] < DEPTH, other=0)
        acc = tl.dot(left, right, acc, out_dtype=tl.int32)
    scale = tl.load(deq + columns)
    shift = tl.load(bias + columns)
    value = acc.to(tl.float32) * scale[None, :] + shift[None, :]
    if FUSED:
        result = encode(value, tl.load(post + columns)[None, :])
    else:
        result = value
    tl.store(outputs + rows[:, None] * WIDTH + columns[None, :], result, rows[:, None] < ROWS)


@triton.jit
def separate(values, post, outputs, WIDTH: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(values + positions, positions < TOTAL, other=0.0)
    factor = tl.load(post + positions % WIDTH)
    tl.store(outputs + positions, encode(value, factor), positions < TOTAL)


def run_fc1(inputs, weight, deq, bias, post, outputs, workspace, config, fused):
    rows, depth = inputs.shape
    width = weight.shape[0]
    tile_rows, tile_cols, tile_depth, warps, stages = config
    assert (rows, depth, width) == (129, 800, 3200) and width % tile_cols == 0
    grid = (triton.cdiv(rows, tile_rows) * (width // tile_cols),)
    compiled = project[grid](inputs, weight, deq, bias, post, outputs if fused else workspace,
                             rows, depth, width, tile_rows, tile_cols, tile_depth, fused,
                             num_warps=warps, num_stages=stages)
    if not fused:
        separate[(triton.cdiv(rows * width, 1024),)](workspace, post, outputs, width, rows * width, 1024)
    return compiled
