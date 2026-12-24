import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import logging

import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path.cwd()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def quantize(depth, mode):
    original = ROOT / f'd{depth}_fp.onnx'
    target = ROOT / f'd{depth}_{mode}.onnx'
    if target.exists() or target.with_suffix('.json').exists():
        raise FileExistsError(f'Use a fresh output directory for {target.name}')
    names = [f'/blocks.{layer}/{suffix}/MatMul' for layer in range(depth)
             for suffix in ('attn', 'attn/proj', 'mlp/fc1', 'mlp/fc2')]
    if mode == 'w4':
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        quantizer = MatMulNBitsQuantizer(str(original), block_size=32, is_symmetric=True,
            op_types_to_quantize=('MatMul',), nodes_to_exclude=['/readout/head/proj/MatMul'])
        quantizer.process()
        quantizer.model.save_model_to_file(str(target), False)
    else:
        quantize_dynamic(original, target, op_types_to_quantize=['MatMul'],
                         weight_type=QuantType.QInt8, per_channel=mode == 'pc',
                         nodes_to_quantize=names, extra_options={'MatMulConstBOnly': True})
    audit(depth, mode)


def audit(depth, mode):
    original = ROOT / f'd{depth}_fp.onnx'
    target = ROOT / f'd{depth}_{mode}.onnx'
    graph = onnx.load(target).graph
    counts = Counter(node.op_type for node in graph.node)
    op = 'MatMulNBits' if mode == 'w4' else 'MatMulInteger'
    if counts[op] != 4 * depth or counts['MatMul'] + counts['Gemm'] != 2 * depth + 2:
        raise ValueError(counts)
    onnx.checker.check_model(str(target))
    report = dict(operators=counts, onnx=onnx.__version__, runtime=ort.__version__,
                  source=sha(original), sha256=sha(target), bytes=target.stat().st_size)
    target.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'{target.name}: {counts[op]} {op} nodes, {report["bytes"] / 2**20:.2f} MiB')


if __name__ == '__main__':
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('depth', type=int)
    parser.add_argument('mode', choices=['pc', 'pt', 'w4'])
    args = parser.parse_args()
    quantize(args.depth, args.mode)
