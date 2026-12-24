import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description='Synthetic 129 x 800 x 3200 INT8 FC1 with GELU and requantization')
    parser.parse_args()
    import torch
    import triton

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error('A CUDA GPU with compute capability >= 8.0 is required')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'labram_edge_20261220/fusion_20261223'))
    from tail_kernel import run_tail

    torch.manual_seed(42)
    inputs = torch.randint(-32, 32, (129, 800), dtype=torch.int8, device='cuda')
    weights = torch.randint(-32, 32, (3200, 800), dtype=torch.int8, device='cuda')
    scale = torch.full((3200,), 0.0001, device='cuda')
    bias = torch.randn(3200, device='cuda')
    post = torch.rand(3200, device='cuda') * 12 + 16
    workspace = torch.empty((129, 3200), device='cuda')
    output = torch.empty_like(workspace, dtype=torch.int8)
    config = (64, 64, 64, 4, 4, 1, False)

    def launch(fused):
        run_tail(inputs, weights, scale, bias, post, output, workspace, config, fused)

    launch(False)
    separate = output.clone()
    launch(True)
    torch.testing.assert_close(output, separate, rtol=0, atol=0)
    values = (inputs.float() @ weights.float().T) * scale + bias
    reference = (torch.nn.functional.gelu(values) * post).round().clamp(-128, 127)
    error = (output.float() - reference).abs()
    if not (error.max().item() <= 1 and (error > 0).float().mean().item() <= 1e-4):
        raise ValueError('Reference mismatch, including tail row')
    print(f'{torch.cuda.get_device_name()} | split == fused | max code error: {error.max().item():.0f}')
    for label, flag in [('split', False), ('fused', True)]:
        elapsed = triton.testing.do_bench(lambda: launch(flag), warmup=25, rep=100, return_mode='median')
        print(f'{label}: {elapsed * 1000:.2f} us (median)')


if __name__ == '__main__':
    main()
