import os
import numpy as np
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from norm_env import ROOT, FC1, read, save, sha
from norm_kernel import norm_quant


def compile_all():
    directory = ROOT / 'offline'
    directory.mkdir(exist_ok=True)
    src = ASTSource(norm_quant, signature={'source': '*fp32', 'affine': '*fp32', 'target': '*i8', 'FUSED': 'constexpr'},
                    constexprs={'FUSED': True}, attrs={(index,): [['tt.divisibility', 16]] for index in range(3)})
    outputs = {}
    for count in [1, 2, 4, 8]:
        result = triton.compile(src, target=GPUTarget('cuda', 80, 32), options={'num_warps': count})
        path = directory / f'norm_{count}.cubin'
        path.write_bytes(result.asm['cubin'])
        assert result.asm['ptx'].count('.param .u64') == 5 and result.metadata.name == 'norm_quant'
        outputs[count] = dict(shared=result.metadata.shared, threads=count * 32, sha=sha(path))
    save(directory / 'compile.json', outputs)


def interpret():
    params = np.load(ROOT / 'norm_params.npy')
    source = np.load(ROOT / 'rank.npy', mmap_mode='c')
    reference = np.load(FC1 / 'rank.npz')['inputs']
    assert sha(FC1 / 'rank.npz') == read(FC1 / 'extract.json')['files']['rank.npz']
    work = torch.empty((129, 800), dtype=torch.float32)
    errors = []
    for index, row in enumerate(source):
        parts = []
        for layer, values in enumerate(row):
            norm_quant[(129,)](torch.from_numpy(values), torch.from_numpy(params[layer]), work, False, num_warps=4)
            assert torch.isfinite(work).all()
            actual = np.clip(np.rint(work.numpy() / params[layer, 2]), -128, 127).astype(np.int16)
            delta = abs(actual - reference[index, layer])
            assert delta.max() <= 1
            parts.append(int(np.count_nonzero(delta)))
        errors.append(parts)
        print(index, sum(parts))
    assert np.sum(errors) <= reference.size * 1e-4
    save(ROOT / 'interpreter.json', dict(method='Triton interpreter FP32 LayerNorm plus NumPy rint and clamp; not GPU',
         elements=reference.size, mismatch=int(np.sum(errors)), counts=errors, kernel=sha(ROOT / 'norm_kernel.py')))


if __name__ == '__main__':
    if os.getenv('TRITON_INTERPRET') == '1':
        interpret()
    else:
        compile_all()
