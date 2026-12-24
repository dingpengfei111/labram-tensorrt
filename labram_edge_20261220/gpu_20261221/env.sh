umask 077
export PATH="$HOME/.conda/envs/torchcu128/bin:$PATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export NV_SITE="$HOME/.conda/envs/torchcu128/lib/python3.11/site-packages/nvidia"
export PYTHONPATH="$PWD/bindings:$PWD/ort_cuda"
export LD_LIBRARY_PATH="$HOME/inference_next_20261204/runtime/extracted/usr/lib/x86_64-linux-gnu:$PWD/runtime/usr/lib/x86_64-linux-gnu:$(printf '%s:' "$NV_SITE"/*/lib)/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
