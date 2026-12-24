set -eo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$project/../gpu_20261221"
source env.sh
set -u
unset PYTHONOPTIMIZE
cd "$project"
case "${1:-check}" in
    check) exec python -Bu verify.py ;;
    strict) exec python -Bu verify.py --strict ;;
    build|replay) ;;
    *) echo 'Usage: bash project/reproduce.sh [check|strict|build|replay]' >&2; exit 64 ;;
esac

if [[ -v EXPERIMENT_GPU_LOCK_FD ]]; then
    echo 'Run outside an existing GPU worker.' >&2
    exit 1
fi
work=$(mktemp -d "$project/../.labram-$1.XXXXXXXX")
cd "$work"
echo "Private output: $PWD"
if [[ $1 == replay ]]; then
    cp "$project"/{bench.py,verify.py,protocol.json} .
    python -Bu bench.py
    exec python -Bu verify.py
fi

cp ../norm_20261223/{norm_env.py,build_norm.py,measure_norm.py,protocol.json,compile_norm.sh,norm_plugin.cpp,launch_config.hpp,norm.cubin,chosen.json,norm_check.json,norm_params.npy,collected.json} .
bash compile_norm.sh
runtime=../gpu_20261221/runtime/usr
g++ -std=c++17 -O3 -Wall -Wextra -I../gpu_20261221 \
    -isystem "$runtime/include/x86_64-linux-gnu" \
    -isystem "$runtime/local/cuda-12.8/targets/x86_64-linux/include" \
    ../fc2_20261223/repeat.cpp -L"$runtime/lib/x86_64-linux-gnu" -l:libnvinfer.so.10 \
    "$NV_SITE/cuda_runtime/lib/libcudart.so.12" -o repeat
sha256sum --check <(sha256sum ../norm_20261223/libnorm.so ../fc2_20261223/repeat | sed 's|  .*/|  |')
BUILD_ARMS=norm python -Bu build_norm.py
python -Bu measure_norm.py bench norm
python -Bu - <<'PY'
import numpy as np
from norm_env import EDGE, ROOT, read, sha, save

original = EDGE / 'norm_20261223'
build = read(ROOT / 'norm_build.json')
frozen = read(original / 'norm_build.json')
assert build['source'] == frozen['source'] and build['kinds']['PluginV2'] == 32
assert build['plan'] == sha(ROOT / 'norm.plan') and build['mib'] <= 300

def scores(directory):
    path = directory / 'norm_bench.bin'
    receipt = read(directory / 'norm_bench.json')
    assert receipt['files'][path.name] == sha(path) and receipt['plan'] == read(directory / 'norm_build.json')['plan']
    values = np.fromfile(path, np.float32).reshape(240, 4)
    assert np.isfinite(values).all()
    return values

before, after = scores(original), scores(ROOT)
changes = int(np.count_nonzero(before.argmax(1) != after.argmax(1)))
summary = dict(training_windows=len(after), top1_changes=changes, max_abs_delta=float(np.abs(before-after).max()),
               plan_identical=build['plan'] == frozen['plan'], plugins=build['kinds']['PluginV2'], mib=build['mib'])
save(ROOT / 'smoke.json', summary)
print(summary)
if changes:
    raise SystemExit('Rebuilt engine changed training-side decisions. Review smoke.json; frozen results are unchanged.')
PY
