set -eu
umask 077
runtime=../gpu_20261221/runtime/usr
output=$PWD
(cd ../fusion_20261223; ld -r -b binary fused.cubin -o "$output/prior.o")
ld -r -b binary norm.cubin -o norm.o
for part in prior.o norm.o; do
    objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents "$part"
done
g++ -std=c++17 -O3 -Wall -Wextra -Wno-deprecated-declarations -shared -fPIC \
    -isystem "$runtime/include/x86_64-linux-gnu" -isystem /usr/local/cuda/include \
    norm_plugin.cpp prior.o norm.o -Wl,-z,noexecstack -Wl,-z,defs -L"$runtime/lib/x86_64-linux-gnu" \
    -l:libnvinfer.so.10 -L/usr/local/cuda/lib64/stubs -lcuda -o libnorm.so
