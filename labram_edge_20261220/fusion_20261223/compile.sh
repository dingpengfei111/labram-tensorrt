set -eu
umask 077
runtime=../gpu_20261221/runtime/usr
ld -r -b binary fused.cubin -o fused.o
objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents fused.o
g++ -std=c++17 -O3 -Wall -Wextra -Wno-deprecated-declarations -shared -fPIC \
    -isystem "$runtime/include/x86_64-linux-gnu" -isystem /usr/local/cuda/include \
    plugin.cpp fused.o -Wl,-z,noexecstack -Wl,-z,defs -L"$runtime/lib/x86_64-linux-gnu" \
    -l:libnvinfer.so.10 -L/usr/local/cuda/lib64/stubs -lcuda -o libfc1.so
