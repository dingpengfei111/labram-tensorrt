set -eu
source env.sh
for target in decoder cascade; do
  g++ -std=c++17 -O3 -Wall -Wextra -isystem runtime/usr/include/x86_64-linux-gnu \
    -isystem runtime/usr/local/cuda-12.8/targets/x86_64-linux/include \
    "$target.cpp" -Lruntime/usr/lib/x86_64-linux-gnu -l:libnvinfer.so.10 \
    "$NV_SITE/cuda_runtime/lib/libcudart.so.12" -o "$target.new"
  if ! cmp -s "$target.new" "$target"; then mv "$target.new" "$target"; else rm "$target.new"; fi
done
