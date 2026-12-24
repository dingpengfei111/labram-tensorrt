# D32 · ONNX Runtime 动态 INT8

固定 32 层，对每层 QKV、输出投影、FC1、FC2 的常量权重 MatMul 使用逐通道有符号 INT8。激活运行时动态量化；注意力内部两次矩阵乘及读出不在白名单。原图转换后包含 128 个 `DynamicQuantizeLinear`、128 个 `MatMulInteger`，保留 66 个浮点 MatMul。与 GPU 的静态 QDQ 路线不同。

| Xeon Gold 6330，8 物理核，B1 | ONNX MiB | 正序 P50 / P99 ms | 逆序 P50 / P99 ms | 两轮 P50 均值 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 939.84 | 145.28 / 164.07 | 122.00 / 133.68 | 133.64 ms |
| 动态 INT8 | 238.03 | 71.86 / 86.40 | 73.80 / 84.93 | 72.83 ms |

每个模型单独进程，常驻会话，预热 10 个窗后测 128 个已预处理的内存窗。正序与逆序指切换配置的顺序，不是将输入反向播放。包含输入及输出检查，不含提交前的采集、DSP、初始化或排队。`1 − (71.86218 + 73.79592) / (145.28489 + 121.99959) = 45.50%`。两轮分别计算分位数，不能拼成 256 窗取中位数。两轮 P99 均低于 87 ms，不代表所有请求均满足 100 ms 或临床部署要求。

从仓库根目录运行 `python3 check_results.py`，仅用标准库复算 [512 条耗时](timings.csv)，对照[历史汇总](summary.csv)。计时表不含信号、标签、样本标识或模型输出。

## 使用自己的授权模型

Python 3.11，安装 `python3 -m pip install -r cpu/requirements.txt`。在独立的私有工作目录中准备 `d32_fp.onnx`；模型需与[节点名约定](quantize.py)一致，输入 `window` 为 `[1,128,200]`，输出 `logits` 为 `[1,4]`。命令从仓库根目录启动：

```bash
code="$PWD/cpu"
cd /private/d32 || exit 1
python3 "$code/quantize.py" 32 pc
for model in fp pc pc fp; do
  python3 "$code/benchmark.py" "d32_${model}.onnx" --threads 8 --count 128 || break
done
```

默认输入是合成噪声，仅用于验证接口。传入 `--windows /private/windows.npy` 可用自备、预处理好的 float32 数组，前 10 窗预热，后续依序计时。复测时为四个进程指定相同的物理核。`benchmark.py` 不写出预测结果。仅凭本仓库不能重建个体模型或复算分类准确率。
