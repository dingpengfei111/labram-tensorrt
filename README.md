# LaBraM D32 · CPU 动态量化与 TensorRT 算子融合

[English](README.en.md) · [CPU 实验](cpu/README.md) · [GPU 计时](labram_edge_20261220/project/repeat.csv) · [独立算子](benchmarks/fc1.py)

![CPU 动态 INT8 与 GPU 融合方案的独立时延对照](docs/performance.svg)

## 两条部署路径

```mermaid
flowchart TD
    FP[FP32 · D32 · 32 层] --> CPU[CPU · 128 个投影逐通道动态 INT8]
    CPU --> ORT[ONNX Runtime · 常驻 B1 会话]
    FP --> Static[GPU · 静态 INT8 · 407 核]
    Static --> Smooth[通道平滑 · 439 核]
    Smooth --> Plugin
    subgraph Plugin[每层一个 TensorRT 插件]
        Norm[核 1 · LayerNorm + 量化] --> Buffer[INT8 工作区]
        Buffer --> FC[核 2 · FC1 + GELU + 逆缩放 + 再量化]
    end
    Plugin --> Graph[C++ CUDA Graph · 整图 407 核]
    Graph --> Check[时延、引擎大小与 FP32 行为对照]
```

## CPU：单窗热推理

Xeon Gold 6330，8 个物理核，B1。对 128 个投影进行逐通道动态 INT8 量化后，ONNX 文件由 939.84 缩至 238.03 MiB。两轮 P50 的均值由 **133.64 降至 72.83 ms（−45.50%）**，两轮 INT8 P99 分别为 86.40 和 84.93 ms。见[量化代码、逐次耗时与自备模型回放](cpu/README.md)。

## GPU：平滑之后恢复融合

将约 246M 参数的四动作解码器压缩到单个 300 MiB 以内的 TensorRT 引擎，同时检查量化是否改变分类决定。固定 B1、129 个 token、隐藏维度 800，面向 A100（SM80）。

**结论：时延和体积达标，尚不能替换 FP32。** 对比同样进行了通道平滑的原生 TensorRT 引擎，单窗 P50 由 **2.859 降至 2.600 ms（−9.07%）**。若改用未平滑静态 INT8 作基线，P50 降幅为 5.65%，与 FP32 分歧的窗口从 324 减至 139（2.78% → 1.19%），仍高于预设的 11 窗上限。

## 为什么做两次融合

通道平滑减少了静态激活量化带来的分类分歧，但 GELU 后的独立缩放让 FC1 先写回浮点结果，32 个块各增加一次核执行。第一版用 Triton 合并 INT8 FC1、偏置、GELU、逆缩放与再量化，并为第 129 行做尾块特化。随后把 LayerNorm、仿射变换与量化合并到另一个核。最终每块使用一个 TensorRT 插件，内部按顺序执行两个核。

| 引擎 | MiB | 核/窗 | P50 ms | 最差轮 P99 ms | 分歧 / 11,641 | 动作 BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 静态 W8A8 | 240.15 | 407 | 2.755 | 4.903 | 324 | 66.245% |
| 通道平滑 | 240.35 | 439 | 2.859 | 2.896 | 151 | 66.317% |
| FC1 融合 | 250.81 | 439 | 2.701 | 2.737 | 164 | 66.321% |
| 再融合 LayerNorm 与量化 | 250.27 | 407 | 2.600 | 2.635 | 139 | 66.204% |

测试平台为 A100 PCIe 40 GB、TensorRT 10.13、TF32 关闭。每个引擎短测 4 × 240 次，合并计算 P50，取各轮 P99 最大值；长测另计 2,400 次。计时包含主机拷贝、H2D、CUDA Graph、D2H 和同步，不含采集、DSP、排队和初始化。13,440 次计时是重复回放，不是独立样本。引擎大小不等于运行时显存。

分歧以 ORT CPU FP32 B1 为参考。动作平衡准确率（BA）只统计 8,262 个动作窗。开发数据曾用于选择方案，不能替代独立测试；本次没有使用正式测试集。分歧减少不等于准确率提高。

## 本地复核

在仓库根目录执行，Python 3.11+，仅用标准库：

```bash
python3 check_results.py
python3 -m unittest -v test_results
```

[基础 CI 模板与启用步骤](ci/README.md) · 测试覆盖完整报告、分位数插值和无效耗时。

脚本从 [CPU 的 512 条耗时](cpu/timings.csv)和 [GPU 的 13,440 条耗时](labram_edge_20261220/project/repeat.csv)复算分位数与降幅，对照[GPU 汇总记录](labram_edge_20261220/project/summary.json)。`PASS` 只表示计时复核一致；`NO-GO` 表示记录中的分歧数超过替换门槛。分类质量、引擎大小和核数来自原实验汇总，不能从计时表独立验证。

## 独立 FC1 微基准

在单独的 Python 3.11 CUDA 环境中，无需信号、模型、TensorRT 或插件库：

```bash
python3 -m pip install -r benchmarks/requirements.txt
python3 benchmarks/fc1.py
```

固定 `[129,800] × [800,3200]`，用合成 INT8 数据验证拆分与融合结果一致，另对照浮点参考，包含第 129 行。A100 80 GB 单次自检的拆分 / 融合中位数为 18.43 / 15.36 μs，最大码值误差为 0。微基准不包含 LayerNorm、TensorRT 或整模执行，不能替代上面的 40 GB 整模对照。

## 源码导航

| 环节 | 入口 |
| --- | --- |
| 量化与消融 | [误差诊断](labram_edge_20261220/feasibility_20261223/diagnose.py) · [FC2 平滑对照](labram_edge_20261220/fc2_20261223/variants.py) |
| Triton | [FC1 尾块特化](labram_edge_20261220/fusion_20261223/tail_kernel.py) · [LayerNorm 量化](labram_edge_20261220/norm_20261223/norm_kernel.py) |
| TensorRT | [插件](labram_edge_20261220/norm_20261223/norm_plugin.cpp) · [ONNX 改图与构建](labram_edge_20261220/norm_20261223/build_norm.py) |
| CUDA Graph | [执行封装](labram_edge_20261220/gpu_20261221/lane.hpp) · [四引擎轮换回放](labram_edge_20261220/fc2_20261223/repeat.cpp) |
| 验收 | [冻结协议](labram_edge_20261220/project/protocol.json) · [原始验收逻辑](labram_edge_20261220/project/verify.py) |

保留原工作区的相对目录。完整构建和回放脚本 `labram_edge_20261220/project/reproduce.sh` 依赖授权工作区、Python 3.11、CUDA 12.8、TensorRT、Triton、PyTorch、ONNX Runtime 及历史产物。仓库不分发原始信号、逐窗预测、模型权重、引擎、编译产物或设备跟踪文件。仅克隆仓库即可复核计时，不能直接重建模型或重跑分类评估。

协议中的采集日期以 `fit01`–`fit08`、`rank01`–`rank02`、`dev01` 代替。涉及日期匹配或历史文件摘要校验时，应使用授权工作区的原始协议，不要用本仓库的脱敏版本覆盖原文件。
