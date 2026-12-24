# LaBraM D32: CPU quantization and GPU kernel fusion

[中文与架构图](README.md) · [CPU timings](cpu/timings.csv) · [GPU timings](labram_edge_20261220/project/repeat.csv)

![Separate CPU and GPU latency comparisons](docs/performance.svg)

This study targets a fixed batch-one, 32-layer decoder with 129 tokens and hidden size 800. The CPU and GPU paths are independent.

* **CPU:** [Per-channel dynamic INT8](cpu/quantize.py) targets 128 projections and reduces ONNX size from 939.84 to 238.03 MiB. On eight Xeon Gold 6330 cores, the mean of two run medians fell from 133.64 to 72.83 ms (−45.50%). INT8 P99 was 86.40 and 84.93 ms. Each process warmed up on ten windows and timed 128. This does not establish a real-time guarantee.
* **GPU:** Channel smoothing reduced prediction disagreement but introduced extra kernels. A [TensorRT plugin](labram_edge_20261220/norm_20261223/norm_plugin.cpp) launches fused LayerNorm/quantization and [INT8 FC1 with fused postprocessing](labram_edge_20261220/fusion_20261223/tail_kernel.py). On an A100 40 GB with CUDA Graph replay, median latency fell from 2.859 to 2.600 ms (−9.07% vs smoothed TensorRT, −5.65% vs unsmoothed INT8). The final plan is 250.27 MiB.

**Not a drop-in FP32 replacement.** Disagreements with FP32 fell from 324 to 139 out of 11,641 development windows, still above the limit of 11. The development split informed model selection. No independent test result is claimed.

## Run locally

* `python3 check_results.py` uses Python 3.11+ and the standard library. It checks 512 CPU and 13,440 GPU timings. `PASS` refers to timing arithmetic, while `NO-GO` refers to the reported disagreement gate. Scores and kernel counts cannot be reconstructed from timings.
* Install `python3 -m pip install -r benchmarks/requirements.txt` separately and run `python3 benchmarks/fc1.py` on an SM80 GPU for a synthetic split-vs-fused correctness and timing check. This is not a full-engine benchmark.
* For a compatible, authorized `d32_fp.onnx`, install `cpu/requirements.txt` and run `cpu/quantize.py 32 pc` from a private directory containing the model. See [commands and input contract](cpu/README.md). The [CPU benchmark](cpu/benchmark.py) uses synthetic inputs by default.

Signals, per-window predictions, weights, compiled engines and device traces are excluded. Historical GPU scripts depend on the original authorized workspace; acquisition dates in protocols are pseudonyms.
