import argparse
import json
import time
from pathlib import Path

import numpy as np

from edge import Decoder, summary


def main():
    parser = argparse.ArgumentParser(description='B1 model-only hot latency; no signal or predictions saved')
    parser.add_argument('model', type=Path)
    parser.add_argument('--windows', type=Path, help='Preprocessed float32 .npy [N,128,200], first 10 for warmup')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--count', type=int, default=128)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    size = args.count + 10
    if args.windows:
        windows = np.load(args.windows, allow_pickle=False, mmap_mode='r')[:size].copy()
    else:
        windows = np.random.default_rng(42).standard_normal((size, 128, 200), dtype=np.float32)
    if windows.shape != (size, 128, 200) or windows.dtype != np.float32:
        parser.error(f'Expected at least {size} float32 windows of shape [128, 200]')
    decoder = Decoder(args.model, args.threads)
    for window in windows[:10]:
        decoder(window)
    elapsed = []
    for window in windows[10:]:
        start = time.perf_counter_ns()
        output = decoder(window)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    print(json.dumps(dict(synthetic=args.windows is None, threads=args.threads, count=args.count,
                          ms=summary(elapsed)), indent=2))


if __name__ == '__main__':
    main()
