import argparse
import json
from pathlib import Path
import time
from functools import lru_cache

import numpy as np
import onnxruntime as ort


@lru_cache(maxsize=1)
def coefficients():
    from scipy import signal
    return signal.butter(4, [0.04, 0.99], btype='bandpass')


def preprocess(raw):
    from scipy import signal
    if raw.shape != (128, 600) or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError('Expected finite float32 [128,600] at 600 Hz, A-001..A-128')
    return signal.filtfilt(*coefficients(), signal.resample(raw, 200, axis=-1), axis=-1).astype(np.float32)


def decide(logits, threshold=None):
    if logits.shape != (4,) or not np.isfinite(logits).all():
        raise ValueError('Expected four finite scores')
    if threshold is not None and (not np.isfinite(threshold) or threshold < 0):
        raise ValueError('Invalid margin threshold')
    ordered = np.sort(logits)
    margin = float(ordered[-1] - ordered[-2])
    accepted = threshold is None or margin > threshold
    return dict(action_id=int(logits.argmax()) if accepted else None, margin=margin, abstain=not accepted)


class Decoder:
    def __init__(self, model, threads=4, profile=None, spin=True, prepack=True):
        if threads < 1:
            raise ValueError('threads must be positive')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', str(int(spin)))
        if Path(model).suffix == '.ort':
            options.add_session_config_entry('session.use_memory_mapped_ort_model', '1')
            options.add_session_config_entry('session.use_ort_model_bytes_for_initializers', '1')
        if not prepack:
            options.add_session_config_entry('session.disable_prepacking', '1')
        if profile:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile)
        self.session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
        if self.session.get_inputs()[0].shape != [1, 128, 200] or self.session.get_outputs()[0].shape != [1, 4]:
            raise ValueError('Wrong model contract')

    def __call__(self, window):
        if window.shape != (128, 200) or window.dtype != np.float32 or not np.isfinite(window).all():
            raise ValueError('Expected finite float32 [128,200], A-001..A-128, before graph scaling')
        logits = self.session.run(['logits'], {'window': np.ascontiguousarray(window[None])})[0][0]
        if not np.isfinite(logits).all():
            raise FloatingPointError('Non-finite logits')
        return logits


def summary(milliseconds):
    return dict(zip(('p50', 'p95', 'p99', 'max'), np.percentile(milliseconds, [50, 95, 99, 100]).tolist()),
                mean=float(np.mean(milliseconds)), over_100=int(np.sum(np.array(milliseconds) > 100)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('--input', type=Path, help='One float32 .npy, [128,200] or [128,600] with --raw')
    parser.add_argument('--raw', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--no-spin', action='store_true')
    parser.add_argument('--no-prepack', action='store_true')
    parser.add_argument('--threshold', type=float, help='Abstain if top-two logit gap is at or below this value')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('repeat must be positive')
    start = time.perf_counter()
    decoder = Decoder(args.model, args.threads, spin=not args.no_spin, prepack=not args.no_prepack)
    load_ms = (time.perf_counter() - start) * 1000
    window = (np.load(args.input, allow_pickle=False) if args.input else
              np.random.default_rng(42).standard_normal((128, 600 if args.raw else 200), dtype=np.float32))
    for _ in range(5):
        decoder(preprocess(window) if args.raw else window)
    times = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        logits = decoder(preprocess(window) if args.raw else window)
        decision = decide(logits, args.threshold)
        times.append((time.perf_counter() - start) * 1000)
    print(json.dumps(dict(synthetic=args.input is None, load_ms=load_ms, ms=summary(times),
                          logits=logits.tolist(), runtime=ort.__version__, **decision)))


if __name__ == '__main__':
    main()
