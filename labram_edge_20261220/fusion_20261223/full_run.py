import os
import sys
import numpy as np

from setup_fusion import ROOT, OLD, EDGE, GPU, ROUND, launch, locked, read, save, sha

PREVIOUS = EDGE / 'fc2_20261223'


def execute(mode):
    locked()
    frames = np.load(GPU / 'screen.npy', mmap_mode='r')
    assert sha(frames.filename) == read(GPU / 'models.json')['screen'] == read(ROUND / 'fp_rank/config.json')['signal']
    library = ROOT / 'libfc1.so'
    assert sha(library) == read(ROOT / 'plugin_export.json')['library']
    env = dict(os.environ, LD_PRELOAD=str(library))
    plan = ROOT / 'plugin.plan'
    assert sha(plan) == read(ROOT / 'plugin_build.json')['plan']
    if mode in ['bench', 'profile']:
        assert sha(GPU / 'decoder') == read(OLD / 'smooth_bench.json')['decoder']
        args = [str(GPU / 'decoder'), str(plan), mode, '1', str(frames.filename), str(frames.offset),
                str(len(frames)), str(ROOT / f'plugin_{mode}')]
    else:
        assert mode == 'repeat'
        command = PREVIOUS / 'repeat'
        assert sha(command) == read(PREVIOUS / 'repeat_config.json')['executable']
        args = [str(command), str(frames.filename), str(frames.offset)]
        builds = {}
        for name, directory in [('fp32', GPU), ('input80', GPU), ('smooth', OLD), ('plugin', ROOT)]:
            engine = directory / f'{name}.plan'
            base = ROOT if name == 'plugin' else OLD
            gold = base / f'{name}_bench.bin'
            receipt = read(base / f'{name}_bench.json')
            assert sha(gold) == receipt['files'][gold.name]
            assert sha(engine) == receipt['plan'] == read(directory / f'{name}_build.json')['plan']
            builds[name] = receipt['plan']
            args.extend([str(engine), str(gold)])
        save(ROOT / 'paired_config.json', dict(engines=builds, executable=sha(command), library=sha(library)))
    os.execve(args[0], args, env)


def main(mode):
    assert mode in ['bench', 'profile', 'repeat']
    tag = 'repeat' if mode == 'repeat' else 'plugin_' + mode
    if (ROOT / f'{tag}.json').exists():
        raise FileExistsError(tag)
    os.environ['FULL_FC1_MODE'] = mode
    launch('full_run')
    if mode != 'repeat':
        scores = np.fromfile(ROOT / f'{tag}.bin', np.float32).reshape(-1, 4)
        assert np.isfinite(scores).all() and len(scores) == (240 if mode == 'bench' else 12)
        if mode == 'profile':
            np.testing.assert_array_equal(scores, np.fromfile(ROOT / 'plugin_bench.bin', np.float32).reshape(-1, 4)[:12])
        else:
            target = np.load(ROUND / 'fp_rank.npz')['scores']
            print('centered MSE', np.var(scores.astype(np.float64) - target, axis=1).mean(),
                  'changes', (scores.argmax(1) != target.argmax(1)).sum())
    files = {path.name: sha(path) for path in ROOT.glob(tag + '.*') if path.suffix in ['.bin', '.csv']}
    save(ROOT / f'{tag}.json', dict(plan=sha(ROOT / 'plugin.plan'), files=files, launch=read(ROOT / 'full_run_launch.json')))


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        execute(os.environ['FULL_FC1_MODE'])
    else:
        main(sys.argv[1])
