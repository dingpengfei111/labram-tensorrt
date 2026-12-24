import os

import numpy as np

from paths import GPU, OLD, ROOT, folder, launch, locked, read, save, sha


def main():
    locked()
    selected = read(ROOT / 'freeze.json')
    assert selected['ranking'] == sha(ROOT / 'ranking.json')
    frames = np.load(GPU / 'screen.npy', mmap_mode='r')
    assert sha(frames.filename) == read(GPU / 'models.json')['screen']
    args = [str(ROOT / 'repeat'), str(frames.filename), str(frames.offset)]
    engines = {}
    for name in ['fp32', 'input80', 'smooth', selected['name']]:
        plan = folder(name) / f'{name}.plan'
        base = OLD if name == 'fp32' else ROOT
        gold = base / f'{name}_bench.bin'
        receipt = read(base / f'{name}_bench.json')
        assert sha(plan) == receipt['plan'] == read(folder(name) / f'{name}_build.json')['plan']
        assert sha(gold) == receipt['files'][gold.name]
        engines[name] = receipt['plan']
        args.extend([str(plan), str(gold)])
    save(ROOT / 'repeat_config.json', dict(engines=engines, executable=sha(args[0]), source=sha(ROOT / 'repeat.cpp'),
         lane=sha(GPU / 'lane.hpp'), screen=sha(frames.filename), freeze=sha(ROOT / 'freeze.json')))
    os.execv(args[0], args)


if __name__ == '__main__':
    if 'EXPERIMENT_GPU_LOCK_FD' in os.environ:
        main()
    else:
        launch('paired')
        save(ROOT / 'repeat_receipt.json', dict(config=sha(ROOT / 'repeat_config.json'), launch=read(ROOT / 'paired_launch.json'),
             csv=sha(ROOT / 'repeat.csv')))
