import fcntl
import os
import subprocess
import sys
import time

from base import HOME, LAB, OUT, save, sha

sys.path.insert(0, str(LAB / 'code'))
from common import COMPAT, snapshot


def idle(card):
    return ('A100' in card['name'] and card['used_mib'] <= 512 and not card['processes']
            and card['utilization'] <= 5)


def run(script, directory=OUT):
    for card in reversed(snapshot()):
        if not idle(card):
            continue
        uuid = card['uuid']
        with (HOME / 'ai_infra_projects' / f'{uuid}.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not idle(next(row for row in snapshot() if row['uuid'] == uuid)):
                continue
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=uuid, LD_LIBRARY_PATH=f"{COMPAT}:{env.get('LD_LIBRARY_PATH', '')}",
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', EXPERIMENT_GPU_LOCK_FD=str(lock.fileno()))
            save(directory / f'{script}_launch.json', dict(card=card, script=sha(directory / f'{script}.py'),
                 model=sha(OUT / 'model.py'), protocol=sha(directory / 'protocol.json')))
            worker = subprocess.Popen([sys.executable, '-B', '-u', f'{script}.py'], env=env, cwd=directory,
                                      pass_fds=(lock.fileno(),))
            deadline = time.monotonic() + 3600
            try:
                while worker.poll() is None:
                    current = next(row for row in snapshot() if row['uuid'] == uuid)
                    if any(proc['pid'] != worker.pid for proc in current['processes']):
                        raise RuntimeError('GPU no longer exclusive')
                    if time.monotonic() > deadline:
                        raise TimeoutError(script)
                    time.sleep(3)
                if worker.returncode:
                    raise RuntimeError(f'{script} failed: {worker.returncode}')
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    worker.wait()
            return
    raise RuntimeError('No free A100')


if __name__ == '__main__':
    run(sys.argv[1])
