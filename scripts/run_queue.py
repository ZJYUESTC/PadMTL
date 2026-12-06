#!/usr/bin/env python3
"""Bounded parallel queue: one active run per listed GPU, append-only logs.

Named run_queue.py to avoid shadowing Python's stdlib queue (used by torch).
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path
from common import require_mnt, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/suite.json'))
    p.add_argument('--gpus', default='0', help='Physical GPU IDs, e.g. 0,1; no repeated IDs')
    p.add_argument('--include-optional', action='store_true')
    p.add_argument('--runs', help='Comma-separated explicit run IDs, overrides core filter')
    p.add_argument('--execute', action='store_true', help='Without this flag only print the queue')
    p.add_argument('--reuse-audit', action='store_true', help='Reuse the audit from this session if manifest hashes still match')
    p.add_argument('--allow-existing-pids', default='', help='Explicit known idle host GPU PIDs to coexist with; never stops them')
    a = p.parse_args()
    config_path = Path(a.config).resolve()
    cfg = json.loads(config_path.read_text())
    gpus = a.gpus.split(',')
    if len(set(gpus)) != len(gpus) or not all(g.isdigit() for g in gpus): raise ValueError('Unique numeric GPU IDs required')
    ids = a.runs.split(',') if a.runs else None
    if ids and set(ids) - {r['id'] for r in cfg['runs']}: raise ValueError('Unknown run ID')
    runs = [r for r in cfg['runs'] if (r['id'] in ids if ids else (r['core'] or a.include_optional))]
    print(json.dumps(dict(gpus=gpus, runs=[r['id'] for r in runs], execute=a.execute), indent=2), flush=True)
    if not a.execute: return
    import fcntl
    root = require_mnt(cfg['root'])
    logs = root / 'logs/padmtl'; logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'queue.lock').open('a') as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Refuse to compete with unrelated existing GPU processes.
        for gpu in gpus:
            pids = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            allowed = set(a.allow_existing_pids.split(',')) - {''}
            existing = set(pids.splitlines()) if pids else set()
            if existing - allowed: raise RuntimeError(f'GPU {gpu} already has unaccounted compute processes: {pids}')
            if existing:
                state = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=utilization.gpu,memory.free', '--format=csv,noheader,nounits'], text=True)
                util, free = (float(v.strip()) for v in state.strip().split(','))
                if util > 5 or free < 16000: raise RuntimeError('Existing GPU activity or insufficient free memory')
                print('COEXIST_IDLE_HOST_PIDS', sorted(existing), 'free_MiB', free, flush=True)
        if a.reuse_audit:
            report = json.loads((root / 'reports/padmtl/data_audit.json').read_text())
            for split in ('train', 'val', 'test'):
                if report[split]['manifest_sha256'] != digest(root / cfg['dataset'] / (split + '.json')):
                    raise RuntimeError('Audit manifest changed; omit --reuse-audit to perform a full audit')
        else:
            subprocess.run([sys.executable, str(Path(__file__).with_name('audit_data.py')), '--config', str(config_path)], check=True)
        assignments = [runs[i::len(gpus)] for i in range(len(gpus))]
        def worker(gpu, jobs):
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED='1',
                       OMP_NUM_THREADS=str(cfg['threads']), MKL_NUM_THREADS=str(cfg['threads']),
                       TMPDIR=str(root / 'tmp'), TORCH_HOME=str(root / 'cache/torch'), HF_HOME=str(root / 'cache/hf'))
            for r in jobs:
                folder = root / 'outputs/padmtl' / r['id']
                with (logs / (r['id'] + '.log')).open('a', encoding='utf-8') as log:
                    for mode in ('smoke', 'train', 'test'):
                        if mode == 'smoke' and (folder / 'SMOKE_OK.json').exists(): continue
                        if mode == 'train' and (folder / 'TRAIN_COMPLETE.json').exists(): continue
                        if mode == 'test' and (folder / 'TEST_COMPLETE.json').exists(): continue
                        cmd = [sys.executable, '-u', str(Path(__file__).with_name('runner.py')), mode,
                               '--config', str(config_path), '--run', r['id']]
                        print('START', gpu, r['id'], mode, flush=True)
                        result = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL,
                                                stdout=log, stderr=subprocess.STDOUT)
                        if result.returncode:
                            raise RuntimeError(f'{r["id"]}/{mode} failed; see {log.name}; GPU worker stopped')
                    # User authorized removal of obsolete last checkpoints. Keep
                    # resume state until test has succeeded, then retain best only.
                    last = folder / 'last.pth'
                    if ((folder / 'TRAIN_COMPLETE.json').is_file() and
                        (folder / 'TEST_COMPLETE.json').is_file() and
                        (folder / 'best.pth').is_file() and last.is_file()):
                        if last.is_symlink() or folder.resolve() not in last.resolve().parents:
                            raise RuntimeError('Unsafe last checkpoint path')
                        record = dict(run=r['id'], path=str(last), bytes=last.stat().st_size,
                                      reason='train and test complete; best retained')
                        last.unlink()
                        with (logs / 'automatic_cleanup.jsonl').open('a') as f:
                            f.write(json.dumps(record) + '\n')
        failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            futures = [executor.submit(worker, gpu, jobs) for gpu, jobs in zip(gpus, assignments)]
            for f in concurrent.futures.as_completed(futures):
                try: f.result()
                except Exception as exc: failures.append(str(exc)); print('FAILED', exc, flush=True)
        if failures: raise RuntimeError('; '.join(failures))
        print('QUEUE COMPLETE', flush=True)


if __name__ == '__main__': main()
