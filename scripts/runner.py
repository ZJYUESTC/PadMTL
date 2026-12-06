#!/usr/bin/env python3
"""Isolated MAE completion suite; runs the self-contained MAE model and completion protocol.

Requires Linux + CUDA + the existing project environment. CLI help and plan do
not import torch. No network downloads or test-driven selection occur here.
"""
import argparse
import contextlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import digest, fingerprint, selection, improvement, require_mnt


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def setup(cfg):
    root = require_mnt(cfg['root'])
    for name in ('cache/torch', 'cache/hf', 'tmp', 'outputs/padmtl'):
        (root / name).mkdir(parents=True, exist_ok=True)
    os.environ.update(ENCODER='mae_b16', DET_CLASSES='2', NO_DETAIL='0',
                      DS_DIR=str(root / cfg['dataset']), TORCH_HOME=str(root / 'cache/torch'),
                      HF_HOME=str(root / 'cache/hf'), TMPDIR=str(root / 'tmp'),
                      HF_HUB_OFFLINE='1', TORCH_HUB_DISABLE_FORK_VALIDATION='1')
    os.environ['PADMTL_MAE_WEIGHTS'] = str(root / cfg['pretrained'])
    import numpy as np
    import torch
    globals().update(np=np, torch=torch)
    torch.set_num_threads(cfg['threads'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use plan or CPU tests locally')
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    np.random.seed(cfg['seed'])
    random.seed(cfg['seed'])
    mod = load_module('completion_project', REPO / cfg['model_file'])
    original_item = mod.Data.__getitem__
    def binary_item(self, index):
        image, target, mask, cls = original_item(self, index)
        if not bool(((mask == 0) | (mask == 1) | (mask == 255)).all()):
            raise ValueError('Unexpected segmentation category, not a binary encoding')
        return image, target, (mask > 0).long(), cls
    mod.Data.__getitem__ = binary_item
    # Detect the stale RoMA-only archives instead of silently training RoMA.
    norm = json.loads((REPO / cfg['normalization']).read_text())
    model = mod.Model(norm['mean'], norm['std']).cuda()
    enc = model.det.backbone.encoder
    if not any('ssl' in type(m).__module__.lower() or 'mae' in type(m).__name__.lower()
               for m in enc.modules()):
        raise RuntimeError('MAE encoder contract failed: installed model is stale or unsupported')
    if model.det.roi_heads.box_predictor.cls_score.out_features != 2:
        raise RuntimeError('Expected background + wellhead only (DET_CLASSES=2)')
    return root, mod, model


def capture_rng():
    return dict(py=random.getstate(), np=np.random.get_state(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(z):
    random.setstate(z['py']); np.random.set_state(z['np'])
    torch.set_rng_state(z['cpu']); torch.cuda.set_rng_state_all(z['cuda'])


def save_ckpt(path, z):
    tmp = path.with_suffix('.tmp')
    torch.save(z, tmp)
    os.replace(tmp, path)


def shared_init(root, model, protocol):
    """One immutable initialization per exact source/data/protocol hash."""
    import fcntl
    folder = root / 'outputs/padmtl/_init'
    folder.mkdir(parents=True, exist_ok=True)
    key = fingerprint(protocol)
    path = folder / (key + '.pth')
    with (folder / 'init.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            save_ckpt(path, dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                 rng=capture_rng(), protocol=protocol))
        z = torch.load(path, map_location='cpu', weights_only=False)
        if z['protocol'] != protocol:
            raise RuntimeError('Initialization provenance mismatch')
        model.load_state_dict(z['model'], strict=True)
        restore_rng(z['rng'])
    return str(path)


def modify(model, arm):
    """Keep detector shapes identical. No-detail = zeroed detail information.

    This is an information-path ablation, not a smaller/restructured FPN.
    """
    b = model.det.backbone
    if not arm['detail']:
        if not hasattr(b, 'detail'):
            raise RuntimeError('Expected backbone.detail module')
        b.detail.requires_grad_(False)
        original = b.detail.forward

        def zeros(x):
            with torch.no_grad():
                return tuple(torch.zeros_like(y) for y in original(x))
        b.detail.forward = zeros
    if not arm['adapters']:
        if not hasattr(b, 'adapters'):
            raise RuntimeError('Expected backbone.adapters module')
        b.adapters.requires_grad_(False)
        b.adapters.forward = lambda x, task: x


def rgb_proxy(images, arm):
    if arm.get('rgb_proxy'):
        return [torch.cat((x[:3], x[:3].mean(0, keepdim=True)), 0) for x in images]
    return images


def losses(model, batch, mod, arm, rmi):
    import torch.nn.functional as F
    ims, targets, masks, cls = mod.to_cuda(batch)
    ims = rgb_proxy(ims, arm)
    # One shared transform/backbone call. Single-task c/s do not run RPN/RoI.
    if 'd' in arm['tasks']:
        det, logits, seg, aux = model(ims, targets)
    else:
        transformed, _ = model.det.transform(ims, None)
        b = model.det.backbone
        b(transformed.tensors)
        raw = b.raw
        logits = model.cls(b.adapters(raw[-1], 'cls').mean((2, 3)))
        seg, aux = model.seg([b.adapters(x, 'seg') for x in raw])
        det = {}
    sw = seg.new_tensor([1., 2.], dtype=torch.float32)
    parts = {}
    if 'c' in arm['tasks']:
        parts['c'] = F.cross_entropy(logits.float(), cls)
    if 's' in arm['tasks']:
        parts['s'] = F.cross_entropy(seg.float(), masks, weight=sw) + .4 * F.cross_entropy(aux.float(), masks, weight=sw)
        if arm['rmi']:
            # Archived RMI uses sigmoid one-vs-rest; preserve that definition.
            with torch.autocast('cuda', enabled=False):
                parts['s'] = parts['s'] + rmi(seg.float(), masks)
    if 'd' in arm['tasks']:
        parts['d'] = sum(det.values())
    return parts


def stream(mod, cfg, start):
    """Replayable per-epoch permutation and per-item augmentation seed.

    Resume follows exact sample/augmentation order even with persistent workers;
    independent loader generators do not advance the model/dropout RNG.
    """
    from torch.utils.data import DataLoader, Dataset, Sampler
    class Seeded(Dataset):
        def __init__(self): self.base = mod.Data('train', True)
        def __len__(self): return len(self.base)
        def __getitem__(self, pair):
            epoch, idx = pair
            state = random.getstate(), np.random.get_state(), torch.get_rng_state()
            seed = (cfg['seed'] + epoch * 1000003 + idx) % (2 ** 32)
            random.seed(seed); np.random.seed(seed); torch.random.default_generator.manual_seed(seed)
            try: return self.base[idx]
            finally:
                random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
    ds = Seeded()
    per_epoch = len(ds) // cfg['micro']
    if not per_epoch: raise RuntimeError('Dataset smaller than micro batch')
    accumulation = cfg['effective_batch'] // cfg['micro']
    epoch, offset = divmod(start * accumulation, per_epoch)
    class Order(Sampler):
        def __iter__(self):
            gen = torch.Generator().manual_seed(cfg['seed'] + epoch)
            indices = torch.randperm(len(ds), generator=gen).tolist()[:per_epoch * cfg['micro']]
            return iter((epoch, i) for i in indices[offset * cfg['micro']:])
        def __len__(self): return (per_epoch - offset) * cfg['micro']
    while True:
        loader = DataLoader(ds, batch_size=cfg['micro'], sampler=Order(),
                            num_workers=cfg['workers'], collate_fn=mod.collate, pin_memory=True,
                            generator=torch.Generator().manual_seed(cfg['seed'] + epoch),
                            persistent_workers=False, drop_last=True)
        yield from loader
        epoch += 1; offset = 0


@contextlib.contextmanager
def isolated_rng():
    z = capture_rng()
    try: yield
    finally: restore_rng(z)


@contextlib.contextmanager
def evaluation_state(model):
    z = model.training
    model.eval()
    try: yield
    finally: model.train(z)


def evaluate(model, mod, cfg, arm, split, output=None):
    from metrics import evaluate_model
    with isolated_rng(), evaluation_state(model), torch.inference_mode():
        return evaluate_model(model, mod, cfg, arm, split, output, rgb_proxy)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['plan', 'smoke', 'train', 'test', 'probe'])
    ap.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/suite.json'))
    ap.add_argument('--run', default='M00_full')
    ap.add_argument('--checkpoint', help='Explicit checkpoint for test/probe; defaults to this run best.pth')
    ap.add_argument('--probe-batches', type=int, default=8)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding='utf-8'))
    arm = next(r for r in cfg['runs'] if r['id'] == a.run)
    if a.mode == 'plan':
        print(json.dumps(cfg, indent=2, ensure_ascii=False)); return
    if cfg['effective_batch'] % cfg['micro'] or cfg['micro'] <= 0:
        raise ValueError('effective_batch must be a positive multiple of micro')
    import fcntl
    root = require_mnt(cfg['root'])
    out = root / 'outputs/padmtl' / a.run
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.mode == 'train' and (out / 'TRAIN_COMPLETE.json').exists():
            print('SKIP training complete; run test separately if needed'); return
        audit_file = root / 'reports/padmtl/data_audit.json'
        if not audit_file.exists():
            raise RuntimeError('Run audit_data.py before GPU smoke/train/evaluation')
        audited = json.loads(audit_file.read_text())
        for split in ('train', 'val', 'test'):
            if audited[split]['manifest_sha256'] != digest(root / cfg['dataset'] / (split + '.json')):
                raise RuntimeError('Manifest changed since CPU audit; rerun audit_data.py')
        root, mod, model = setup(cfg)
        code_paths = [Path(__file__), Path(__file__).with_name('metrics.py'),
                      Path(__file__).with_name('common.py'), REPO / cfg['model_file'],
                      REPO / 'padmtl/encoder.py', REPO / 'padmtl/components.py',
                      REPO / 'padmtl/data.py', REPO / 'padmtl/rmi_loss.py',
                      root / cfg['pretrained']]
        # Missing archived dependencies/pretraining must fail; no silent replacement.
        files = {str(p): digest(p) for p in code_paths}
        data_hashes = {s: digest(root / cfg['dataset'] / (s + '.json')) for s in ('train', 'val', 'test')}
        protocol = dict(cfg={k: v for k, v in cfg.items() if k != 'runs'},
                        code=files, manifests=data_hashes,
                        normalization=digest(REPO / cfg['normalization']))
        init_path = shared_init(root, model, protocol)
        modify(model, arm)
        run_protocol = dict(common=protocol, arm=arm, init=init_path)
        ident = fingerprint(run_protocol)
        if (out / 'protocol.json').exists():
            if json.loads((out / 'protocol.json').read_text()) != run_protocol:
                raise RuntimeError('Protocol changed: choose a new suite directory; never mix resume histories')
        else:
            dump(out / 'protocol.json', run_protocol)
        from padmtl.rmi_loss import RMIRegion
        rmi = RMIRegion(num_classes=2, rmi_radius=3, rmi_pool_way=0,
                        rmi_pool_size=3, rmi_pool_stride=3).cuda()
        if a.mode in ('test', 'probe'):
            ckpt = Path(a.checkpoint) if a.checkpoint else out / 'best.pth'
            z = torch.load(ckpt, map_location='cpu', weights_only=False)
            if z.get('protocol_hash') != ident:
                raise RuntimeError('Checkpoint not from this frozen run; historical checkpoints need separate evaluation protocol')
            model.load_state_dict(z['model'], strict=True)
            if a.mode == 'probe':
                from probe import run_probe
                result = run_probe(model, mod, cfg, arm, rmi, a.probe_batches, losses, stream)
                result.update(step=z['step'], checkpoint_sha256=digest(ckpt), protocol_hash=ident)
                dump(out / 'gradient_probe.json', result)
            else:
                if not (out / 'TRAIN_COMPLETE.json').exists(): raise RuntimeError('Training incomplete')
                if (out / 'TEST_COMPLETE.json').exists(): print('SKIP test already frozen'); return
                result = evaluate(model, mod, cfg, arm, 'test', out / 'test_predictions.jsonl')
                dump(out / 'test.json', dict(metrics=result, step=z['step'], checkpoint_sha256=digest(ckpt), protocol_hash=ident))
                dump(out / 'TEST_COMPLETE.json', dict(step=z['step'], protocol_hash=ident))
            return
        enc = list(model.det.backbone.encoder.parameters())
        enc_ids = {id(p) for p in enc}
        optimizer = torch.optim.AdamW([
            dict(params=[p for p in enc if p.requires_grad], lr=cfg['encoder_lr']),
            dict(params=[p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids], lr=cfg['head_lr'])],
            weight_decay=cfg['weight_decay'])
        weights = dict(zip('csd', cfg['weights']))
        # Preserve task-specific outer coefficients in ST too, avoiding a hidden
        # scale change alongside removal of competing gradients.
        def objective(parts): return sum(weights[t] * v for t, v in parts.items())
        if a.mode == 'smoke':
            ds = mod.Data('train', False)
            pair = [next(i for i, row in enumerate(ds.rows) if row['class_label'] == c) for c in (1, 0)]
            ids = (pair * ((cfg['micro'] + 1) // 2))[:cfg['micro']]
            model.train(); optimizer.zero_grad(set_to_none=True)
            before = next(model.det.backbone.encoder.parameters()).detach().clone()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                parts = losses(model, mod.collate([ds[i] for i in ids]), mod, arm, rmi)
                loss = objective(parts)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite smoke loss')
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(gn): raise RuntimeError('Nonfinite smoke gradient')
            optimizer.step()
            if torch.equal(before, next(model.det.backbone.encoder.parameters()).detach()):
                raise RuntimeError('Encoder did not update')
            model.eval()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                ims, _, _, _ = mod.to_cuda(mod.collate([ds[i] for i in ids]))
                det, cl, seg, aux = model(rgb_proxy(ims, arm))
            assert cl.shape == (len(ids), 2) and seg.shape == (len(ids), 2, 256, 256)
            assert all(int(x['labels'].max()) <= 1 for x in det if len(x['labels']))
            dump(out / 'SMOKE_OK.json', dict(protocol_hash=ident, loss=float(loss.detach()),
                                           peak_gib=torch.cuda.max_memory_allocated() / 2**30))
            print('SMOKE_OK'); return
        smoke = out / 'SMOKE_OK.json'
        if not smoke.exists() or json.loads(smoke.read_text())['protocol_hash'] != ident:
            raise RuntimeError('A matching smoke test is required')
        start, best, patience_ref, stale, best_step = 0, -1., -1., 0, 0
        if (out / 'last.pth').exists():
            z = torch.load(out / 'last.pth', map_location='cpu', weights_only=False)
            if z['protocol_hash'] != ident: raise RuntimeError('Resume protocol mismatch')
            model.load_state_dict(z['model'], strict=True); optimizer.load_state_dict(z['optimizer'])
            start, best, patience_ref, stale, best_step = (z[k] for k in ('step', 'best', 'patience_ref', 'stale', 'best_step'))
            restore_rng(z['rng'])
        batches = stream(mod, cfg, start)
        accumulation = cfg['effective_batch'] // cfg['micro']
        stopped = False
        began = time.time()
        step = start
        for step in range(start + 1, cfg['max_steps'] + 1):
            model.train(); optimizer.zero_grad(set_to_none=True)
            for group, base in zip(optimizer.param_groups, (cfg['encoder_lr'], cfg['head_lr'])):
                group['lr'] = base * min(1., step / 500) * (1 - .9 * step / cfg['max_steps'])
            totals = {}
            for _ in range(accumulation):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    parts = losses(model, next(batches), mod, arm, rmi)
                    loss = objective(parts) / accumulation
                if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at step {step}')
                loss.backward()
                for t, v in parts.items(): totals[t] = totals.get(t, 0.) + float(v.detach()) / accumulation
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(gn): raise RuntimeError(f'Nonfinite gradients at step {step}')
            optimizer.step()
            if step % 50 == 0:
                print(json.dumps(dict(step=step, losses=totals, gradient_norm=float(gn), elapsed=time.time() - began)), flush=True)
            if step % cfg['val_every'] == 0 or step == cfg['max_steps']:
                metrics = evaluate(model, mod, cfg, arm, 'val')
                score = selection(metrics, arm['tasks'])
                if not np.isfinite(score): raise RuntimeError('Nonfinite validation score')
                best, patience_ref, stale, is_best = improvement(score, best, patience_ref, stale, cfg['min_delta'])
                # Before min_steps, collect validation bests but do not count patience.
                if step < cfg['min_steps']: stale = 0
                if is_best: best_step = step
                z = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=capture_rng(), step=step,
                         best=best, patience_ref=patience_ref, stale=stale, best_step=best_step,
                         protocol_hash=ident, validation=metrics)
                save_ckpt(out / 'last.pth', z)
                if is_best: save_ckpt(out / 'best.pth', z)
                with (out / 'validation.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(step=step, score=score, best=best, best_step=best_step, metrics=metrics)) + '\n')
                print('VALIDATION', step, score, 'BEST', best_step, best, flush=True)
                if step >= cfg['min_steps'] and stale >= cfg['patience']:
                    stopped = True; break
        dump(out / 'TRAIN_COMPLETE.json', dict(step=step, best_step=best_step, best=best,
                                             early_stopped=stopped, protocol_hash=ident))


if __name__ == '__main__':
    main()
