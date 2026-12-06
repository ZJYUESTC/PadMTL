"""Dependency-free protocol helpers, also used by CPU unit tests."""
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def selection(metrics, tasks):
    keys = dict(c="cls_f1", s="seg_iou_all", d="det_ap50")
    return sum(metrics[keys[t]] for t in tasks) / len(tasks)


def improvement(score, best, patience_ref, stale, delta):
    # Save every true best, but reset patience only after a material gain.
    is_best = score > best
    if score > patience_ref + delta:
        patience_ref, stale = score, 0
    else:
        stale += 1
    return max(best, score), patience_ref, stale, is_best


def confusion_metrics(conf):
    tn, fp = conf[0]
    fn, tp = conf[1]
    fg = tp / max(1, tp + fp + fn)
    bg = tn / max(1, tn + fp + fn)
    return dict(iou=fg, miou=(fg + bg) / 2,
                dice=2 * tp / max(1, 2 * tp + fp + fn))


def require_mnt(path):
    p = Path(path).resolve()
    if p != Path('/mnt') and Path('/mnt') not in p.parents:
        raise ValueError(f'Persistent artifacts must be under /mnt: {p}')
    return p
