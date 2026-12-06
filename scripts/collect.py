#!/usr/bin/env python3
"""Read-only status/CSV collector; never ranks arms by test results."""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/suite.json'))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    root = Path(cfg['root'])
    rows = []
    for arm in cfg['runs']:
        p = root / 'outputs/padmtl' / arm['id']
        r = dict(id=arm['id'], tasks=arm['tasks'], rmi=arm['rmi'], detail=arm['detail'],
                 adapters=arm['adapters'], status='not_started')
        if (p / 'SMOKE_OK.json').exists(): r['status'] = 'smoke_passed'
        if (p / 'validation.jsonl').exists():
            lines = (p / 'validation.jsonl').read_text().splitlines()
            z = json.loads(lines[-1]); r.update(last_step=z['step'], best_step=z['best_step'], val_best=z['best'])
            r['status'] = 'started_or_interrupted_check_process'
        if (p / 'TRAIN_COMPLETE.json').exists():
            z = json.loads((p / 'TRAIN_COMPLETE.json').read_text())
            r.update(status='trained', early_stopped=z['early_stopped'])
        if (p / 'TEST_COMPLETE.json').exists():
            z = json.loads((p / 'test.json').read_text())['metrics']
            r['status'] = 'tested'
            for key in ('cls_f1', 'cls_auc', 'seg_iou_all', 'seg_iou_positive', 'det_ap50',
                        'negative_pad_pixel_rate', 'duplicate_box_rate', 'outside_predicted_pad_box_rate'):
                r[key] = z[key] if (key[0] not in 'csd' or {'c':'c','s':'s','d':'d'}[key[0]] in arm['tasks']) else None
        rows.append(r)
    out = root / 'reports/padmtl'; out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == '__main__': main()
