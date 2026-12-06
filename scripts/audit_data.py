#!/usr/bin/env python3
"""CPU-only full manifest/label audit before any GPU queue starts."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from common import digest, require_mnt


def audit(cfg):
    import numpy as np
    from PIL import Image
    root = require_mnt(cfg['root'])
    seen, split_groups, report = set(), {}, {}
    known_group_keys = ('scene_id', 'source_scene', 'scene', 'group_id', 'group', 'source_id')
    def read_row(row):
        with Image.open(row['image']) as im: image = np.array(im)
        path = Path(row['mask']) if row.get('mask') else None
        if path and path.exists():
            with Image.open(path) as im: mask = np.array(im)
        elif row['class_label']: raise ValueError(f'Positive missing mask: {path}')
        else: mask = np.zeros((256, 256), dtype=np.uint8)
        path = Path(row['boxes']) if row.get('boxes') else None
        boxes = json.loads(path.read_text()) if path else []
        return row, image, mask, boxes
    def loaded(rows):
        # Bound decoded arrays to 32 records; parallelize FUSE latency, not RAM use.
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i in range(0, len(rows), 32):
                yield from pool.map(read_row, rows[i:i+32])
    for split in ('train', 'val', 'test'):
        path = root / cfg['dataset'] / (split + '.json')
        rows = json.loads(path.read_text())
        groups = set(); positives = boxes_n = 0; missing_groups = masks_255 = 0
        for row_index, (row, image, mask, boxes) in enumerate(loaded(rows)):
            if row_index % 1000 == 0:
                print(f'AUDIT_PROGRESS {split} {row_index}/{len(rows)}', flush=True)
            image_path = str(Path(row['image']).resolve())
            if image_path in seen: raise ValueError(f'Duplicate image across/within splits: {image_path}')
            seen.add(image_path)
            y = int(row['class_label'])
            if y not in (0, 1): raise ValueError('Classification label not binary')
            positives += y
            if image.shape != (256, 256, 4) or image.dtype != np.uint8:
                raise ValueError(f'Unexpected RGBN image shape/type: {image_path}')
            mask_path = Path(row['mask']) if row.get('mask') else None
            if mask.shape != (256, 256) or not set(np.unique(mask)).issubset({0, 1, 255}):
                raise ValueError(f'Expected binary mask IDs 0/1 or 0/255: {mask_path}')
            masks_255 += int((mask == 255).any())
            box_path = Path(row['boxes']) if row.get('boxes') else None
            if box_path and not box_path.exists(): raise ValueError(f'Missing box file: {box_path}')
            for b in boxes:
                if b['label'] not in ('井口设施','井口','wellhead','1',1): raise ValueError(f'Unexpected class: {b["label"]}')
                pts = np.asarray(b['points'], dtype=float)
                if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
                    raise ValueError(f'Invalid box points: {box_path}')
                # Polygon/rectangle conversion leaves sub-ulp boundary noise,
                # e.g. -1.8e-15. Existing loader clamps it to zero.
                if (pts < -1e-6).any() or (pts > 256 + 1e-6).any() or not (pts.max(0) > pts.min(0)).all():
                    raise ValueError(f'Invalid box geometry: {box_path}')
            if not y and (mask.any() or boxes): raise ValueError(f'Negative has labels: {image_path}')
            if y and not mask.any() and not boxes: raise ValueError(f'Empty positive: {image_path}')
            boxes_n += len(boxes)
            g = next((row[k] for k in known_group_keys if row.get(k) is not None), None)
            if g is None: missing_groups += 1
            else: groups.add(str(g))
        split_groups[split] = groups
        report[split] = dict(n=len(rows), positive=positives, negative=len(rows)-positives,
                             boxes=boxes_n, groups=len(groups), missing_group_metadata=missing_groups,
                             masks_encoded_255=masks_255,
                             manifest_sha256=digest(path))
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        overlap = split_groups[a] & split_groups[b]
        if overlap: raise ValueError(f'Group leakage {a}/{b}: {sorted(overlap)[:5]}')
    report['geographic_independence'] = 'Not established by group/path checks; requires footprint GIS audit'
    report['group_check_complete'] = all(x['missing_group_metadata'] == 0 for k, x in report.items() if k in split_groups)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/suite.json'))
    a = p.parse_args(); cfg = json.loads(Path(a.config).read_text())
    result = audit(cfg)
    out = require_mnt(cfg['root']) / 'reports/padmtl'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'data_audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
