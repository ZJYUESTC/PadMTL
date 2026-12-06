"""All-tile, single-wellhead evaluation; no classification gating of outputs."""
import contextlib
import io
import json
import os
from pathlib import Path
from common import confusion_metrics


def evaluate_model(model, mod, cfg, arm, split, output, transform):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision.ops import box_iou
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ds = mod.Data(split, False)
    loader = DataLoader(ds, batch_size=cfg['micro'], num_workers=cfg['workers'],
                        collate_fn=mod.collate, pin_memory=True,
                        generator=torch.Generator().manual_seed(cfg['seed']))
    conf = np.zeros((2, 2), dtype=np.int64)
    pos_conf = conf.copy()
    truth, probabilities, images, annotations, predictions = [], [], [], [], []
    neg_pixels = neg_false = neg_nonempty = neg_count = 0
    duplicate = counted = outside = 0
    per_image = []
    for batch in loader:
        ims, targets, masks, cls = mod.to_cuda(batch)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            det, logits, seg, _ = model(transform(ims, arm))
        probs = logits.float().softmax(1)[:, 1].cpu().numpy()
        pad = seg.argmax(1).cpu().numpy()
        gt = masks.cpu().numpy()
        classes = cls.cpu().numpy()
        if not set(np.unique(gt)).issubset({0, 1}): raise ValueError('Non-binary pad mask')
        conf += np.bincount((gt * 2 + pad).ravel(), minlength=4).reshape(2, 2)
        for j, (t, d) in enumerate(zip(targets, det)):
            idx = len(images)
            iid = int(t['image_id'].item())
            if iid != idx: raise ValueError('Dataset image_id is not sequential; adapt metrics explicitly')
            image_h, image_w = gt[j].shape
            images.append(dict(id=iid, height=image_h, width=image_w))
            truth.append(int(classes[j])); probabilities.append(float(probs[j]))
            if classes[j]:
                pos_conf += np.bincount((gt[j] * 2 + pad[j]).ravel(), minlength=4).reshape(2, 2)
            else:
                if gt[j].any() or len(t['boxes']): raise ValueError('Negative target is nonempty')
                neg_pixels += pad[j].size; neg_false += int(pad[j].sum())
                neg_nonempty += int(pad[j].any()); neg_count += 1
            if len(t['labels']) and not bool((t['labels'] == 1).all()):
                raise ValueError('Unexpected gathering or unknown GT category')
            for b in t['boxes'].cpu().tolist():
                x0, y0, x1, y1 = b
                annotations.append(dict(id=len(annotations) + 1, image_id=iid, category_id=1,
                                        bbox=[x0, y0, x1-x0, y1-y0], area=(x1-x0)*(y1-y0), iscrowd=0))
            boxes = d['boxes'].float().cpu()
            scores = d['scores'].float().cpu()
            labels = d['labels'].cpu()
            if len(labels) and not bool((labels == 1).all()): raise ValueError('Unexpected predicted category')
            selected = boxes[scores >= cfg['diagnostic_score']]
            n = len(selected); counted += n
            # Number of lower-score boxes sharing IoU>=.5 with an earlier box.
            # Torchvision returns descending scores; explicitly sort for safety.
            selected = boxes[torch.argsort(scores, descending=True)][torch.sort(scores, descending=True).values >= cfg['diagnostic_score']]
            if n > 1:
                mat = box_iou(selected, selected)
                duplicate += int(torch.triu(mat >= .5, diagonal=1).any(dim=0).sum())
            for b in selected.numpy():
                x0, y0 = np.floor(b[:2]).astype(int)
                x1, y1 = np.ceil(b[2:]).astype(int)
                x0, x1 = np.clip([x0, x1], 0, image_w)
                y0, y1 = np.clip([y0, y1], 0, image_h)
                region = pad[j, y0:y1, x0:x1]
                # Diagnostic only: predicted-pad agreement is not annotation correctness.
                outside += int(not region.size or region.mean() < .5)
            for b, s in zip(boxes.tolist(), scores.tolist()):
                x0, y0, x1, y1 = b
                predictions.append(dict(image_id=iid, category_id=1, score=s, bbox=[x0, y0, x1-x0, y1-y0]))
            fg_inter = int(((pad[j] == 1) & (gt[j] == 1)).sum())
            fg_union = int(((pad[j] == 1) | (gt[j] == 1)).sum())
            per_image.append(dict(index=iid, class_label=int(classes[j]), cls_probability=float(probs[j]),
                                  fg_inter=fg_inter, fg_union=fg_union, predicted_pad_pixels=int(pad[j].sum()),
                                  detections=[p for p in predictions[-len(boxes):]] if len(boxes) else []))
    y = np.asarray(truth); p = np.asarray(probabilities); yp = p >= .5
    tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    auc = None
    if (y == 0).any() and (y == 1).any():
        negatives = np.sort(p[y == 0]); positives = p[y == 1]
        lower = np.searchsorted(negatives, positives, side='left')
        upper = np.searchsorted(negatives, positives, side='right')
        auc = float(((lower + upper) / 2).sum() / (len(negatives) * len(positives)))
    ap50 = ap5095 = None
    if annotations:
        ap50 = ap5095 = 0.
        if predictions:
            with contextlib.redirect_stdout(io.StringIO()):
                coco = COCO()
                coco.dataset = dict(images=images, annotations=annotations, info={},
                                    categories=[dict(id=1, name='wellhead')])
                coco.createIndex()
                ev = COCOeval(coco, coco.loadRes(predictions), 'bbox')
                ev.params.catIds = [1]; ev.params.maxDets = [1, 10, 100]
                ev.evaluate(); ev.accumulate(); ev.summarize()
                ap5095, ap50 = float(ev.stats[0]), float(ev.stats[1])
    result = dict(split=split, n=len(y), positives=int(y.sum()), negatives=int((y == 0).sum()),
                  cls_accuracy=float((yp == y).mean()), cls_precision=tp / max(1, tp+fp),
                  cls_recall=tp / max(1, tp+fn), cls_f1=2*tp / max(1, 2*tp+fp+fn), cls_auc=auc,
                  seg_iou_all=confusion_metrics(conf.tolist())['iou'],
                  seg_iou_positive=confusion_metrics(pos_conf.tolist())['iou'],
                  seg_miou_all=confusion_metrics(conf.tolist())['miou'],
                  seg_dice_all=confusion_metrics(conf.tolist())['dice'],
                  seg_confusion=conf.tolist(), det_ap50=ap50, det_ap5095=ap5095,
                  gt_boxes=len(annotations), negative_pad_pixel_rate=neg_false/max(1, neg_pixels),
                  negative_nonempty_pad_rate=neg_nonempty/max(1, neg_count),
                  duplicate_box_rate=duplicate/max(1, counted),
                  outside_predicted_pad_box_rate=outside/max(1, counted),
                  diagnostic_box_count=counted, diagnostic_score=cfg['diagnostic_score'])
    if output:
        output = Path(output); tmp = output.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            for r in per_image: f.write(json.dumps(r) + '\n')
        os.replace(tmp, output)
    return result
