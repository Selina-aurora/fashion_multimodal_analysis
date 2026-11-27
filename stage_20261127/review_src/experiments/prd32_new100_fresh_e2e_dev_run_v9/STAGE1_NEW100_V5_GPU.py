# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Run genuine frozen V5 on 100 raw images; this step never reads GT or target boxes.
Run with py312 / GPU. Partial results are resumable by SHA256.
"""
import argparse, math, statistics, sys, time
import numpy as np
from pathlib import Path
from common_v9 import *
SCORE = 0.4
MASK = 0.5
TOPK = 8
CLASS = {1: 'top', 2: 'pants', 3: 'skirt', 4: 'outerwear', 5: 'dress', 6: 'shoe', 7: 'bag', 8: 'accessory'}

def step(rows, limit):
    """Implement the step operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.
        limit: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    import torch
    from PIL import Image, ImageDraw
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_REQUIRED_FOR_REAL_FROZEN_V5')
    sys.path.insert(0, str(SRC))
    from fashion_multimodal_analysis.segmentation.modeling import build_evaluation_model
    from fashion_multimodal_analysis.evaluation.runtime import predict_timed
    from fashion_multimodal_analysis.common.schema import ID_TO_CLASS
    if {int(k): str(v) for k, v in ID_TO_CLASS.items()} != CLASS:
        raise RuntimeError('V5_CLASS_MAP_CHANGED')
    output_init()
    (OUT / 'masks').mkdir(exist_ok=True)
    (OUT / 'v5_previews').mkdir(exist_ok=True)
    save_json(OUT / 'V5_CONFIG.json', {'schema': 'new100_real_frozen_v5_v9', 'checkpoint_sha': CKPT_SHA, 'source_factory_sha': MODEL_FACTORY_SHA, 'score': SCORE, 'mask': MASK, 'topk': TOPK, 'new_instances_not_historic_ids': True, 'gt_read': False})
    path = OUT / 'V5_PREDICTIONS100_NO_GT.jsonl'
    done = load_jl(path)
    seen = {r['candidate_id']: r for r in done}
    if len(done) != len(seen):
        raise RuntimeError('DUPLICATE_RESUME_V5')
    inputs = {r['candidate_id']: r for r in rows}
    for r in done:
        if r['candidate_id'] not in inputs or r['image_sha256'] != inputs[r['candidate_id']]['image_sha256']:
            raise RuntimeError('RESUME_INPUT_IDENTITY_MISMATCH')
        for c in r['candidates']:
            p = OUT / c['mask_file']
            if not p.is_file() or sha(p) != c['mask_sha256']:
                raise RuntimeError('RESUME_MASK_INVALID:' + str(p))
    pending = [r for r in rows[:limit] if r['candidate_id'] not in seen]
    if pending:
        print('LOADING_PINNED_V5_GPU', torch.cuda.get_device_name(0), flush=True)
        cp = torch.load(CKPT, map_location='cpu', weights_only=False)
        if int(cp.get('epoch', -1)) != 15:
            raise RuntimeError('CHECKPOINT_EPOCH_NOT_15')
        par = cp.get('args', {})
        model = build_evaluation_model(int(par.get('min_size', 640)), int(par.get('max_size', 1024)))
        model.load_state_dict(cp['model_state_dict'], strict=True)
        del cp
        model = model.to('cuda').eval()
        with torch.inference_mode():
            for ix, r in enumerate(rows[:limit], 1):
                cid = r['candidate_id']
                if cid in seen:
                    print(f'{ix}/{limit} {cid} RESUMED', flush=True)
                    continue
                with Image.open(r['image_path']) as image:
                    image = image.convert('RGB')
                w, h = image.size
                boxes, labels, scores, masks, ms = predict_timed(image, model, torch.device('cuda'), SCORE, MASK)
                idx = sorted(range(len(scores)), key=lambda j: (-float(scores[j]), j))[:TOPK]
                candidates = []
                preview = image.copy()
                draw = ImageDraw.Draw(preview)
                for j in idx:
                    conf = float(scores[j])
                    lab = int(labels[j])
                    bb = np.asarray(boxes[j], dtype=float).reshape(-1)
                    if lab not in CLASS or not math.isfinite(conf) or conf < SCORE or (bb.size != 4) or (not np.isfinite(bb).all()):
                        continue
                    b = [max(0.0, float(bb[0])), max(0.0, float(bb[1])), min(w, float(bb[2])), min(h, float(bb[3]))]
                    if b[2] <= b[0] or b[3] <= b[1]:
                        continue
                    m = np.asarray(masks[j])
                    m = m[0] if m.ndim == 3 and m.shape[0] == 1 else m
                    if m.shape != (h, w) or not np.isin(m, [0, 1, False, True]).all():
                        raise RuntimeError('MASK_NOT_BINARY_OR_SHAPE_CHANGED:' + cid)
                    name = f'new_pred_{len(candidates):04d}'
                    rel = f'masks/{cid}_{name}.png'
                    dest = OUT / rel
                    Image.fromarray(m.astype('uint8') * 255).save(dest)
                    candidates.append({'new_candidate_id': name, 'class_id': lab, 'category': CLASS[lab], 'score': conf, 'bbox': [round(x, 3) for x in b], 'mask_file': rel, 'mask_sha256': sha(dest)})
                    draw.rectangle(tuple(b), outline=(255, 85, 0), width=max(2, min(w, h) // 170))
                    draw.text((b[0] + 3, b[1] + 3), f'{name} {CLASS[lab]} {conf:.2f}', fill=(255, 85, 0))
                preview.thumbnail((850, 850))
                preview.save(OUT / 'v5_previews' / f'{cid}_v5.jpg', quality=80)
                entry = {'candidate_id': cid, 'image_sha256': r['image_sha256'], 'image_width': w, 'image_height': h, 'v5_inference_ms': round(float(ms), 3), 'candidates': candidates, 'status': 'REAL_FROZEN_V5'}
                append_jsonl(path, entry)
                seen[cid] = entry
                print(f'{ix}/{limit} {cid} V5_CANDIDATES={len(candidates)} {ms:.1f}ms', flush=True)
    done = list(seen.values())
    lat = [r['v5_inference_ms'] for r in done]
    save_json(OUT / 'V5_SUMMARY.json', {'completed_images': len(done), 'expected_images': 100, 'candidate_total': sum((len(x['candidates']) for x in done)), 'no_candidate_images': sum((not x['candidates'] for x in done)), 'p50_v5_ms': pct(lat, 0.5), 'p95_v5_ms': pct(lat, 0.95), 'gt_read': False, 'formal_acceptance': False})
    zip_result()
    print(f'V5_DONE {len(done)}/100', flush=True)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    ap = argparse.ArgumentParser()
    a = ap.add_mutually_exclusive_group(required=True)
    for m in ('selftest', 'check', 'run', 'pack'):
        a.add_argument('--' + m, action='store_true')
    ap.add_argument('--limit', type=int, default=100)
    v = ap.parse_args()
    if v.selftest:
        assert 0 <= iou([0, 0, 10, 10], [5, 5, 15, 15]) <= 1
        assert len(manifest(check_images=False)) == 100
        print('SELFTEST_PASS: 100 input requests; no labels; bbox IoU; no GPU')
        return
    if v.pack:
        zip_result()
        return
    rows = manifest(check_images=True)
    check_v5()
    print('CHECK_PASS: 100/100 originals SHA verified; real frozen V5 pinned; NO_GT', flush=True)
    if v.run:
        if not 1 <= v.limit <= 100:
            raise RuntimeError('LIMIT_1_TO_100')
        step(rows, v.limit)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L2: -*- coding: utf-8 -*-
