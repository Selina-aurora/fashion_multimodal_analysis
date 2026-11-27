# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V75: fresh segmentation then shared CLIP on anchored and newly matched boxes.
Separate GPU environments, sequential stages; not a deployed service."""
import argparse, hashlib, json, math, os, statistics, time, zipfile, traceback
from pathlib import Path
import numpy as np
from PIL import Image
import v74
import v73_category as cat
import v61_shadow as v61
from v75_seg import v72_category as seg
H = Path(__file__).resolve().parent
O = H / 'output_v75'
need = v61.need
read = v61.read
write = v61.write
fs = v61.fs
FIELDS = v61.FIELDS

def load():
    """Implement the load operation in this experiment.

    Returns:
        14-element tuple. See the branches below for exact values."""
    need(all((fs(H / k) == v for k, v in read(H / 'V75_LOCK.json').items())), 'V75_LOCK_DRIFT')
    p, refs, old, prior, e, labs, head, texts, b, c, co, pa, expect = v74.load()
    rr, cfg = seg.frozen()
    rr = {q['id']: q for q in rr}
    prev = read(H / 'V75_V74_LIVE.json')
    prev = {q['id']: q for q in prev}
    need(set(rr) == set(prev) == {q['id'] for q in p}, 'IDENTITY')
    for q in p:
        i = q['id']
        need(rr[i]['image_sha256'] == q['image_sha256'] == prev[i]['source_sha256'] and rr[i]['roi_rgb_sha256'] == old[i]['roi_rgb_sha256'] == prev[i]['roi_rgb_sha256'] and (prev[i]['candidate'] == expect[i]), 'REFERENCE_DRIFT:' + i)
    return (p, refs, old, prior, e, labs, head, texts, c, co, pa, rr, prev, cfg)

def fresh_evidence(f, c, row):
    """Implement the fresh evidence operation in this experiment.

    Args:
        f: Feature or field input, as used below.
        c: Input to the operation; see its use in the implementation. Accesses: ['text'].
        row: One experiment record. Accesses: ['match'], ['pred'].

    Returns:
        mapping. See the branches below for exact values."""
    scores = f @ c['text'].T
    order = np.argsort(-scores, kind='stable')
    ranks = [{'label': cat.CATS[int(j)], 'cosine': float(scores[j])} for j in order]
    base = ranks[0]['label']
    g = base
    m = row['match']
    pred = row['pred']
    if m['status'] == 'MATCH':
        k = pred['matched_seg']
        s = pred['seg_score']
        if s >= seg.MIN_SCORE and k in [x['label'] for x in ranks[:3]] and (ranks[0]['cosine'] - ranks[1]['cosine'] <= seg.CLIP_GAP):
            g = k
    return {'pred': {'clip': base, 'guard': g}}

def crop(im, box):
    """Create a bounded image region; invalid coordinates are handled by the local checks.

    Args:
        im: Image input. Accesses: .crop, .width, .height.
        box: Input to the operation; see its use in the implementation.

    Returns:
        result of im.crop. See the branches below for exact values."""
    x1, y1, x2, y2 = map(float, box)
    need(all((math.isfinite(v) for v in (x1, y1, x2, y2))) and 0 <= x1 < x2 <= im.width + 0.01 and (0 <= y1 < y2 <= im.height + 0.01), 'FRESH_BOX_INVALID')
    dx = 0.1 * (x2 - x1)
    dy = 0.1 * (y2 - y1)
    xy = (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)), min(im.width, math.ceil(x2 + dx)), min(im.height, math.ceil(y2 + dy)))
    need(xy[2] > xy[0] and xy[3] > xy[1], 'EMPTY_CROP')
    return im.crop(xy)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p, refs, old, prior, e, labs, head, texts, c, co, pa, rr, prev, cfg = load()
    v74.selftest()
    seg.selftest()
    im = Image.new('RGB', (100, 100))
    need(crop(im, [10, 10, 20, 20]).size == (12, 12), 'CROP_TEST')
    cc = {'text': np.eye(8, dtype=np.float32)}
    f = np.array([0.5, 0.495, 0.1, 0, 0, 0, 0, 0], dtype=np.float32)
    r = {'match': {'status': 'MATCH'}, 'pred': {'matched_seg': cat.CATS[1], 'seg_score': 0.9}}
    need(fresh_evidence(f, cc, r)['pred']['guard'] == cat.CATS[1], 'GUARD_TEST')
    r['match']['status'] = 'NO_DETECTION'
    need(fresh_evidence(f, cc, r)['pred']['guard'] == cat.CATS[0], 'FALLBACK_TEST')
    print('V75_SELFTEST_PASS (CPU only)', flush=True)

def timing(rows, k):
    """Implement the timing operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.
        k: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    a = [r[k] for r in rows if r.get(k) is not None]
    return {'n': len(a), 'mean_ms': statistics.mean(a) if a else None, 'p95_ms': sorted(a)[math.ceil(0.95 * len(a)) - 1] if a else None}

def metrics(rows):
    """Implement the metrics operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `report`. See the branches below for exact values."""
    report = {}
    for key, fields in [(f, (f,)) for f in FIELDS] + [('joint_three', tuple(FIELDS))]:
        valid = [r for r in rows if all((r['gt'][f] is not None for f in fields))]
        matched = [r for r in valid if r['fresh'] is not None]
        ok = lambda r, m: all((r[m][f] == r['gt'][f] for f in fields))
        report[key] = {'known_historical': len(valid), 'matched_known': len(matched), 'anchor_correct_all': sum((ok(r, 'anchor') for r in valid)), 'anchor_correct_matched': sum((ok(r, 'anchor') for r in matched)), 'fresh_correct_matched': sum((ok(r, 'fresh') for r in matched)), 'fresh_zero_correct_matched': sum((ok(r, 'fresh_zero') for r in matched)), 'fresh_correct_over_all_historical_proxy': sum((ok(r, 'fresh') for r in matched))}
    return report

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization, .clip_model."""
    need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
    p, refs, old, prior, e, labs, head, texts, c, co, pa, rr, prev, cfg = load()
    sd = H / 'v75_seg' / 'output'
    sf = sd / 'V72_ROWS.json'
    ss = read(sd / 'V72_SUMMARY.json')
    need(ss['status'] == 'LIVE_SEG_HISTORICAL_CLIP_SHADOW_NOT_ACCEPTANCE' and ss['checkpoint_sha256'] == cfg['checkpoint_sha256'] and (ss['reference_sha256'] == fs(H / 'v75_seg/reference/rows.json')) and (ss['image_count'] == 58) and (ss['roi_count'] == 139), 'SEG_REPORT_DRIFT')
    raw = read(sf)
    fresh = {r['id']: r for r in raw}
    need(len(raw) == len(fresh) == 139 and set(fresh) == set(rr), 'SEG_IDS')
    for i, r in fresh.items():
        need(r['source_sha256'] == rr[i]['image_sha256'] and r['gt'] == rr[i]['gt'], 'SEG_IDENTITY:' + i)
        m = r['match']
        need((m['status'] == 'MATCH') == (r['matched_bbox'] is not None), 'SEG_MATCH_DRIFT')
        if m['status'] == 'MATCH':
            need(m['best_iou'] >= seg.MIN_IOU and m['row_gap'] >= seg.GAP and (m['col_gap'] >= seg.GAP) and (seg.iou(rr[i]['bbox'], r['matched_bbox']) >= seg.MIN_IOU) and (r['pred']['matched_seg'] in cat.CATS) and (0 <= r['pred']['seg_score'] <= 1), 'SEG_MATCH_INVALID')
    model = v61.clip_path(a.clip_model or e['model_path'])
    need(all(((model / k).is_file() and fs(model / k) == v for k, v in e['checkpoint_file_sha256'].items())), 'MODEL_DRIFT')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    need(torch.cuda.mem_get_info()[0] >= 3 * 1024 ** 3, 'GPU_FREE_LT_3GIB')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)

    def encode(im):
        """Encode the supplied input using this module’s representation or model.

        Args:
            im: Image input.

        Returns:
            `f`. See the branches below for exact values."""
        with torch.inference_mode():
            v = proc(images=im, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            f = torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=v, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()[0]
        need(f.shape == (512,) and np.isfinite(f).all(), 'FEATURE_INVALID')
        return f

    def predict(roi, r):
        """Obtain a prediction using the supplied inputs and configured model or rules.

        Args:
            roi: Target region of interest.
            r: Input to the operation; see its use in the implementation.

        Returns:
            3-element tuple. See the branches below for exact values."""
        torch.cuda.synchronize()
        t = time.perf_counter()
        f = encode(roi)
        zero, pred = v74.infer(f, labs, head, texts, fresh_evidence(f, c, r), c, co, pa)
        return (zero, pred, (time.perf_counter() - t) * 1000)
    for _ in range(3):
        encode(Image.new('RGB', (224, 224), (125, 125, 125)))
    rows = []
    for q in p:
        i = q['id']
        r = fresh[i]
        a_roi = v61.crop(q, old[i])
        need(v61.sha(a_roi.tobytes()) == prev[i]['roi_rgb_sha256'], 'ANCHOR_ROI_DRIFT')
        zero, anchor, ams = predict(a_roi, r)
        bzero = bpred = bms = bhash = None
        if r['matched_bbox'] is not None:
            src = Path(rr[i]['image_path'])
            need(fs(src) == r['source_sha256'], 'SOURCE_DRIFT')
            with Image.open(src) as im:
                b_roi = crop(im.convert('RGB'), r['matched_bbox'])
            bhash = v61.sha(b_roi.tobytes())
            bzero, bpred, bms = predict(b_roi, r)
        rows.append({'id': i, 'gt': rr[i]['gt'], 'match': r['match'], 'matched_bbox': r['matched_bbox'], 'fresh_seg_label': r['pred']['matched_seg'], 'anchor_zero': zero, 'anchor': anchor, 'anchor_ms': ams, 'fresh_zero': bzero, 'fresh': bpred, 'fresh_ms': bms, 'fresh_roi_rgb_sha256': bhash, 'prior_v74': prev[i]['candidate']})
    report = {'status': 'FRESH_SEG_MATCHED_ROI_SHADOW_NOT_ACCEPTANCE', 'n': len(rows), 'matched': sum((r['fresh'] is not None for r in rows)), 'anchor_v74_match': sum((r['anchor'] == r['prior_v74'] for r in rows)), 'metrics': metrics(rows), 'seg_timing': {'mean_ms': ss['seg_mean_ms'], 'p95_ms': ss['seg_p95_ms']}, 'anchor_timing': timing(rows, 'anchor_ms'), 'fresh_timing': timing(rows, 'fresh_ms'), 'seg_rows_sha256': fs(sf), 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['Separate processes with separate environments; no wall-clock end-to-end latency or online language selection.', 'GT inherited from historical predicted ROIs, fresh crop correspondence is geometric proxy only. Unmatched rows have no fresh prediction.', 'No recall for all new detections, no independent acceptance.']}
    write(O / 'V75_ROWS.json', rows)
    write(O / 'V75_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD32_1125_V75_FRESH_ROI_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in O.glob('*.json'):
            z.write(f, f.name)
        for f in (H / 'v75_seg' / 'output').glob('*.json'):
            z.write(f, 'seg/' + f.name)
        for n in ['v75.py', 'V75_LOCK.json']:
            z.write(H / n, n)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(dest, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['selftest', 'live', 'pack'], required=True)
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    ap.add_argument('--clip-model')
    a = ap.parse_args()
    if a.phase == 'selftest':
        selftest()
    elif a.phase == 'pack':
        pack()
    else:
        O.mkdir(exist_ok=True)
        need(not (O / 'V75_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
        try:
            selftest()
            live(a)
            pack()
        except Exception as ex:
            write(O / 'V75_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
