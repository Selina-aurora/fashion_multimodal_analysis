# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen V76 detections, geometry-only V77 assignment, live CLIP A/B; DEV diagnostic."""
import argparse, csv, collections, json, os, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v75, v74, v77
import v61_shadow as v61
H = Path(__file__).resolve().parent
R = H / 'reference_v78'
O = H / 'output_v78'
need, read, write, fs = (v75.need, v75.read, v75.write, v75.fs)
METHODS = ('baseline', 'global', 'protected')

def setup():
    """Assemble the local inputs and dependencies required by this experiment.

    Returns:
        6-element tuple. See the branches below for exact values."""
    need(all((fs(H / k) == v for k, v in read(H / 'V78_LOCK.json').items())), 'V78_LOCK_DRIFT')
    ctx = v75.load()
    rr = ctx[-3]
    anchors = read(R / 'anchors.json')
    ds = read(R / 'detections.json')
    old = read(R / 'V75_ROWS.json')
    old = {r['id']: r for r in old}
    need(len(anchors) == len(rr) == len(old) == 139 and len(ds) == 58 and (sum((len(d['boxes']) for d in ds)) == 175), 'COUNTS')
    need(set(rr) == set(old) == {r['id'] for r in anchors}, 'IDS')
    grouped = collections.defaultdict(list)
    dd = {d['source_sha256']: d for d in ds}
    for r in anchors:
        i = r['id']
        need(r['image_sha256'] == rr[i]['image_sha256'] and r['bbox'] == rr[i]['bbox'] and (rr[i]['gt'] == old[i]['gt']), 'ANCHOR_DRIFT:' + i)
        grouped[r['image_sha256']].append(r)
    need(set(dd) == set(grouped), 'SOURCES')
    paired = {r['id']: r for r in csv.DictReader((R / 'V77_PAIRED.csv').open(encoding='utf-8-sig'))}
    need(set(paired) == set(rr), 'PAIRED_IDS')
    pred = {}
    times = []
    for k, rs in grouped.items():
        d = dd[k]
        need(len(d['boxes']) == len(d['labels']) == len(d['scores']), 'DET_SHAPE')
        need(all((1 <= x <= 8 for x in d['labels'])) and all((0 <= x <= 1 for x in d['scores'])), 'DET_VALUES')
        t = time.perf_counter()
        out, _, _ = v77.predict(rs, d)
        times.append((time.perf_counter() - t) * 1000)
        for n, r in enumerate(rs):
            i = r['id']
            p = {m: out[m][n] for m in METHODS}
            need(all((p[m] == int(paired[i][m + '_index']) for m in METHODS)), 'V77_REPLAY:' + i)
            b = p['baseline']
            need((b >= 0) == (old[i]['fresh'] is not None), 'V75_MATCH_DRIFT:' + i)
            if b >= 0:
                need(d['boxes'][b] == old[i]['matched_bbox'] and all((p[m] == b for m in METHODS)), 'BASELINE_DRIFT:' + i)
            for j in p.values():
                need(j < 0 or (j < len(d['boxes']) and v77.iou(r['bbox'], d['boxes'][j]) >= 0.7), 'IOU_GATE:' + i)
            pred[i] = p
    need([sum((p[m] >= 0 for p in pred.values())) for m in METHODS] == [83, 114, 113], 'MATCH_COUNTS')
    need(v75.metrics(list(old.values())) == read(R / 'V75_SUMMARY.json')['metrics'], 'V75_METRICS')
    return (ctx, dd, grouped, pred, old, times)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v75.selftest()
    ctx, dd, grouped, pred, old, t = setup()
    print('V78_SELFTEST_PASS 58 sources / 139 anchors / 175 detections; matched 83/114/113; CPU only', flush=True)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization, .clip_model."""
    need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
    ctx, dd, grouped, pred, old, times = setup()
    p, refs, prev_old, prior, e, labs, head, texts, c, co, pa, rr, prev, cfg = ctx
    model = v61.clip_path(a.clip_model or e['model_path'])
    need(all(((model / k).is_file() and fs(model / k) == h for k, h in e['checkpoint_file_sha256'].items())), 'MODEL_DRIFT')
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
    for _ in range(3):
        encode(Image.new('RGB', (224, 224), (125, 125, 125)))
    rows = []
    encodes = []
    replay = []
    for key, rs in grouped.items():
        d = dd[key]
        paths = {rr[r['id']]['image_path'] for r in rs}
        need(len(paths) == 1, 'SOURCE_PATH_AMBIGUITY')
        src = Path(next(iter(paths)))
        need(fs(src) == key, 'SOURCE_DRIFT:' + str(src))
        with Image.open(src) as im:
            im = im.convert('RGB')
        need(list(im.size) == d['image_size'], 'IMAGE_SIZE_DRIFT')
        cache = {}
        for r in rs:
            i = r['id']
            result = {'id': i, 'gt': rr[i]['gt'], 'source_sha256': key, 'anchor': old[i]['anchor'], 'methods': {}}
            for m, j in pred[i].items():
                if j < 0:
                    result['methods'][m] = None
                    continue
                if j not in cache:
                    roi = v75.crop(im, d['boxes'][j])
                    sha = v61.sha(roi.tobytes())
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    f = encode(roi)
                    evidence = {'match': {'status': 'MATCH'}, 'pred': {'matched_seg': v75.seg.CATS[d['labels'][j] - 1], 'seg_score': d['scores'][j]}}
                    zero, pr = v74.infer(f, labs, head, texts, v75.fresh_evidence(f, c, evidence), c, co, pa)
                    elapsed = (time.perf_counter() - t) * 1000
                    encodes.append(elapsed)
                    cache[j] = {'index': j, 'bbox': d['boxes'][j], 'roi_rgb_sha256': sha, 'zero': zero, 'pred': pr, 'inference_ms': elapsed, 'seg_label': evidence['pred']['matched_seg'], 'seg_score': d['scores'][j]}
                result['methods'][m] = cache[j]
            b = result['methods']['baseline']
            if b is not None:
                need(b['roi_rgb_sha256'] == old[i]['fresh_roi_rgb_sha256'], 'ROI_DRIFT:' + i)
                replay.append({'id': i, 'candidate_equal': b['pred'] == old[i]['fresh'], 'zero_equal': b['zero'] == old[i]['fresh_zero']})
            rows.append(result)
    need(len(rows) == 139 and len(replay) == 83, 'LIVE_COUNT')

    def scores(m):
        """Implement the scores operation in this experiment.

        Args:
            m: Failure message or metric input, as used below.

        Returns:
            result of v75.metrics. See the branches below for exact values."""
        out = []
        for r in rows:
            x = r['methods'][m]
            out.append({'gt': r['gt'], 'anchor': r['anchor'], 'fresh': x['pred'] if x else None, 'fresh_zero': x['zero'] if x else None})
        return v75.metrics(out)
    metrics = {m: scores(m) for m in METHODS}

    def subset(m):
        """Implement the subset operation in this experiment.

        Args:
            m: Failure message or metric input, as used below.

        Returns:
            `result`. See the branches below for exact values."""
        result = {}
        new = [r for r in rows if r['methods']['baseline'] is None and r['methods'][m] is not None]
        for k, fields in [(f, (f,)) for f in v75.FIELDS] + [('joint_three', tuple(v75.FIELDS))]:
            known = [r for r in new if all((r['gt'][f] is not None for f in fields))]
            result[k] = {'known': len(known), 'correct': sum((all((r['methods'][m]['pred'][f] == r['gt'][f] for f in fields)) for r in known))}
        return result
    timing = lambda a: v75.timing([{'ms': v} for v in a], 'ms')
    report = {'status': 'FROZEN_DETECTION_LIVE_ATTRIBUTE_AB_NOT_ACCEPTANCE', 'matched': {m: sum((r['methods'][m] is not None for r in rows)) for m in METHODS}, 'baseline_candidate_replay': sum((x['candidate_equal'] for x in replay)), 'baseline_zero_replay': sum((x['zero_equal'] for x in replay)), 'baseline_metric_replay': metrics['baseline'] == read(R / 'V75_SUMMARY.json')['metrics'], 'metrics': metrics, 'newly_matched_metrics': {m: subset(m) for m in METHODS[1:]}, 'global_and_protected_distinct_encodes': len(encodes), 'unique_detection_roi_timing': timing(encodes), 'all_assignment_strategies_cpu_timing_per_image': timing(times), 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['Frozen V76 detection boxes, not live segmentation. Geometry matches historical predicted ROI rather than independent GT boxes.', 'V77 AI review is not independently human-certified; no review labels used in assignment or inference.', 'A/B shares cached ROI predictions for identical detection indices; timing excludes decode/crop, segmentation, HTTP and language selection.', 'Protected may reuse a detection across duplicate anchors. Coverage is not physical-instance accuracy.']}
    write(O / 'V78_ROWS.json', rows)
    write(O / 'V78_REPLAY.json', replay)
    write(O / 'V78_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD32_1125_V78_BINDING_AB_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in O.glob('*.json'):
            z.write(f, f.name)
        for n in ['v78.py', 'V78_LOCK.json']:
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
        need(not (O / 'V78_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
        try:
            selftest()
            live(a)
            pack()
        except Exception as ex:
            write(O / 'V78_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
