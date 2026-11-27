# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen language DEV47, fresh segmentation and binding only; no promotion."""
import argparse, collections, json, math, sys, shutil, zipfile, time
from pathlib import Path
import v77
H = Path(__file__).resolve().parent
O = H / 'output'
need = v77.need
sha = v77.sha
read = v77.read
write = v77.write
CATS = v77.CATS
ARMS = ('A', 'B', 'C')

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of v77.box_iou. See the branches below for exact values."""
    return v77.box_iou(a, b)

def select(r, e, d):
    """Implement the select operation in this experiment.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['category'].
        e: Input to the operation; see its use in the implementation. Accesses: ['parser_status'], ['bbox_original'].
        d: Input to the operation; see its use in the implementation.

    Returns:
        result of dict. See the branches below for exact values."""
    if e['parser_status'] != 'BOX_VALID':
        return dict(status='NO_LANGUAGE_BOX', box=None, label=None, score=None)
    b, l, s, m, ms = d
    ix = sorted([(iou(e['bbox_original'], x), i) for i, x in enumerate(b) if CATS[int(l[i]) - 1] == r['category']], key=lambda x: (-x[0], x[1]))
    if not ix:
        return dict(status='NO_REQUEST_CATEGORY', box=None, label=None, score=None)
    best, j = ix[0]
    second = ix[1][0] if len(ix) > 1 else 0.0
    status = 'MATCH' if best >= 0.5 and best - second >= 0.05 else 'LOW_IOU' if best < 0.5 else 'AMBIGUOUS'
    return dict(status=status, box=list(map(float, b[j])) if status == 'MATCH' else None, label=CATS[int(l[j]) - 1] if status == 'MATCH' else None, score=float(s[j]) if status == 'MATCH' else None, best_iou=best, second_iou=second)

def route(r, e, high, low, filtered, arm):
    """Choose a candidate or route using the current target-binding rules.

    Args:
        r: Input to the operation; see its use in the implementation.
        e: Input to the operation; see its use in the implementation.
        high: Input to the operation; see its use in the implementation.
        low: Input to the operation; see its use in the implementation.
        filtered: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.

    Returns:
        result of dict. See the branches below for exact values."""
    a = select(r, e, high)
    d = high
    tier = 'high'
    if arm == 'C':
        d = filtered
        tier = 'filtered_all'
    elif a['status'] == 'NO_REQUEST_CATEGORY':
        d = low if arm == 'A' else filtered
        tier = 'low' if arm == 'A' else 'filtered_fallback'
    return dict(tier=tier, candidates=len(d[0]), **select(r, e, d))

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    for n, h in read(H / 'V78_LOCK.json').items():
        need(sha(H / n) == h, 'LOCK_DRIFT:' + n)
    v77.selftest()
    p = read(H / 'V77_PAIRED.json')
    s = read(H / 'V77_SUMMARY.json')
    need(len(p) == 422 and all((x['A'] == x['B'] == x['C'] for x in p)) and s['screen']['C']['dev_screen_pass'] and (s['combined']['C']['candidates_total'] == 1572), 'V77_SCOPE')
    old = read(H / 'V59_PAIRED.json')
    need(len(old) == 47 and sum((x['correct'] for x in old)) == 42 and (sum((x['accepted'] for x in old)) == 43) and (read(H / 'V59_SUMMARY.json')['holdout_reads'] == 0), 'V59_SCOPE')
    r = {'category': 'top'}
    e = {'parser_status': 'BOX_VALID', 'bbox_original': [0, 0, 10, 10]}
    z = ([], [], [], [], 0)
    g = ([[0, 0, 10, 10]], [1], [0.3], [None], 0)
    need(route(r, e, z, g, z, 'A')['status'] == 'MATCH' and route(r, e, z, g, z, 'B')['status'] == 'NO_REQUEST_CATEGORY' and (route(r, e, g, g, z, 'B')['status'] == 'MATCH') and (route(r, e, g, g, z, 'C')['status'] == 'NO_REQUEST_CATEGORY'), 'ROUTE_TEST')
    print('V78_SELFTEST_PASS', flush=True)

def preflight(ws):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        ws: Input to the operation; see its use in the implementation.

    Returns:
        5-element tuple. See the branches below for exact values."""
    br = ws / 'PRD32_1125_V86_LANGUAGE_ATTRIBUTE_BRIDGE'
    need(sha(br / 'v86.py') == '34550276f7bb2213b983d0aea6bba10aefaa9043c4e374ea7d272fe65f0c236f', 'V86_CODE_DRIFT')
    sys.path.insert(0, str(br))
    import v86
    v86.selftest()
    rows, _, _ = v86.refs()
    cfg = read(br / 'reference/seg_config.json')
    need(cfg == read(H / 'seg_config.json'), 'SEG_CONFIG_DRIFT')
    need(sha(cfg['checkpoint']) == cfg['checkpoint_sha256'] and sha(Path(cfg['source_dir']) / 'common_v9.py') == cfg['factory']['common_v9_sha256'], 'MODEL_DRIFT')
    ep = ws / 'PRD32_1125_V89_2_BOUNDED_LANGUAGE/output/V89_2_LOCAL_EVENTS.json'
    need(sha(ep) == read(H / 'V90_SUMMARY.json')['source_event_sha256'], 'LANGUAGE_EVENT_DRIFT')
    ee = read(ep)
    ev = {x['case_id']: x for x in ee}
    need(len(ee) == len(ev) == 47 and set(ev) == {x['case_id'] for x in rows} == {x['case_id'] for x in read(H / 'V59_PAIRED.json')}, 'IDS')
    for r in rows:
        e = ev[r['case_id']]
        need(e['image_sha256'] == r['image_sha256'] and e['parser_status'] == 'BOX_VALID' and v86.boxok(e['bbox_original'], r['width'], r['height']), 'LANGUAGE_BOX')
        v86.get_image(r)
    print('V78_PREFLIGHT_PASS: DEV47 image, frozen language, model hashes', flush=True)
    return (v86, br, rows, ev, cfg)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace."""
    v86, br, rows, ev, cfg = preflight(Path(a.workspace))
    import torch, torchvision
    from PIL import Image
    need(torch.cuda.is_available() and torch.__version__ == cfg['torch'] and (torchvision.__version__ == cfg['torchvision']), 'SEG_ENV_DRIFT')
    need(torch.cuda.mem_get_info()[0] >= 4 * 1024 ** 3, 'GPU_FREE_LT_4GIB')
    sys.path.insert(0, cfg['source_dir'])
    import common_v9 as cv
    need(sha(cv.__file__) == cfg['factory']['common_v9_sha256'] and cv.MODEL_FACTORY_SHA == cfg['factory']['source_factory_sha256'], 'FACTORY_DRIFT')
    cv.check_v5()
    sys.path.insert(0, str(cv.SRC))
    from fashion_multimodal_analysis.segmentation.modeling import build_evaluation_model
    from fashion_multimodal_analysis.evaluation.runtime import predict_timed
    from fashion_multimodal_analysis.common.schema import ID_TO_CLASS
    need({int(k): v for k, v in ID_TO_CLASS.items()} == {i + 1: c for i, c in enumerate(CATS)}, 'CLASS_MAP_DRIFT')
    cp = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    need([int(cp['args']['min_size']), int(cp['args']['max_size'])] == cfg['geometry'], 'GEOMETRY_DRIFT')
    m = build_evaluation_model(*cfg['geometry'])
    m.load_state_dict(cp['model_state_dict'], strict=True)
    del cp
    m = m.cuda().eval()
    rh = m.roi_heads
    need(abs(float(rh.score_thresh) - 0.05) < 1e-09 and abs(float(rh.nms_thresh) - 0.5) < 1e-09, 'ROI_SETTINGS_DRIFT')
    device = torch.device('cuda')
    cache = {}
    pred = []

    def detect(im, cut):
        """Implement the detect operation in this experiment.

        Args:
            im: Image input. Accesses: .size.
            cut: Input to the operation; see its use in the implementation.

        Returns:
            `z`. See the branches below for exact values."""
        z = predict_timed(im, m, device, cut, 0.5)
        b, l, s, mask, ms = z
        need(len(b) == len(l) == len(s) == len(mask) and all((v86.boxok(list(map(float, x)), *im.size) for x in b)) and all((1 <= int(x) <= 8 for x in l)) and all((math.isfinite(float(x)) and cut - 1e-06 <= float(x) <= 1 for x in s)), 'DETECTION_INVALID')
        return z
    with torch.inference_mode():
        for _ in range(10):
            predict_timed(Image.new('RGB', (640, 640)), m, device, 0.4, 0.5)
        for r in rows:
            k = r['case_id']
            ik = r['image_sha256']
            e = ev[k]
            if ik not in cache:
                im = v86.get_image(r)
                hi = detect(im, 0.4)
                lo = detect(im, 0.1)
                t = time.perf_counter()
                f, removed = v77.subset(lo, 'C')
                post_ms = (time.perf_counter() - t) * 1000
                cache[ik] = (tuple(((list(z[0]), list(z[1]), list(z[2]), [], float(z[4])) for z in (hi, lo, f))), len(removed), post_ms)
            (hi, lo, f), removed_n, post_ms = cache[ik]
            pred.append(dict(case_id=k, image_sha256=ik, raw_low_candidates=len(lo[0]), filtered_candidates=len(f[0]), removed=removed_n, postfilter_ms=post_ms, arms={arm: route(r, e, hi, lo, f, arm) for arm in ARMS}))
            print('V78', len(pred), '/47', *[pred[-1]['arms'][x]['status'] for x in ARMS], flush=True)
    write(O / 'V78_PREDICTIONS.json', pred)
    gt = {x['case_id']: x for x in read(br / 'reference/V36_GT_NOT_MODEL_INPUT.json')['rows'] if x['status'] == 'TARGET_VISIBLE'}
    old = {x['case_id']: x for x in read(H / 'V59_PAIRED.json')}
    need(set(gt) == set(old) == {x['case_id'] for x in pred}, 'GT_SCOPE')
    pairs = []
    for p in pred:
        g = gt[p['case_id']]
        need(g['image_sha256'] == p['image_sha256'], 'GT_ID')
        v = {}
        for arm in ARMS:
            q = p['arms'][arm]
            j = iou(q['box'], g['bbox']) if q['box'] is not None else 0.0
            ok = q['label'] == g['category'] and j >= 0.5
            v[arm] = dict(**q, accepted=q['box'] is not None, correct=ok, gt_iou=j)
        pairs.append(dict(case_id=p['case_id'], arms=v, baseline_historical_correct=old[p['case_id']]['correct'], baseline_historical_status=old[p['case_id']]['status']))
    write(O / 'V78_PAIRED.json', pairs)
    summary = {}
    for arm in ARMS:
        aa = [x['arms'][arm] for x in pairs]
        summary[arm] = dict(correct=sum((x['correct'] for x in aa)), accepted=sum((x['accepted'] for x in aa)), wrong_accept=sum((x['accepted'] and (not x['correct']) for x in aa)), candidates=sum((x['candidates'] for x in aa)), status=dict(collections.Counter((x['status'] for x in aa))), fixes=sum((not p['arms']['A']['correct'] and p['arms'][arm]['correct'] for p in pairs)), regressions=sum((p['arms']['A']['correct'] and (not p['arms'][arm]['correct']) for p in pairs)), changed_selected_box=sum((p['arms']['A']['box'] != p['arms'][arm]['box'] for p in pairs)))
    repro = all((p['arms']['A']['correct'] == p['baseline_historical_correct'] and p['arms']['A']['status'] == p['baseline_historical_status'] for p in pairs))
    gate = {x: repro and summary[x]['regressions'] == 0 and (summary[x]['wrong_accept'] <= summary['A']['wrong_accept']) and (summary[x]['candidates'] < summary['A']['candidates']) for x in ('B', 'C')}
    write(O / 'V78_SUMMARY.json', dict(status='DEV47_FROZEN_LANGUAGE_BINDING_AB_NOT_ACCEPTANCE', cases=47, unique_images=len(cache), seg_calls=2 * len(cache), warmup_calls=10, new_qwen_calls=0, attribute_calls=0, holdout_reads=0, production_promotion=False, historical_baseline_reproduced=repro, arms=summary, screen=gate, limitations=['Frozen explicit request categories and language boxes; binding only, no new language or attributes.', 'Candidate counts summed per request at selected tier, not distinct images or false positives.', 'Two raw calls per unique image shared across arms; no full-chain latency comparison.', 'C changes routing, B modifies fallback only. Development tuning; independent blind holdout needed.']))
    print((O / 'V78_SUMMARY.json').read_text(), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    p = H.parent / (H.name + '_RESULTS.zip')
    with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in O.glob('V78_*.json'):
            z.write(f, f.name)
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None, 'CRC')
    latest = Path('/workspace/00_PRD_LATEST/by_name')
    if Path('/workspace').is_dir():
        latest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, latest / p.name)
    print(p, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'preflight', 'live'], required=True)
    p.add_argument('--workspace', default='/workspace')
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    a = p.parse_args()
    selftest()
    if a.phase == 'preflight':
        preflight(Path(a.workspace))
    if a.phase == 'live':
        need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
        O.mkdir(exist_ok=True)
        need(not (O / 'V78_PREDICTIONS.json').exists() and (not (O / 'V78_SUMMARY.json').exists()), 'PRESERVE_RESULTS')
        (O / 'V78_BLOCKER.json').unlink(missing_ok=True)
        try:
            live(a)
            pack()
        except Exception as e:
            write(O / 'V78_BLOCKER.json', dict(error_type=type(e).__name__, error=str(e)))
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L51: Strip masks after filtering: binding needs only boxes, labels, scores.
# Original L55: Evaluation GT is accessed only after the prediction artifact has been persisted.
