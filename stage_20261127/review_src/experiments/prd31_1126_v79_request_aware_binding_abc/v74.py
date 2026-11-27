# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen development A/B, not promotion or acceptance; no holdout access."""
import argparse, collections, hashlib, json, math, statistics, sys, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
O = H / 'output'
SPLITS = ('new_dev', 'legacy_dev')
ARMS = ('A', 'B', 'C')
CATS = ['top', 'pants', 'skirt', 'outerwear', 'dress', 'shoe', 'bag', 'accessory']

def need(x, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(m)

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of hashlib.file_digest(f, 'sha256').hexdigest. See the branches below for exact values."""
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(p, x):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below.
        x: Input to the operation; see its use in the implementation."""
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def key(r):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['image_sha256'], ['instance'], ['category'].

    Returns:
        3-element tuple. See the branches below for exact values."""
    return (r['image_sha256'], r['instance'], r['category'])

def keyed(rr):
    """Implement the keyed operation in this experiment.

    Args:
        rr: Evaluation or output records.

    Returns:
        `d`. See the branches below for exact values."""
    d = {key(x): x for x in rr}
    need(len(d) == len(rr), 'DUPLICATE_TARGET')
    return d

def compare(a, b):
    """Compare the designated arms under this experiment’s fixed comparison rules.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of dict. See the branches below for exact values."""
    aa = keyed(a)
    bb = keyed(b)
    need(set(aa) == set(bb), 'PAIRED_IDS')
    return dict(fixes=sum((not aa[k]['correct'] and bb[k]['correct'] for k in aa)), regressions=sum((aa[k]['correct'] and (not bb[k]['correct']) for k in aa)))

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    for n, v in read(H / 'LOCK.json').items():
        need(sha(H / n) == v, 'LOCK_DRIFT:' + n)
    s = read(H / 'V56_SUMMARY.json')
    r = read(H / 'V56_PAIRED.json')
    need(len(r) == len({x['case_id'] for x in r}) == 47 and s['baseline_reproduced'] and (s['holdout_reads'] == 0), 'V56_SCOPE')
    for m in ('A', 'B'):
        aa = [x['arms'][m] for x in r]
        need(sum((x['correct'] for x in aa)) == s['arms'][m]['correct'] and sum((x['accepted'] and (not x['correct']) for x in aa)) == s['arms'][m]['wrong_accept'], 'V56_COUNTS')
    need([s['arms'][m]['correct'] for m in ('A', 'B')] == [35, 42] and s['arms']['B']['wrong_accept'] == 1, 'V56_REF')
    t = read(H / 'V55_SUMMARY.json')['settings']
    need(t['A'] == {'external_score': 0.4, 'roi_score': 0.05, 'roi_nms': 0.5} and t['B'] == {'external_score': 0.1, 'roi_score': 0.05, 'roi_nms': 0.5}, 'FILTER_DRIFT')
    base = read(H / 'V73_BASELINE.json')
    need([(len(base[k]['records']), sum((x['correct'] for x in base[k]['records']))) for k in SPLITS] == [(334, 245), (88, 62)], 'BASELINE_REF')
    for k in SPLITS:
        keyed(base[k]['records'])
    a = [dict(image_sha256='x', instance='1', category='bag', correct=False)]
    b = [dict(a[0], correct=True)]
    need(compare(a, b) == {'fixes': 1, 'regressions': 0} and compare(b, a) == {'fixes': 0, 'regressions': 1}, 'PAIR_TEST')
    print('V74_SELFTEST_PASS: locked references and paired metrics')

def fixtures(ws):
    """Implement the fixtures operation in this experiment.

    Args:
        ws: Input to the operation; see its use in the implementation.

    Returns:
        4-element tuple. See the branches below for exact values."""
    src = ws / 'PRD31_1125_V71_SEG_EXPANSION_GATE'
    for n, v in read(H / 'SOURCE_LOCK.json').items():
        need(sha(src / n) == v, 'SOURCE_DRIFT:' + n)
    p = read(src / 'reference/V64_PLAN.json')
    base = read(H / 'V73_BASELINE.json')
    out = {k: p[k] for k in SPLITS}
    del p
    need([(len(out[k]), sum((len(r['targets']) for r in out[k]))) for k in SPLITS] == [(200, 334), (32, 88)], 'DEV_COUNT')
    checked = {}
    images = set()
    for k in SPLITS:
        rs = out[k]
        need(all((r['split'] == ('dev' if k == 'new_dev' else 'legacy_dev') for r in rs)), 'SPLIT_DRIFT')
        need({(r['image_sha256'], t['id'], t['cat']) for r in rs for t in r['targets']} == set(keyed(base[k]['records'])), 'DEV_TARGET_DRIFT')
        for r in rs:
            need(r['image_sha256'] not in images, 'DUP_IMAGE')
            images.add(r['image_sha256'])
            need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT')
            p = r['annotation']
            v = r['annotation_sha256']
            need(checked.get(p, v) == v, 'ANN_REF_DRIFT')
            if p not in checked:
                need(sha(p) == v, 'ANNOTATION_DRIFT')
                checked[p] = v
    cfg = read(H / 'seg_config.json')
    need(sha(cfg['checkpoint']) == cfg['checkpoint_sha256'], 'CHECKPOINT_DRIFT')
    need(sha(Path(cfg['source_dir']) / 'common_v9.py') == cfg['factory']['common_v9_sha256'], 'FACTORY_DRIFT')
    print('V74_PREFLIGHT_PASS: 232 DEV images, 422 targets, model and source hashes', flush=True)
    return (src, out, cfg, base)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace."""
    src, dev, cfg, base = fixtures(Path(a.workspace))
    sys.path.insert(0, str(src))
    import v64 as b
    need(sha(b.__file__) == read(H / 'SOURCE_LOCK.json')['v64.py'], 'EVALUATOR_DRIFT')
    import torch, torchvision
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
    settings = read(H / 'V55_SUMMARY.json')['settings']
    settings['C'] = {'external_score': 0.25, 'roi_score': 0.05, 'roi_nms': 0.5}
    results = {}
    counts = {}
    with torch.inference_mode():
        for k in SPLITS:
            results[k] = {}
            counts[k] = {}
            for arm in ARMS:
                calls = []
                cut = settings[arm]['external_score']

                def predict(im, model, device, score, mask):
                    """Obtain a prediction using the supplied inputs and configured model or rules.

                    Args:
                        im: Image input.
                        model: Model object or model identifier used by the current operation.
                        device: Selected runtime device.
                        score: Input to the operation; see its use in the implementation.
                        mask: Input to the operation; see its use in the implementation.

                    Returns:
                        `z`. See the branches below for exact values."""
                    need(score == 0.4 and mask == 0.5, 'EVAL_CONFIG')
                    z = predict_timed(im, model, device, cut, mask)
                    calls.append(len(z[0]))
                    return z
                q = b.evaluate(m, dev[k], torch, predict)
                need(len(calls) == len(dev[k]) + 10, 'CALL_COUNT')
                results[k][arm] = q
                counts[k][arm] = calls[10:]
                need(len(q['records']) == len(base[k]['records']), 'RECORD_COUNT')
                if arm == 'A':
                    old = keyed(base[k]['records'])
                    new = keyed(q['records'])
                    need(set(old) == set(new), 'BASELINE_ID')
                    need(all((old[t]['correct'] == new[t]['correct'] and old[t]['localized'] == new[t]['localized'] for t in old)), 'BASELINE_REPRODUCTION_DRIFT:' + k)
                print('V74', k, arm, q['overall'], flush=True)
    summary = {}
    pairs = []
    for k in SPLITS:
        aa = results[k]['A']
        bb = results[k]['B']
        pair = compare(aa['records'], bb['records'])
        summary[k] = {}
        for arm in ARMS:
            q = results[k][arm]
            c = counts[k][arm]
            matched = sum((r['localized'] for r in q['records']))
            summary[k][arm] = dict(overall=q['overall'], per_class=q['per_class'], mean_ms=q['mean_ms'], p95_ms=q['p95_ms'], candidates_total=sum(c), candidates_mean=statistics.mean(c), unmatched_predictions=sum(c) - matched)
        cc = results[k]['C']
        summary[k]['paired_B_vs_A'] = pair
        summary[k]['paired_C_vs_A'] = compare(aa['records'], cc['records'])
        summary[k]['paired_C_vs_B'] = compare(bb['records'], cc['records'])
        aa = keyed(aa['records'])
        bb = keyed(bb['records'])
        cc = keyed(cc['records'])
        pairs.extend((dict(split=k, A=aa[t], B=bb[t], C=cc[t]) for t in aa))
    mid_gate = {k: {'no_new_regressions_vs_low_threshold': summary[k]['paired_C_vs_B']['regressions'] == 0, 'candidate_count_reduced_at_least_15pct': summary[k]['C']['candidates_total'] <= 0.85 * summary[k]['B']['candidates_total']} for k in SPLITS}
    write(O / 'V74_PAIRED.json', pairs)
    write(O / 'V74_SUMMARY.json', dict(midpoint_screen=mid_gate, status='BROAD_DEV_MIDPOINT_ABC_NOT_ACCEPTANCE', images=232, targets=422, model_calls_scored=696, warmup_calls=60, holdout_reads=0, production_promotion=False, settings={k: settings[k] for k in ARMS}, splits=summary, combined={arm: {'correct': sum((x[arm]['correct'] for x in pairs)), 'localized': sum((x[arm]['localized'] for x in pairs)), 'mask_iou_all': statistics.mean((x[arm]['mask_iou'] for x in pairs)), 'fixes_vs_A': sum((not x['A']['correct'] and x[arm]['correct'] for x in pairs)), 'regressions_vs_A': sum((x['A']['correct'] and (not x[arm]['correct']) for x in pairs))} for arm in ARMS}, limitations=['Historical development data only; not independent holdout.', 'Unmatched predictions are diagnostic, not confirmed false positives; annotated category coverage varies.', 'No language model calls, no binding or attribute accuracy, no promotion.', 'Fixed order timing not a controlled performance A/B.']))
    print((O / 'V74_SUMMARY.json').read_text())

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    p = H.parent / (H.name + '_RESULTS.zip')
    with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in ('V74_SUMMARY.json', 'V74_PAIRED.json', 'V74_BLOCKER.json'):
            if (O / n).exists():
                z.write(O / n, n)
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None, 'CRC')
    latest = Path('/workspace/00_PRD_LATEST/by_name')
    if Path('/workspace').is_dir():
        import shutil
        latest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, latest / p.name)
    print(p)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['selftest', 'preflight', 'live'], required=True)
    ap.add_argument('--workspace', default='/workspace')
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    a = ap.parse_args()
    selftest()
    if a.phase == 'preflight':
        fixtures(Path(a.workspace))
    if a.phase == 'live':
        need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
        O.mkdir(exist_ok=True)
        need(not (O / 'V74_SUMMARY.json').exists(), 'PRESERVE_RESULTS')
        (O / 'V74_BLOCKER.json').unlink(missing_ok=True)
        try:
            live(a)
            pack()
        except Exception as e:
            write(O / 'V74_BLOCKER.json', dict(error_type=type(e).__name__, error=str(e)))
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L66: Original evaluator score-ordered one-to-one, class-agnostic assignment; category checked afterward.
