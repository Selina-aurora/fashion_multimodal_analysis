# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Cross-class box and mask duplicate screening, development-only; no training or promotion."""
import argparse, collections, hashlib, json, math, statistics, sys, zipfile, shutil
from pathlib import Path
import v74 as ref
import v76 as prev
import numpy as np
H = Path(__file__).resolve().parent
O = H / 'output'
ARMS = ('A', 'B', 'C')
SPLITS = ref.SPLITS
CATS = ref.CATS
need = ref.need
read = ref.read
sha = ref.sha
write = ref.write
keyed = ref.keyed
compare = ref.compare
POLICY = {'A': None, 'B': {'box_iou': 0.9, 'mask_iou': 0.95, 'margin': 0.15}, 'C': {'box_iou': 0.8, 'mask_iou': 0.85, 'margin': 0.15}}

def box_iou(a, b):
    """Compute box intersection-over-union for the supplied coordinates.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: [2], [0], [3], [1].
        b: Second operand or bounding-box input, as used below. Accesses: [2], [0], [3], [1].

    Returns:
        computed result. See the branches below for exact values."""
    a, b = (list(map(float, a)), list(map(float, b)))
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0

def mask_iou(a, b):
    """Compute mask intersection-over-union under the module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .shape.
        b: Second operand or bounding-box input, as used below. Accesses: .shape.

    Returns:
        computed result. See the branches below for exact values."""
    a = np.asarray(a) > 0
    b = np.asarray(b) > 0
    need(a.shape == b.shape, 'MASK_SHAPE_DRIFT')
    u = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / u if u else 0.0

def subset(z, arm):
    """Implement the subset operation in this experiment.

    Args:
        z: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.

    Returns:
        2-element tuple. See the branches below for exact values."""
    boxes, labels, scores, masks, ms = prev.subset(z, 'B')
    cfg = POLICY[arm]
    removed = []
    if cfg is None:
        return ((boxes, labels, scores, masks, ms), removed)
    keep = []
    for i in sorted(range(len(scores)), key=lambda j: (-float(scores[j]), j)):
        for j in keep:
            if int(labels[i]) == int(labels[j]) or float(scores[j]) - float(scores[i]) + 1e-09 < cfg['margin']:
                continue
            bi = box_iou(boxes[i], boxes[j])
            if bi < cfg['box_iou']:
                continue
            mi = mask_iou(masks[i], masks[j])
            if mi >= cfg['mask_iou']:
                removed.append(dict(removed_class=CATS[int(labels[i]) - 1], kept_class=CATS[int(labels[j]) - 1], removed_score=float(scores[i]), kept_score=float(scores[j]), box_iou=bi, mask_iou=mi))
                break
        else:
            keep.append(i)
    keep.sort()
    return (([boxes[i] for i in keep], [labels[i] for i in keep], [scores[i] for i in keep], [masks[i] for i in keep], ms), removed)

def hist():
    """Implement the hist operation in this experiment.

    Returns:
        2-element tuple. See the branches below for exact values."""
    p = read(H / 'V76_PAIRED.json')
    s = read(H / 'V76_SUMMARY.json')
    need(len(p) == 422 and s['holdout_reads'] == 0 and s['screen']['B']['quality_gate'], 'REF_SCOPE')
    out = {k: keyed([r['B'] for r in p if r['split'] == k]) for k in SPLITS}
    need(s['combined']['B']['candidates_total'] == 1716 and s['original_low_threshold_candidates'] == 2014, 'HISTORICAL_COUNTS')
    need([len(out[k]) for k in SPLITS] == [334, 88] and sum((r['correct'] for k in SPLITS for r in out[k].values())) == 324, 'REF_COUNTS')
    return (out, s)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    prev.selftest()
    for n, h in read(H / 'V77_LOCK.json').items():
        need(sha(H / n) == h, 'V77_LOCK_DRIFT:' + n)
    hist()
    m = np.ones((4, 4))
    dis = np.zeros((4, 4))
    dis[0, 0] = 1
    z = ([[0, 0, 4, 4]] * 5, [1, 2, 1, 3, 6], [0.95, 0.7, 0.85, 0.9, 0.6], [m, m, m, m, dis], 10.0)
    need(len(subset(z, 'A')[0][0]) == 5, 'BASE_TEST')
    v, r = subset(z, 'B')
    need(len(v[0]) == 4 and len(r) == 1 and (r[0]['removed_class'] == 'pants'), 'DEDUP_TEST')
    need(len(subset(([], [], [], [], 0.0), 'C')[0][0]) == 0, 'EMPTY_TEST')
    need(box_iou([0, 0, 4, 4], [4, 4, 8, 8]) == 0 and mask_iou(m, dis) == 0.0625, 'IOU_TEST')
    print('V77_SELFTEST_PASS: historical baseline, cross-class suppression, same-class retention, margin, disjoint masks, empty cases')

def fixtures(ws):
    """Implement the fixtures operation in this experiment.

    Args:
        ws: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    s, dev, cfg, base = ref.fixtures(ws)
    history, _ = hist()
    for k in SPLITS:
        need(set(keyed(base[k]['records'])) == set(history[k]), 'V77_SCOPE_DRIFT')
    print('V77_PREFLIGHT_PASS: 232 DEV images / 422 targets', flush=True)
    return (s, dev, cfg)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace."""
    src, dev, cfg = fixtures(Path(a.workspace))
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
    old, hs = hist()
    summary = {}
    pairs = []
    gates = {}
    with torch.inference_mode():
        for k in SPLITS:
            summary[k] = {}
            maps = {}
            for arm in ARMS:
                calls = []
                removed_calls = []

                def predict(im, model, device, score, mask):
                    """Obtain a prediction using the supplied inputs and configured model or rules.

                    Args:
                        im: Image input.
                        model: Model object or model identifier used by the current operation.
                        device: Selected runtime device.
                        score: Input to the operation; see its use in the implementation.
                        mask: Input to the operation; see its use in the implementation.

                    Returns:
                        `v`. See the branches below for exact values."""
                    need(score == 0.4 and mask == 0.5, 'EVAL_CONFIG')
                    z = predict_timed(im, model, device, 0.1, mask)
                    v, removed = subset(z, arm)
                    calls.append(collections.Counter((CATS[int(l) - 1] for l in v[1])))
                    removed_calls.append(removed)
                    return v
                q = b.evaluate(m, dev[k], torch, predict)
                need(len(calls) == len(dev[k]) + 10, 'CALL_COUNT')
                cnt = collections.Counter()
                for c in calls[10:]:
                    cnt.update(c)
                maps[arm] = keyed(q['records'])
                need(set(maps[arm]) == set(old[k]), 'TARGET_DRIFT')
                summary[k][arm] = dict(overall=q['overall'], per_class=q['per_class'], candidates_total=sum(cnt.values()), candidates_by_predicted_class={c: cnt[c] for c in CATS}, suppressed_total=sum((len(x) for x in removed_calls[10:])), suppressed_class_pairs=dict(collections.Counter((r['removed_class'] + '->' + r['kept_class'] for rs in removed_calls[10:] for r in rs))), mean_model_ms_diagnostic=q['mean_ms'], p95_model_ms_diagnostic=q['p95_ms'])
                if arm == 'A':
                    need(sum(cnt.values()) == hs['splits'][k]['B']['candidates_total'], 'BASE_CANDIDATE_DRIFT')
                    need(all((maps[arm][t]['correct'] == old[k][t]['correct'] and maps[arm][t]['localized'] == old[k][t]['localized'] and (abs(maps[arm][t]['mask_iou'] - old[k][t]['mask_iou']) <= 1e-06) for t in old[k])), 'BASE_TARGET_DRIFT:' + k)
                print('V77', k, arm, summary[k][arm]['overall'], sum(cnt.values()), flush=True)
            gates[k] = {}
            for arm in ('B', 'C'):
                aa = maps['A']
                bb = maps[arm]
                p = compare(list(aa.values()), list(bb.values()))
                loc_reg = sum((aa[t]['localized'] and (not bb[t]['localized']) for t in aa))
                mask_reg = sum((bb[t]['mask_iou'] + 1e-06 < aa[t]['mask_iou'] for t in aa))
                before = summary[k]['A']['candidates_total']
                after = summary[k][arm]['candidates_total']
                gates[k][arm] = dict(**p, localized_regressions=loc_reg, mask_iou_regressions=mask_reg, candidate_reduction=1 - after / before, quality_pass=p['regressions'] == 0 and loc_reg == 0 and (mask_reg == 0))
            pairs.extend((dict(split=k, **{arm: maps[arm][t] for arm in ARMS}) for t in maps['A']))
    combined = {}
    screen = {}
    for arm in ARMS:
        n = sum((summary[k][arm]['candidates_total'] for k in SPLITS))
        combined[arm] = dict(correct=sum((x[arm]['correct'] for x in pairs)), localized=sum((x[arm]['localized'] for x in pairs)), mask_iou_all=statistics.mean((x[arm]['mask_iou'] for x in pairs)), candidates_total=n)
    for arm in ('B', 'C'):
        red = 1 - combined[arm]['candidates_total'] / hs['original_low_threshold_candidates']
        screen[arm] = dict(candidate_reduction_vs_original_low_threshold=red, incremental_reduction_vs_v76_b=1 - combined[arm]['candidates_total'] / combined['A']['candidates_total'], quality_gate=all((gates[k][arm]['quality_pass'] for k in SPLITS)), candidate_gate=red >= 0.15)
        screen[arm]['dev_screen_pass'] = screen[arm]['quality_gate'] and screen[arm]['candidate_gate']
    write(O / 'V77_PAIRED.json', pairs)
    write(O / 'V77_SUMMARY.json', dict(status='DEV_CROSS_CLASS_MASK_DEDUP_NOT_ACCEPTANCE', images=232, targets=422, model_calls_scored=696, warmup_calls=60, holdout_reads=0, production_promotion=False, dedup_policy=POLICY, base_class_thresholds=prev.POLICY['B'], original_low_threshold_candidates=2014, previous_candidate_count=1716, splits=summary, split_quality=gates, combined=combined, screen=screen, limitations=['A reproduces V76 B. Cross-class suppression thresholds chosen as conservative engineering heuristics; same development set, independent validation required. Candidate gate measured against original 2014 candidates.', 'Unmatched candidates are not confirmed false positives.', 'Fixed-order model timing excludes candidate postfilter and mask deduplication and is diagnostic only.', 'No language binding, no attribute test, no automatic promotion.']))
    print((O / 'V77_SUMMARY.json').read_text())

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    p = H.parent / (H.name + '_RESULTS.zip')
    with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in ('V77_SUMMARY.json', 'V77_PAIRED.json', 'V77_BLOCKER.json'):
            if (O / n).exists():
                z.write(O / n, n)
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None, 'CRC')
    if Path('/workspace').is_dir():
        latest = Path('/workspace/00_PRD_LATEST/by_name')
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
        need(not (O / 'V77_SUMMARY.json').exists(), 'PRESERVE_RESULTS')
        (O / 'V77_BLOCKER.json').unlink(missing_ok=True)
        try:
            live(a)
            pack()
        except Exception as e:
            write(O / 'V77_BLOCKER.json', dict(error_type=type(e).__name__, error=str(e)))
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L30: preserve original index / score tie order for evaluator
# Original L69: All arms use identical raw .1 predictor and class-aware postfilter plus optional cross-class suppression.
