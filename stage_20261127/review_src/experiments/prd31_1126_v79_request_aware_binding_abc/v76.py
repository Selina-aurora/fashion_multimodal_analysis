# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Class-adaptive confidence filtering, development-only; no training or promotion."""
import argparse, collections, hashlib, json, math, statistics, sys, zipfile, shutil
from pathlib import Path
import v74 as ref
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
POLICY = {arm: {c: cut if c in ('outerwear', 'dress') else 0.1 for c in CATS} for arm, cut in [('A', 0.4), ('B', 0.5), ('C', 0.6)]}

def filter_indices(labels, scores, arm):
    """Select candidate indices under the current confidence/filtering rules.

    Args:
        labels: Input to the operation; see its use in the implementation.
        scores: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.

    Returns:
        `out`. See the branches below for exact values."""
    need(len(labels) == len(scores), 'COUNT_MISMATCH')
    out = []
    for i, (l, s) in enumerate(zip(labels, scores)):
        l = int(l)
        s = float(s)
        need(1 <= l <= len(CATS) and math.isfinite(s), 'BAD_PREDICTION')
        if s >= POLICY[arm][CATS[l - 1]]:
            out.append(i)
    return out

def subset(z, arm):
    """Implement the subset operation in this experiment.

    Args:
        z: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.

    Returns:
        5-element tuple. See the branches below for exact values."""
    boxes, labels, scores, masks, ms = z
    need(len(boxes) == len(labels) == len(scores) == len(masks), 'PRED_SHAPE')
    inds = filter_indices(labels, scores, arm)
    return ([boxes[i] for i in inds], [labels[i] for i in inds], [scores[i] for i in inds], [masks[i] for i in inds], ms)

def hist():
    """Implement the hist operation in this experiment.

    Returns:
        2-element tuple. See the branches below for exact values."""
    p = read(H / 'V75_PAIRED.json')
    s = read(H / 'V75_SUMMARY.json')
    need(len(p) == 422 and s['holdout_reads'] == 0 and s['screen']['C']['quality_gate'], 'REF_SCOPE')
    out = {k: keyed([r['C'] for r in p if r['split'] == k]) for k in SPLITS}
    need(s['combined']['A']['candidates_total'] == 2014 and s['combined']['C']['candidates_total'] == 1749, 'HISTORICAL_COUNTS')
    need(all((r['A']['correct'] == r['C']['correct'] and r['A']['localized'] == r['C']['localized'] and (abs(r['A']['mask_iou'] - r['C']['mask_iou']) <= 1e-06) for r in p)), 'HISTORICAL_QUALITY_DRIFT')
    need([len(out[k]) for k in SPLITS] == [334, 88] and sum((r['correct'] for k in SPLITS for r in out[k].values())) == 324, 'REF_COUNTS')
    return (out, s)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    ref.selftest()
    for n, h in read(H / 'V76_LOCK.json').items():
        need(sha(H / n) == h, 'V76_LOCK_DRIFT:' + n)
    hist()
    z = ([0, 1, 2, 3, 4, 5], [1, 4, 5, 4, 5, 8], [0.11, 0.4, 0.49, 0.5, 0.6, 0.12], [0, 1, 2, 3, 4, 5], 10.0)
    need(subset(z, 'A')[0] == [0, 1, 2, 3, 4, 5] and subset(z, 'B')[0] == [0, 3, 4, 5] and (subset(z, 'C')[0] == [0, 4, 5]), 'FILTER_TEST')
    need(filter_indices([4, 5], [0.5, 0.6], 'B') == [0, 1] and filter_indices([], [], 'A') == [], 'BOUNDARY_TEST')
    print('V76_SELFTEST_PASS: historical baseline, thresholds, predicted class filter, empty and boundary cases')

def fixtures(ws):
    """Implement the fixtures operation in this experiment.

    Args:
        ws: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    s, dev, cfg, base = ref.fixtures(ws)
    history, _ = hist()
    for k in SPLITS:
        need(set(keyed(base[k]['records'])) == set(history[k]), 'V74_V73_SCOPE_DRIFT')
    print('V76_PREFLIGHT_PASS: 232 DEV images / 422 targets', flush=True)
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
                    v = subset(z, arm)
                    calls.append(collections.Counter((CATS[int(l) - 1] for l in v[1])))
                    return v
                q = b.evaluate(m, dev[k], torch, predict)
                need(len(calls) == len(dev[k]) + 10, 'CALL_COUNT')
                cnt = collections.Counter()
                for c in calls[10:]:
                    cnt.update(c)
                maps[arm] = keyed(q['records'])
                need(set(maps[arm]) == set(old[k]), 'TARGET_DRIFT')
                summary[k][arm] = dict(overall=q['overall'], per_class=q['per_class'], candidates_total=sum(cnt.values()), candidates_by_predicted_class={c: cnt[c] for c in CATS}, mean_model_ms_diagnostic=q['mean_ms'], p95_model_ms_diagnostic=q['p95_ms'])
                if arm == 'A':
                    need(sum(cnt.values()) == hs['splits'][k]['C']['candidates_total'], 'BASE_CANDIDATE_DRIFT')
                    need(all((maps[arm][t]['correct'] == old[k][t]['correct'] and maps[arm][t]['localized'] == old[k][t]['localized'] and (abs(maps[arm][t]['mask_iou'] - old[k][t]['mask_iou']) <= 1e-06) for t in old[k])), 'BASE_TARGET_DRIFT:' + k)
                print('V76', k, arm, summary[k][arm]['overall'], sum(cnt.values()), flush=True)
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
        red = 1 - combined[arm]['candidates_total'] / hs['combined']['A']['candidates_total']
        screen[arm] = dict(candidate_reduction_vs_original_low_threshold=red, incremental_reduction_vs_v75_c=1 - combined[arm]['candidates_total'] / combined['A']['candidates_total'], quality_gate=all((gates[k][arm]['quality_pass'] for k in SPLITS)), candidate_gate=red >= 0.15)
        screen[arm]['dev_screen_pass'] = screen[arm]['quality_gate'] and screen[arm]['candidate_gate']
    write(O / 'V76_PAIRED.json', pairs)
    write(O / 'V76_SUMMARY.json', dict(status='DEV_CLASS_THRESHOLD_REFINEMENT_NOT_ACCEPTANCE', images=232, targets=422, model_calls_scored=696, warmup_calls=60, holdout_reads=0, production_promotion=False, thresholds=POLICY, original_low_threshold_candidates=2014, previous_candidate_count=1749, splits=summary, split_quality=gates, combined=combined, screen=screen, limitations=['Policies selected using V74/V75 on the same development set; independent validation required. A reproduces V75 C, candidate reduction gate measured against original 2014 candidates.', 'Unmatched candidates are not confirmed false positives.', 'Fixed-order model timing excludes candidate postfilter and is diagnostic only.', 'No language binding, no attribute test, no automatic promotion.']))
    print((O / 'V76_SUMMARY.json').read_text())

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    p = H.parent / (H.name + '_RESULTS.zip')
    with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in ('V76_SUMMARY.json', 'V76_PAIRED.json', 'V76_BLOCKER.json'):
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
        need(not (O / 'V76_SUMMARY.json').exists(), 'PRESERVE_RESULTS')
        (O / 'V76_BLOCKER.json').unlink(missing_ok=True)
        try:
            live(a)
            pack()
        except Exception as e:
            write(O / 'V76_BLOCKER.json', dict(error_type=type(e).__name__, error=str(e)))
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L56: All arms use identical raw .1 predictor and class-aware postfilter.
