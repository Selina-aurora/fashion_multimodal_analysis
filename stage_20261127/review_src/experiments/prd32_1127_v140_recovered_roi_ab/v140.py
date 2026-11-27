# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""32 recovered ROI targets only; fixed paired full/crop inference; DEV diagnostic."""
import argparse, base64, collections, csv, hashlib, io, json, math, statistics, sys, time, zipfile
from pathlib import Path
from PIL import Image, ImageDraw
H = Path(__file__).resolve().parent
NAME = H.name
F = ('category', 'primary_color', 'pattern', 'visible_design')
TAIL = ('shoe', 'bag', 'accessory')

def need(ok, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        ok: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not ok:
        raise RuntimeError(msg)

def load(p):
    """Implement the load operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf8'))

def dump(p, x):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix.
        x: Input to the operation; see its use in the implementation."""
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    t.replace(p)

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def table(p, rows, fields):
    """Write a CSV table using the current record schema.

    Args:
        p: Local path or input record, as used below. Accesses: .open.
        rows: Input to the operation; see its use in the implementation.
        fields: Input to the operation; see its use in the implementation."""
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def sources(a):
    """Implement the sources operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .v139_dir, .v134_dir, .v125_dir.

    Returns:
        7-element tuple. See the branches below for exact values."""
    sys.path.insert(0, str(a.v139_dir))
    import v139
    sys.path.insert(0, str(a.v134_dir))
    import v130
    sys.path.insert(0, str(a.v125_dir))
    import frozen_v96 as api
    reg, old, ref = v139.read_sources(a)
    e, m, s, p = v130.snapshot()
    need(e == ref and set(m) == set(old), 'REFERENCE_DRIFT')
    b = {}
    for t, x in e.items():
        b[t] = {f: None if x['historical_scores'][f] == 'NA' else int(x['historical_scores'][f]) for f in F}
        col, b[t]['primary_color'] = v130.baseline(t, x, m, s)
        if t in p:
            b[t]['pattern'] = int(p[t]['fill_missing_score'])
        if t not in old:
            need(col == x['historical_prediction']['primary_color'] and all((b[t][f] == (None if x['historical_scores'][f] == 'NA' else int(x['historical_scores'][f])) for f in F)), 'RECOVERED_BASELINE_DRIFT')
    need(sum((v is not None for y in b.values() for v in y.values())) == 575 and sum((v == 1 for y in b.values() for v in y.values())) == 453, 'BASELINE')
    rows = load(a.v139_dir / 'output/ROI_LEDGER_LOCAL_ONLY.json')
    ix = {x['target']: x for x in rows}
    need(len(rows) == len(ix) == 171 and set(ix) == set(reg), 'LEDGER_SCOPE')
    targets = sorted(set(reg) - set(old))
    need(len(targets) == 32 and sum((v is not None for t in targets for v in b[t].values())) == 91 and (sum((v == 1 for t in targets for v in b[t].values())) == 61), 'SUBSET_SCOPE')
    for t, r in ix.items():
        x = reg[t]
        need(r['status'] == ('OLD_VERIFIED' if t in old else 'RECOVERED') and r['original_roi'] == (t in old) and (r['source_image_path'] == x['source_image_path']) and (r['image_sha256'] == x['image_sha256']) and (r['bbox'] == json.loads(x['bbox_xyxy'])), 'LEDGER_DRIFT:' + t)
    return (api, v139, reg, ix, e, b, targets)

def views(v139, r):
    """Implement the views operation in this experiment.

    Args:
        v139: Input to the operation; see its use in the implementation. Accesses: .crop.
        r: Input to the operation; see its use in the implementation. Accesses: ['bbox'], ['image_sha256'], ['source_image_path'], ['roi_bbox'], ['roi_size'].

    Returns:
        `out`. See the branches below for exact values."""
    data = Path(r['source_image_path']).read_bytes()
    need(sha(data) == r['image_sha256'], 'SOURCE_HASH')
    im = Image.open(io.BytesIO(data)).convert('RGB')
    bb, sz, h = v139.crop(im, r['bbox'])
    need(bb == r['roi_bbox'] and sz == r['roi_size'] and (h == r['roi_rgb_sha256']), 'CROP_HASH')
    x, y, X, Y = r['bbox']
    marked = im.copy()
    ImageDraw.Draw(marked).rectangle((math.floor(x), math.floor(y), max(math.floor(x), math.ceil(X) - 1), max(math.floor(y), math.ceil(Y) - 1)), outline=(255, 0, 0), width=max(2, min(im.size) // 180))
    out = {}
    for arm, v in [('A', marked), ('B', marked.crop(bb))]:
        buf = io.BytesIO()
        v.save(buf, format='PNG')
        out[arm] = buf.getvalue()
    return out

def infer(api, model, im, timeout):
    """Run the configured inference operation and collect its output.

    Args:
        api: Input to the operation; see its use in the implementation. Accesses: .payload, .call, .parse.
        model: Model object or model identifier used by the current operation.
        im: Image input.
        timeout: Request timeout in seconds.

    Returns:
        `r`. See the branches below for exact values."""
    p = api.payload(model, {}, im, 'A')
    p['messages'][1]['content'][0]['image_url']['url'] = 'data:image/png;base64,' + base64.b64encode(im).decode()
    start = time.perf_counter()
    r = {'parsed': None, 'error': None, 'raw': '', 'request_sha256': sha(json.dumps(p, ensure_ascii=False, sort_keys=True).encode())}
    try:
        q = api.call('/chat/completions', p, timeout)
        r['raw'] = q['choices'][0]['message']['content'] or ''
        r['parsed'] = api.parse(r['raw'])
        r['usage'] = q.get('usage', {})
    except Exception as exc:
        r['error'] = type(exc).__name__ + ':' + str(exc)[:120]
    r['http_ms'] = (time.perf_counter() - start) * 1000
    return r

def candidate(old, run, arm, f):
    """Implement the candidate operation in this experiment.

    Args:
        old: Input to the operation; see its use in the implementation.
        run: Input to the operation; see its use in the implementation. Accesses: .get.
        arm: Declared comparison arm.
        f: Feature or field input, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    if arm == 'C':
        a = (run.get('A') or {}).get('parsed')
        b = (run.get('B') or {}).get('parsed')
        v = a.get(f) if isinstance(a, dict) and isinstance(b, dict) and (a.get(f) == b.get(f)) else None
    else:
        a = (run.get(arm) or {}).get('parsed')
        v = a.get(f) if isinstance(a, dict) else None
    return v if isinstance(v, str) and v.strip() and (v.strip() not in ('未知', '无法判断', '不确定')) else old
RF = ['target', 'category', 'field', 'reference', 'baseline', 'candidate', 'arms', 'score', 'notes']

def evaluate(e, b, targets, runs, review=None):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        e: Input to the operation; see its use in the implementation. Accesses: .items.
        b: Second operand or bounding-box input, as used below.
        targets: Input to the operation; see its use in the implementation.
        runs: Input to the operation; see its use in the implementation.
        review: Input to the operation; see its use in the implementation. Accesses: .get.

    Returns:
        2-element tuple. See the branches below for exact values."""
    ix = {r['target']: r for r in runs}
    need(len(ix) == len(runs) == 32 and set(ix) == set(targets), 'RUN_SCOPE')
    rows = []
    reviews = {}
    review = review or {}
    for t, x in e.items():
        for f in F:
            oldscore = b[t][f]
            if oldscore is None:
                continue
            old = x['historical_prediction'][f]
            z = dict(target=t, category=x['gt_category'], field=f, recovered=t in ix, H=oldscore)
            for arm in 'ABC':
                v = candidate(old, ix[t], arm, f) if t in ix else old
                changed = v != old
                z[arm + '_changed'] = changed
                score = oldscore if not changed else int(v == x['gt_category']) if f == 'category' else review.get((t, f, v))
                z[arm] = score
                if changed and f != 'category':
                    k = (t, f, v)
                    if k not in reviews:
                        reviews[k] = dict(target=t, category=x['gt_category'], field=f, reference=x['reference'][f], baseline=old, candidate=v, arms=arm, score='', notes='')
                    else:
                        reviews[k]['arms'] += arm
            rows.append(z)
    stats = []
    for cat in ('ALL', *sorted({r['category'] for r in rows})):
        for f in ('ALL', *F):
            for scope in ('ALL171', 'RECOVERED32'):
                q = [r for r in rows if (cat == 'ALL' or cat == r['category']) and (f == 'ALL' or f == r['field']) and (scope == 'ALL171' or r['recovered'])]
                s = dict(category=cat, field=f, scope=scope, n=len(q), baseline=sum((r['H'] for r in q)))
                for arm in 'ABC':
                    s.update({arm + '_changed': sum((r[arm + '_changed'] for r in q)), arm + '_lower': sum((r[arm] == 1 for r in q)), arm + '_upper': sum((r[arm] != 0 for r in q)), arm + '_unknown': sum((r[arm] is None for r in q)), arm + '_fixes': sum((r['H'] == 0 and r[arm] == 1 for r in q)), arm + '_regressions': sum((r['H'] == 1 and r[arm] == 0 for r in q)), arm + '_possible_regressions': sum((r['H'] == 1 and r[arm] is None for r in q))})
                stats.append(s)
    need(stats[0]['n'] == 575 and stats[0]['baseline'] == 453 and (stats[1]['n'] == 91) and (stats[1]['baseline'] == 61), 'DENOM')
    return (stats, list(reviews.values()))

def export(a, e, b, targets, runs, model, review=None):
    """Implement the export operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .result_dir, .out.
        e: Input to the operation; see its use in the implementation.
        b: Second operand or bounding-box input, as used below.
        targets: Input to the operation; see its use in the implementation.
        runs: Input to the operation; see its use in the implementation.
        model: Model object or model identifier used by the current operation.
        review: Input to the operation; see its use in the implementation."""
    stats, rev = evaluate(e, b, targets, runs, review)
    su = dict(status='REVIEW_REQUIRED' if any((stats[0][arm + '_unknown'] for arm in 'ABC')) else 'DEV_DIAGNOSTIC_COMPLETE', total=stats[0], recovered_subset=stats[1], model=model, model_calls=sum((arm in r for r in runs for arm in 'AB')), valid_json={arm: sum((isinstance((r.get(arm) or {}).get('parsed'), dict) for r in runs)) for arm in 'AB'}, mean_http_ms={arm: statistics.mean([r[arm]['http_ms'] for r in runs]) for arm in 'AB'}, holdout_labels_used=0, production_allowed=False, limitations=['A/B new matched views, not historical prompt reproduction', 'C agreement is correlated, not a confidence estimate', '32 selected by ROI availability, not GT correctness', 'Fallback on invalid or null output; no automatic promotion', 'ROI validity is not instance binding proof', 'timing is diagnostic, not acceptance'])
    scored = review is not None
    suffix = '_SCORED' if scored else ''
    names = ['SUMMARY' + suffix + '.json', 'BY_CATEGORY_FIELD' + suffix + '.csv', 'V140_REVIEW' + suffix + '.csv']
    dump(a.out / names[0], su)
    table(a.out / names[1], stats, list(stats[0]))
    table(a.out / names[2], rev, RF)
    a.result_dir.mkdir(parents=True, exist_ok=True)
    dest = a.result_dir / (NAME + suffix + '_RESULTS.zip')
    need(not dest.exists(), 'PRESERVE_RESULT')
    tmp = dest.with_suffix('.tmp')
    need(not tmp.exists(), 'PRESERVE_TMP')
    with zipfile.ZipFile(tmp, 'x', zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(a.out / n, n)
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    tmp.replace(dest)
    print('V140_DONE', dest, json.dumps(su, ensure_ascii=False), flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    need(candidate('旧', {'A': {'parsed': {'pattern': '条纹'}}, 'B': {'parsed': {'pattern': '条纹'}}}, 'C', 'pattern') == '条纹', 'AGREE')
    need(candidate('旧', {'A': {'parsed': {'pattern': '条纹'}}, 'B': {'parsed': {'pattern': '纯色'}}}, 'C', 'pattern') == '旧', 'DISAGREE')
    need(candidate('旧', {'B': {'parsed': {'pattern': None}}}, 'B', 'pattern') == '旧', 'NULL')
    print('V140_SELFTEST_PASS', flush=True)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'preflight', 'live', 'score'], default='preflight')
    p.add_argument('--v139-dir', type=Path, default=Path('/workspace/PRD32_1127_V139_ROI_RECOVERY'))
    p.add_argument('--v134-dir', type=Path, default=Path('/workspace/PRD32_1127_V134_SLEEVE_TAGS_GATE'))
    p.add_argument('--v125-dir', type=Path, default=Path('/workspace/PRD32_1127_V125_INSTANCE_MASK_AB'))
    p.add_argument('--out', type=Path, default=H / 'output')
    p.add_argument('--result-dir', type=Path, default=Path('/workspace/00_PRD_LATEST/by_name'))
    p.add_argument('--review', type=Path)
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    selftest()
    if a.phase == 'selftest':
        return
    need(a.confirm_data_authorization, 'AUTH_REQUIRED')
    api, v139, reg, ix, e, b, targets = sources(a)
    if a.phase == 'score':
        need(a.review is not None, 'REVIEW_REQUIRED')
        runs = load(a.out / 'RUNS_LOCAL_ONLY.json')
        _, rev = evaluate(e, b, targets, runs)
        ex = {(r['target'], r['field'], r['candidate']): r for r in rev}
        got = list(csv.DictReader(a.review.open(encoding='utf-8-sig')))
        need(len(got) == len(ex) and len({(r['target'], r['field'], r['candidate']) for r in got}) == len(ex), 'REVIEW_COUNT')
        sc = {}
        for r in got:
            k = (r['target'], r['field'], r['candidate'])
            need(k in ex and all((str(ex[k][f] if ex[k][f] is not None else '') == r[f] for f in RF[:-2])), 'REVIEW_DRIFT')
            need(r['score'] in ('0', '1'), 'MISSING_SCORE')
            sc[k] = int(r['score'])
        export(a, e, b, targets, runs, load(a.out / 'MODEL.json')['model'], sc)
        return
    need(a.confirm_local_model, 'LOCAL_MODEL_CONFIRM_REQUIRED')
    model = api.model_id()
    im = {t: views(v139, ix[t]) for t in targets}
    print('PREFLIGHT_PASS', model, len(im), 'verified pairs; no generation calls', flush=True)
    if a.phase == 'preflight':
        return
    need(not a.out.exists() and (not (a.result_dir / (NAME + '_RESULTS.zip')).exists()), 'PRESERVE_OUTPUT')
    a.out.mkdir(parents=True)
    dump(a.out / 'MODEL.json', {'model': model})
    runs = []
    for i, t in enumerate(targets):
        r = {'target': t}
        for arm in 'AB' if i % 2 == 0 else 'BA':
            r[arm] = infer(api, model, im[t][arm], a.timeout)
        runs.append(r)
        dump(a.out / 'RUNS_LOCAL_ONLY.json', runs)
        print('LIVE', i + 1, '/32', [(arm, r[arm]['error']) for arm in 'AB'], flush=True)
    need(api.model_id() == model, 'MODEL_CHANGED')
    export(a, e, b, targets, runs, model)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L48: Invalid/null outputs fall back; nonempty changed outputs only. No reference used.
# Original L64: Never score new semantic content automatically. Exact category label is objective.
