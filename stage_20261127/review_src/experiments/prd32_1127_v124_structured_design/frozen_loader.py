# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V111: same marked image, same model, single-pass category-conditioned evidence prompt."""
import argparse, collections, csv, hashlib, io, json, math, random, statistics, time, zipfile, shutil, copy
from pathlib import Path
import frozen_v96 as ref
H = Path(__file__).resolve().parent
F = ref.FIELDS[:4]
TAIL = ('shoe', 'bag', 'accessory')
LOCK = '060bf067d41fdc4443fa18167973901f65e973e307a625d3fbd68fc6f4db50fb'
SCORE_HASH = 'aa2d1c918d8031a3dd4acee1e286ac6ae81b6de4a1b1698792e199ccc1b85e01'
PROMPT = '先独立辨认红框主体类别，不借用框外对象。图案只描述主体表面实际可见的重复纹样、印花、条纹、格纹或纯色；拼接、褶皱、接缝、破洞、扣件和轮廓属于结构设计，不当成印花。按你辨认的主体类别检查可见部位：鞋看鞋头、鞋帮、鞋底、系带或扣带；包看包身轮廓、提手或肩带、开合及可见五金；配饰看自身形状、组成和可见装饰（如镜框、镜片）；衣裤裙看领口、袖型、腰线、下摆、开合及结构。只填写图中可见且能归属该主体的细节，不把这些检查项当成必然存在的属性；不可辨认填null。保持原JSON字段、格式和简洁文案要求。'

def need(x, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(m)

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def dump(p, o):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text.
        o: Input to the operation; see its use in the implementation."""
    p.write_text(json.dumps(o, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def writecsv(p, rs):
    """Implement the writecsv operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .open.
        rs: Input to the operation; see its use in the implementation. Accesses: [0]."""
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)

def source_read(src, n):
    """Implement the source read operation in this experiment.

    Args:
        src: Input to the operation; see its use in the implementation. Accesses: .is_dir.
        n: Input to the operation; see its use in the implementation.

    Returns:
        result of (src / n).read_bytes, result of z.read. See the branches below for exact values."""
    if src.is_dir():
        return (src / n).read_bytes()
    with zipfile.ZipFile(src) as z:
        ns = [k for k in z.namelist() if k == n or k.endswith('/' + n)]
        need(len(ns) == 1, 'SOURCE_MEMBER:' + n)
        return z.read(ns[0])

def load(src, score):
    """Implement the load operation in this experiment.

    Args:
        src: Input to the operation; see its use in the implementation.
        score: Input to the operation; see its use in the implementation.

    Returns:
        4-element tuple. See the branches below for exact values."""
    b = source_read(src, 'LOCK.json')
    need(sha(b) == LOCK, 'LOCK_DRIFT')
    locked = json.loads(b)
    files = {n: source_read(src, n) for n in locked}
    for n, h in locked.items():
        need(sha(files[n]) == h, 'SOURCE_DRIFT:' + n)
    ts = json.loads(files['reference/tag_inputs.json'])
    gs = json.loads(files['reference/tag_reference.json'])
    gt = {ref.key(r): r for r in gs}
    need(len(ts) == len(gt) == 171 and len({ref.key(r) for r in ts}) == 171, 'TARGET_COUNT')
    with zipfile.ZipFile(score) as z:
        b = z.read('V98_SCORE_ROWS.json')
    need(sha(b) == SCORE_HASH, 'SCORE_DRIFT')
    mask = {}
    for r in json.loads(b):
        if r['arm'] == 'A':
            k = tuple(r['target'].split('|'))
            need(k not in mask, 'DUP_MASK')
            mask[k] = {f: r['fields'][f] != 'NA' for f in F}
    need(set(mask) == set(gt) and sum((sum(v.values()) for v in mask.values())) == 575, 'DENOMINATOR')
    rows = []
    imgs = {}
    with zipfile.ZipFile(io.BytesIO(files['reference/V43_MARKED_IMAGES.zip'])) as z:
        for t in ts:
            k = ref.key(t)
            h = t['tags_marked_sha256']
            im = z.read(h + '.jpg')
            need(sha(im) == h, 'IMAGE_DRIFT')
            imgs[k] = im
            rows.append({'case_id': k[0], 'instance_id': k[1], 'image_sha256': h})
    need(collections.Counter((gt[k]['gt_category'] for k in gt if gt[k]['gt_category'] in TAIL)) == {'shoe': 14, 'bag': 5, 'accessory': 2}, 'TAIL_COUNT')
    return (rows, imgs, gt, mask)

def payload(m, r, im, arm):
    """Build the request body for the declared inference arm.

    Args:
        m: Failure message or metric input, as used below.
        r: Input to the operation; see its use in the implementation.
        im: Image input.
        arm: Declared comparison arm.

    Returns:
        `p`. See the branches below for exact values."""
    p = ref.payload(m, r, im, 'A')
    if arm == 'B':
        p['messages'][1]['content'][1]['text'] += ' ' + PROMPT
    return p

def infer(m, r, im, arm, timeout):
    """Run the configured inference operation and collect its output.

    Args:
        m: Failure message or metric input, as used below.
        r: Input to the operation; see its use in the implementation.
        im: Image input.
        arm: Declared comparison arm.
        timeout: Request timeout in seconds.

    Returns:
        `x`. See the branches below for exact values."""
    p = payload(m, r, im, arm)
    x = {**r, 'arm': arm, 'request_sha256': sha(json.dumps(p, sort_keys=True, ensure_ascii=False).encode()), 'raw': '', 'parsed': None, 'error': None, 'parse_error': None}
    t = time.perf_counter()
    try:
        q = ref.call('/chat/completions', p, timeout)
        c = q['choices'][0]
        x['raw'] = c['message']['content'] or ''
        x['finish_reason'] = c.get('finish_reason')
        x['usage'] = q.get('usage', {})
    except Exception as e:
        x['error'] = type(e).__name__
    x['http_ms'] = (time.perf_counter() - t) * 1000
    if not x['error']:
        try:
            x['parsed'] = ref.parse(x['raw'])
        except Exception as e:
            x['parse_error'] = type(e).__name__
    return x

def evaluate(rows, gt, mask, scored):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        rows: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation.
        mask: Input to the operation; see its use in the implementation.
        scored: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    ks = [ref.key(r) for r in rows]
    need(set(scored) == {(k, a) for k in ks for a in 'AB'}, 'SCORE_KEYS')
    out = []
    for k in ks:
        for a in 'AB':
            for f in F:
                need(scored[k, a][f] in (('0', '1') if mask[k][f] else ('NA',)), 'FROZEN_DENOMINATOR:' + str(k) + ':' + f)
    for cat in ('ALL', *sorted({gt[k]['gt_category'] for k in ks})):
        subset = [k for k in ks if cat == 'ALL' or gt[k]['gt_category'] == cat]
        for f in F:
            elig = [k for k in subset if mask[k][f]]
            a = [int(scored[k, 'A'][f]) for k in elig]
            b = [int(scored[k, 'B'][f]) for k in elig]
            n = len(a)
            fix = sum((x == 0 and y == 1 for x, y in zip(a, b)))
            reg = sum((x == 1 and y == 0 for x, y in zip(a, b)))
            out.append(dict(category=cat, field=f, targets=len(subset), eligible=n, A_correct=sum(a), B_correct=sum(b), A_pct=100 * sum(a) / n if n else None, B_pct=100 * sum(b) / n if n else None, fixes=fix, regressions=reg, net=fix - reg, sample_status='INSUFFICIENT' if n < 20 else 'DEV_ONLY'))
    allr = [r for r in out if r['category'] == 'ALL']
    tail = [r for r in out if r['category'] in TAIL]
    base = sum((r['A_correct'] for r in allr))
    cand = sum((r['B_correct'] for r in allr))
    n = sum((r['eligible'] for r in allr))
    flags = {'overall_improved': cand > base, 'pattern_and_design_nonregression': all((r['net'] >= 0 for r in allr if r['field'] in ('pattern', 'visible_design'))), 'basic_nonregression': all((r['net'] >= 0 for r in allr if r['field'] in ('category', 'primary_color'))), 'tail_no_net_loss': all((r['net'] >= 0 for r in tail)), 'tail_any_correct_to_wrong': any((r['regressions'] for r in tail)), 'tail_sample_insufficient': any((r['eligible'] < 20 for r in tail))}
    return (out, dict(A_correct=base, B_correct=cand, eligible=n, A_pct=100 * base / n, B_pct=100 * cand / n, flags=flags, status='DEV_CANDIDATE_ONLY' if all((flags[k] for k in ('overall_improved', 'pattern_and_design_nonregression', 'basic_nonregression', 'tail_no_net_loss'))) and (not flags['tail_any_correct_to_wrong']) and (not flags['tail_sample_insufficient']) else 'REVIEW_OR_HOLD', production_allowed=False, holdout_reads=0))

def selftest(rows, imgs, gt, mask):
    """Run the module’s embedded checks; passing is not full GPU regression.

    Args:
        rows: Input to the operation; see its use in the implementation. Accesses: [0].
        imgs: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation.
        mask: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    r = rows[0]
    im = imgs[ref.key(r)]
    a = payload('test', r, im, 'A')
    b = payload('test', r, im, 'B')
    x = copy.deepcopy(b)
    x['messages'][1]['content'][1]['text'] = a['messages'][1]['content'][1]['text']
    need(x == a, 'CONTROL_DRIFT')
    need(a == ref.payload('test', r, im, 'A'), 'BASELINE_DRIFT')
    need('gt_' not in json.dumps(b), 'GT_LEAK')
    need(ref.parse('{"category":"shoe","primary_color":"黑色","pattern":"纯色","visible_design":"系带","copy":null}')['category'] == 'shoe', 'PARSE')
    s = {(k, a): {f: '1' if mask[k][f] else 'NA' for f in F} for k in gt for a in 'AB'}
    o, q = evaluate(rows, gt, mask, s)
    need(q['eligible'] == 575 and q['flags']['tail_sample_insufficient'], 'BASE_GATE')
    k = next((k for k in gt if gt[k]['gt_category'] == 'shoe' and mask[k]['pattern']))
    s[k, 'B']['pattern'] = '0'
    o, q = evaluate(rows, gt, mask, s)
    need(not q['flags']['tail_no_net_loss'] and q['flags']['tail_any_correct_to_wrong'], 'TAIL_GATE')
    s[k, 'B']['pattern'] = 'NA'
    try:
        evaluate(rows, gt, mask, s)
    except RuntimeError as e:
        need('FROZEN_DENOMINATOR' in str(e), 'WRONG_EXCEPTION')
    else:
        raise RuntimeError('NA_ESCAPE')
    print('V111_SELFTEST_PASS 171 targets, 575 fixed eligible fields, 21 long-tail targets; payload and gate checks; no model calls')

def pack(out, name, files):
    """Package the designated experiment outputs for local review or transfer.

    Args:
        out: Input to the operation; see its use in the implementation. Accesses: .parent.
        name: Input to the operation; see its use in the implementation.
        files: Input to the operation; see its use in the implementation."""
    dest = out.parent / name
    tmp = dest.with_suffix('.tmp')
    need(not dest.exists(), 'ZIP_EXISTS')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(out / f, f)
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    tmp.replace(dest)
    if Path('/workspace').is_dir():
        latest = Path('/workspace/00_PRD_LATEST/by_name')
        latest.mkdir(parents=True, exist_ok=True)
        target = latest / name
        need(not target.exists(), 'LATEST_EXISTS')
        shutil.copy2(dest, target)
    print('RESULT:', dest)

def live(a, rows, imgs, gt, mask):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .out, .confirm_local_model, .allow_live_gpu, .confirm_data_authorization, .timeout.
        rows: Input to the operation; see its use in the implementation.
        imgs: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation.
        mask: Input to the operation; see its use in the implementation."""
    need(a.confirm_local_model and a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATION_REQUIRED')
    m = ref.model_id()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    need(not any(out.iterdir()), 'OUTPUT_EXISTS')
    runs = []
    dump(out / 'RUN_CONFIG.json', dict(model=m, scope='DEV_MARKED_ONLY', targets=171, planned_calls=342, holdout_reads=0, production_allowed=False, control='same image, same baseline, same decoding; B adds category-conditioned evidence prompt only'))
    try:
        for i, r in enumerate(rows):
            if i % 20 == 0:
                need(ref.model_id() == m, 'MODEL_CHANGED')
            for arm in 'AB' if i % 2 == 0 else 'BA':
                x = infer(m, r, imgs[ref.key(r)], arm, a.timeout)
                runs.append(x)
                dump(out / 'RAW_LOCAL_ONLY.json', runs)
                print(i + 1, '/171', arm, round(x['http_ms'], 1), x['error'], x['parse_error'], flush=True)
                need(x['error'] is None, 'HTTP_ERROR')
        need(ref.model_id() == m, 'MODEL_CHANGED')
        idx = {(ref.key(x), x['arm']): x for x in runs}
        need(len(idx) == 342, 'INCOMPLETE')
        rng = random.Random(20261127)
        mapping = {}
        review = []
        for r in rows:
            k = ref.key(r)
            g = gt[k]
            arms = list('AB')
            rng.shuffle(arms)
            mapping['|'.join(k)] = dict(zip('XY', arms))
            v = dict(case_id=k[0], instance_id=k[1], image_file=r['image_sha256'] + '.jpg', **{'g_' + f: g.get('gt_' + f) for f in F}, **{'eligible_' + f: int(mask[k][f]) for f in F})
            for l, arm in zip('XY', arms):
                x = idx[k, arm]
                v[l + '_output'] = x['raw']
                v[l + '_schema_valid'] = x['parsed'] is not None
                v.update({l + '_' + f + '_score': '' if mask[k][f] else 'NA' for f in F})
                v[l + '_reason'] = ''
            review.append(v)
        writecsv(out / 'V111_BLIND_REVIEW.csv', review)
        dump(out / 'ARM_KEY_LOCAL_ONLY.json', mapping)
        stats = {}
        for arm in 'AB':
            xs = [x for x in runs if x['arm'] == arm]
            ts = sorted((x['http_ms'] for x in xs))
            stats[arm] = dict(n=len(xs), valid_json=sum((x['parsed'] is not None for x in xs)), nonnull={f: sum((x['parsed'] is not None and x['parsed'][f] is not None for x in xs)) for f in F}, mean_http_ms=statistics.mean(ts), p95_http_ms=ts[math.ceil(0.95 * len(ts)) - 1])
        dump(out / 'SUMMARY.json', dict(status='REVIEW_REQUIRED', model_calls=len(runs), arms=stats, quality_scores=None, holdout_reads=0, production_allowed=False))
        pack(out, H.name + '_RESULTS.zip', ['RUN_CONFIG.json', 'SUMMARY.json', 'V111_BLIND_REVIEW.csv'])
    except BaseException as e:
        dump(out / 'FAILURE.json', dict(error=str(e), completed=len(runs)))
        raise

def score_review(a, rows, gt, mask):
    """Implement the score review operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .out, .review.
        rows: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation.
        mask: Input to the operation; see its use in the implementation."""
    out = a.out
    mp = json.loads((out / 'ARM_KEY_LOCAL_ONLY.json').read_text())
    raw = json.loads((out / 'RAW_LOCAL_ONLY.json').read_text())
    idx = {(ref.key(x), x['arm']): x for x in raw}
    need(len(idx) == 342, 'RAW_COUNT')
    rs = list(csv.DictReader(a.review.open(encoding='utf-8-sig')))
    need(len(rs) == 171 and len({ref.key(r) for r in rs}) == 171, 'REVIEW_COUNT')
    sc = {}
    for r in rs:
        k = ref.key(r)
        need(k in gt, 'REVIEW_KEY')
        need(all((r['eligible_' + f] == str(int(mask[k][f])) for f in F)), 'ELIGIBILITY_DRIFT')
        for l in 'XY':
            arm = mp['|'.join(k)][l]
            x = idx[k, arm]
            need(r[l + '_output'] == x['raw'], 'OUTPUT_DRIFT')
            v = {f: r[l + '_' + f + '_score'].strip() for f in F}
            for f in F:
                if mask[k][f] and (x['parsed'] is None or x['parsed'][f] is None):
                    need(v[f] == '0', 'MISSING_MUST_FAIL')
            sc[k, arm] = v
    table, s = evaluate(rows, gt, mask, sc)
    writecsv(out / 'BY_CATEGORY_FIELD.csv', table)
    dump(out / 'QUALITY_SUMMARY.json', s)
    pack(out, H.name + '_SCORED_RESULTS.zip', ['BY_CATEGORY_FIELD.csv', 'QUALITY_SUMMARY.json', 'SUMMARY.json'])
    print(s)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'live', 'score'])
    p.add_argument('--source', type=Path, default=Path('/workspace/PRD32_1126_V96_TAGS_COPY_AB'))
    p.add_argument('--scores', type=Path, default=Path('/workspace/00_PRD_LATEST/by_name/PRD32_1126_V98_METRIC_RECONCILIATION_RESULTS.zip'))
    p.add_argument('--out', type=Path, default=H / 'output')
    p.add_argument('--review', type=Path)
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    if not a.source.exists() and a.source.with_suffix('.zip').is_file():
        a.source = a.source.with_suffix('.zip')
    if not a.scores.exists() and (Path('/workspace') / a.scores.name).is_file():
        a.scores = Path('/workspace') / a.scores.name
    rows, imgs, gt, mask = load(a.source, a.scores)
    selftest(rows, imgs, gt, mask)
    if a.phase == 'preflight':
        need(a.confirm_local_model, 'CONFIRM_LOCAL_MODEL')
        print('V111_PREFLIGHT_PASS', ref.model_id())
    elif a.phase == 'live':
        live(a, rows, imgs, gt, mask)
    elif a.phase == 'score':
        need(a.review is not None, 'REVIEW_REQUIRED')
        score_review(a, rows, gt, mask)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
