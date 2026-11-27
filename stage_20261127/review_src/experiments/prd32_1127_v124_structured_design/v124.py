# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Structured visible design, historical replay DEV only. No reference labels in request or fusion."""
import argparse, base64, collections, csv, hashlib, json, math, random, statistics, time, zipfile, shutil
from pathlib import Path
import frozen_v96 as api
import frozen_loader as loader
H = Path(__file__).resolve().parent
NAME = H.name
F = ('category', 'primary_color', 'pattern', 'visible_design')
TAIL = ('shoe', 'bag', 'accessory')
SLOTS = ('neckline', 'sleeve_strap', 'waist', 'hem_length', 'silhouette', 'closure', 'construction', 'object_details')
REFHASH = '858a2014e2bdd695a372ea9c299ef4225d9e8b402dde7ab2fdd1bda34fd77967'
SYSTEM = '你是服饰结构视觉识别助手。只识别红框指定的单个目标。先独立识别类别，再观察实际可见部位；不把框内其他物体的特征赋给目标。输出严格JSON对象，不输出解释。category只允许top,pants,skirt,outerwear,dress,shoe,bag,accessory或null。其余槽位用简短中文词组或null，不适用、被遮挡、模糊或证据不足必须填null。不要从类别推测细节。不要描述颜色、材质推测、品牌、功能或质量。无袖、无领等必须是图中确实可见的设计，不是默认值。'
USER = '逐部位检查红框主体。固定输出以下九个字段：category（主体类别），neckline（可见领口、领型），sleeve_strap（袖型、袖长、肩带），waist（腰线、腰部结构），hem_length（下摆、裙摆、裤脚或可见长度），silhouette（可见轮廓和版型），closure（门襟、系带、开合），construction（口袋、褶裥、拼接、破洞、装饰等可见结构），object_details（鞋头、鞋帮、鞋底、包型、提手、肩带、镜框镜片等物件专属设计；衣裤裙不适用时填null）。每个槽位最多两个简短特征，避免重复；不能判断填null。禁止用“无”“未知”代替null。只输出JSON。'
NEUTRAL = {'无', '无明显', '无明显设计', '无明显细节', '未知', '不适用', '无法判断', '看不清', 'null', 'none', 'unknown', 'n/a', '不确定', '未见'}

def need(v, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        v: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not v:
        raise RuntimeError(m)

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def load(p):
    """Implement the load operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf-8'))

def dump(p, x):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix, .suffix.
        x: Input to the operation; see its use in the implementation."""
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    t.replace(p)

def writecsv(p, rows, fields=None):
    """Implement the writecsv operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .open.
        rows: Input to the operation; see its use in the implementation. Accesses: [0].
        fields: Input to the operation; see its use in the implementation."""
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def data(src):
    """Implement the data operation in this experiment.

    Args:
        src: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    p = H / 'EVAL_REFERENCE.json'
    need(sha(p.read_bytes()) == REFHASH, 'REFERENCE_DRIFT')
    e = load(p)
    rows, imgs, gt, mask = loader.load(src, H / 'PRD32_1126_V98_METRIC_RECONCILIATION_RESULTS.zip')
    by = {r['target']: r for r in e}
    need(len(by) == len(e) == 171 and set(by) == {'|'.join(api.key(r)) for r in rows}, 'TARGET_DRIFT')
    with zipfile.ZipFile(H / 'PRD32_1126_V98_METRIC_RECONCILIATION_RESULTS.zip') as z:
        sc = {r['target']: r['fields'] for r in json.loads(z.read('V98_SCORE_ROWS.json')) if r['arm'] == 'A'}
    for k, r in by.items():
        need(r['historical_scores'] == sc[k], 'BASELINE_SCORE_DRIFT:' + k)
        need(r['gt_category'] == gt[tuple(k.split('|'))]['gt_category'], 'GT_DRIFT')
    need(sum((v == '1' for r in e for v in r['historical_scores'].values())) == 447, 'BASELINE_COUNT')
    need(sum((v != 'NA' for r in e for v in r['historical_scores'].values())) == 575, 'DENOMINATOR')
    return (rows, imgs, by)

def payload(model, im):
    """Build the request body for the declared inference arm.

    Args:
        model: Model object or model identifier used by the current operation.
        im: Image input.

    Returns:
        mapping. See the branches below for exact values."""
    return {'model': model, 'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(im).decode()}}, {'type': 'text', 'text': USER}]}], 'temperature': 0, 'top_p': 1, 'max_tokens': 256, 'stream': False}

def parse(s):
    """Parse and validate the returned structured data according to the local schema.

    Args:
        s: Input to the operation; see its use in the implementation. Accesses: .strip, .startswith, .endswith, .split.

    Returns:
        `x`. See the branches below for exact values."""
    s = s.strip()
    if s.startswith('```') and s.endswith('```'):
        s = s.split('\n', 1)[1][:-3].strip()

    def unique(ps):
        """Build a keyed index and reject ambiguous duplicate identities.

        Args:
            ps: Input to the operation; see its use in the implementation.

        Returns:
            `d`. See the branches below for exact values."""
        d = {}
        for k, v in ps:
            need(k not in d, 'DUPLICATE')
            d[k] = v
        return d
    x = json.loads(s, object_pairs_hook=unique)
    need(isinstance(x, dict) and set(x) == {'category', *SLOTS}, 'SCHEMA')
    need(x['category'] is None or x['category'] in api.CATS, 'CATEGORY')
    for k in SLOTS:
        v = x[k]
        need(v is None or (isinstance(v, str) and bool(v.strip()) and (len(v.strip()) <= 48) and ('\n' not in v)), 'SLOT_TYPE:' + k)
        if isinstance(v, str):
            x[k] = None if v.strip().lower() in NEUTRAL else v.strip()
    return x

def fuse(old, x):
    """Implement the fuse operation in this experiment.

    Args:
        old: Input to the operation; see its use in the implementation. Accesses: ['visible_design'], ['category'].
        x: Input to the operation; see its use in the implementation. Accesses: ['category'].

    Returns:
        3-element tuple. See the branches below for exact values."""
    if x is None:
        return (old['visible_design'], 'PARSE_FALLBACK', [])
    if x['category'] is None or x['category'] != old['category']:
        return (old['visible_design'], 'CATEGORY_DISAGREE', [])
    if x['category'] in TAIL:
        keys = ('silhouette', 'closure', 'construction', 'object_details')
    elif x['category'] in ('pants', 'skirt'):
        keys = ('waist', 'hem_length', 'silhouette', 'closure', 'construction')
    else:
        keys = SLOTS[:-1]
    tags = []
    used = []
    for k in keys:
        v = x[k]
        if v and v not in tags:
            tags.append(v)
            used.append(k)
    if not tags:
        return (old['visible_design'], 'NO_VISIBLE_SLOTS', [])
    new = '、'.join(tags)
    return (new, 'UNCHANGED' if new == old['visible_design'] else 'STRUCTURED_REPLACE', used)

def infer(m, im, old, r, timeout):
    """Run the configured inference operation and collect its output.

    Args:
        m: Failure message or metric input, as used below.
        im: Image input.
        old: Input to the operation; see its use in the implementation.
        r: Input to the operation; see its use in the implementation. Accesses: ['image_sha256'].
        timeout: Request timeout in seconds.

    Returns:
        result of dict. See the branches below for exact values."""
    p = payload(m, im)
    t = time.perf_counter()
    raw = ''
    x = None
    error = None
    parse_error = None
    usage = {}
    finish = None
    try:
        q = api.call('/chat/completions', p, timeout)
        c = q['choices'][0]
        raw = c['message']['content'] or ''
        finish = c.get('finish_reason')
        usage = q.get('usage', {})
    except Exception as exc:
        error = type(exc).__name__ + ':' + str(exc)[:180]
    ms = (time.perf_counter() - t) * 1000
    if error is None:
        try:
            x = parse(raw)
        except Exception as exc:
            parse_error = type(exc).__name__ + ':' + str(exc)[:100]
    new, reason, used = fuse(old, x)
    return dict(target='|'.join(api.key(r)), image_sha256=r['image_sha256'], request_sha256=sha(json.dumps(p, sort_keys=True, ensure_ascii=False).encode()), raw=raw, parsed=x, error=error, parse_error=parse_error, finish_reason=finish, usage=usage, http_ms=ms, candidate_design=new, reason=reason, used_slots=used)
REVIEW_FIELDS = ['target', 'image_file', 'gt_category', 'reference_design', 'X_output_json', 'Y_output_json', 'X_score', 'Y_score', 'notes']

def review_rows(by, runs):
    """Implement the review rows operation in this experiment.

    Args:
        by: Input to the operation; see its use in the implementation.
        runs: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    rng = random.Random(20261127)
    review = []
    key = {}
    for x in runs:
        t = x['target']
        r = by[t]
        old = r['historical_prediction']['visible_design']
        new = x['candidate_design']
        if old == new or r['historical_scores']['visible_design'] == 'NA':
            continue
        arms = ['A', 'B']
        rng.shuffle(arms)
        vals = {'A': old, 'B': new}
        key[t] = dict(zip('XY', arms))
        review.append(dict(target=t, image_file=x['image_sha256'] + '.jpg', gt_category=r['gt_category'], reference_design=r['reference']['visible_design'], X_output_json=json.dumps(vals[arms[0]], ensure_ascii=False), Y_output_json=json.dumps(vals[arms[1]], ensure_ascii=False), X_score='', Y_score='', notes=''))
    return (review, key)

def metrics(by, runs, confirmed=None):
    """Implement the metrics operation in this experiment.

    Args:
        by: Input to the operation; see its use in the implementation. Accesses: .items, .values.
        runs: Input to the operation; see its use in the implementation.
        confirmed: Input to the operation; see its use in the implementation. Accesses: .get.

    Returns:
        2-element tuple. See the branches below for exact values."""
    confirmed = confirmed or {}
    ix = {r['target']: r for r in runs}
    need(len(ix) == len(runs) == 171 and set(ix) == set(by), 'RUN_COUNT')
    led = []
    for t, r in by.items():
        for f in F:
            a = r['historical_scores'][f]
            if a == 'NA':
                continue
            changed = f == 'visible_design' and ix[t]['candidate_design'] != r['historical_prediction'][f]
            v = confirmed.get(t) if changed else int(a)
            led.append(dict(target=t, category=r['gt_category'], field=f, A=int(a), B=v, changed=changed, covered=ix[t]['parsed'] is not None if f == 'visible_design' else False))
    need(len(led) == 575, 'DENOMINATOR')
    out = []
    for cat in ('ALL', *sorted({r['gt_category'] for r in by.values()})):
        for f in ('ALL', *F):
            rs = [r for r in led if (cat == 'ALL' or cat == r['category']) and (f == 'ALL' or f == r['field'])]
            n = len(rs)
            a = sum((r['A'] for r in rs))
            lo = sum((r['B'] == 1 for r in rs))
            u = sum((r['B'] is None for r in rs))
            out.append(dict(category=cat, field=f, n=n, A_correct=a, B_lower=lo, B_upper=lo + u, unknown=u, changed=sum((r['changed'] for r in rs)), confirmed_fixes=sum((r['A'] == 0 and r['B'] == 1 for r in rs)), confirmed_regressions=sum((r['A'] == 1 and r['B'] == 0 for r in rs)), possible_fixes=sum((r['A'] == 0 and r['B'] is None for r in rs)), possible_regressions=sum((r['A'] == 1 and r['B'] is None for r in rs)), A_pct=100 * a / n if n else None, B_lower_pct=100 * lo / n if n else None, B_upper_pct=100 * (lo + u) / n if n else None))
    tail = [r for r in out if r['category'] in TAIL and r['field'] in F]
    total = out[0]
    status = 'REVIEW_REQUIRED' if total['unknown'] else 'DEV_SCORED_NOT_ACCEPTANCE'
    return (out, dict(status=status, total=total, tail_possible_regression=any((r['possible_regressions'] for r in tail)), tail_confirmed_regression=any((r['confirmed_regressions'] for r in tail)), tail_insufficient_support=any((r['n'] < 20 for r in tail)), production_allowed=False, holdout_reads=0, baseline_historical=True))

def selftest(rows, imgs, by):
    """Run the module’s embedded checks; passing is not full GPU regression.

    Args:
        rows: Input to the operation; see its use in the implementation. Accesses: [0].
        imgs: Input to the operation; see its use in the implementation.
        by: Input to the operation; see its use in the implementation. Accesses: .items.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    x = {k: None for k in SLOTS}
    x.update(category='dress', sleeve_strap='无袖、宽肩带', waist='收腰', hem_length='外扩裙摆')
    x = parse(json.dumps(x, ensure_ascii=False))
    old = {'category': 'dress', 'visible_design': '无'}
    need(fuse(old, x)[0] == '无袖、宽肩带、收腰、外扩裙摆', 'FUSE')
    need(fuse({'category': 'top', 'visible_design': '圆领'}, x)[0] == '圆领', 'CATEGORY_GUARD')
    need(fuse(old, None)[0] == '无', 'PARSE_FALLBACK')
    x = {k: None for k in SLOTS} | {'category': 'dress'}
    need(fuse(old, x)[0] == '无', 'NULL_FALLBACK')
    try:
        parse('{"category":"dress","category":"top"}')
    except RuntimeError:
        pass
    else:
        raise RuntimeError('DUPLICATE_ESCAPE')
    p = payload('test', imgs[api.key(rows[0])])
    need(set(p) == {'model', 'messages', 'temperature', 'top_p', 'max_tokens', 'stream'}, 'PAYLOAD_FIELDS')
    need(p['messages'][1]['content'][1]['text'] == USER, 'PAYLOAD_DRIFT')
    rs = [dict(target=t, image_sha256='test', parsed={}, candidate_design=r['historical_prediction']['visible_design']) for t, r in by.items()]
    _, s = metrics(by, rs)
    need(s['total']['B_lower'] == 447 and s['total']['unknown'] == 0, 'REPLAY')
    k = next((t for t, r in by.items() if r['historical_scores']['visible_design'] == '0'))
    next((r for r in rs if r['target'] == k))['candidate_design'] = '测试候选'
    _, s = metrics(by, rs)
    need(s['total']['B_upper'] == 448 and s['total']['unknown'] == 1, 'BOUNDS')
    review, mp = review_rows(by, rs)
    need(len(review) == 1 and set(mp[k].values()) == {'A', 'B'}, 'REVIEW')
    _, s = metrics(by, rs, {k: 1})
    need(s['total']['B_lower'] == 448, 'CONFIRMED_FIX')
    print('V124_SELFTEST_PASS: 171 targets, 575 locked fields, replay, schema, category guard, review and bounds')

def pack(out, dest, names):
    """Package the designated experiment outputs for local review or transfer.

    Args:
        out: Input to the operation; see its use in the implementation.
        dest: Input to the operation; see its use in the implementation. Accesses: .with_suffix, .parent, .exists.
        names: Input to the operation; see its use in the implementation."""
    need(not dest.exists(), 'RESULT_EXISTS:' + str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    need(not tmp.exists(), 'TMP_EXISTS')
    with zipfile.ZipFile(tmp, 'x', zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(out / n, n)
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'CRC')
    tmp.replace(dest)
    print('UPLOAD:', dest)

def live(a, rows, imgs, by):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .out, .confirm_data_authorization, .confirm_local_model, .allow_live_gpu, .timeout.
        rows: Input to the operation; see its use in the implementation.
        imgs: Input to the operation; see its use in the implementation.
        by: Input to the operation; see its use in the implementation. Accesses: .values."""
    need(a.confirm_data_authorization and a.confirm_local_model and a.allow_live_gpu, 'CONFIRMATION_REQUIRED')
    m = api.model_id()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    need(not any(out.iterdir()), 'OUTPUT_EXISTS')
    runs = []
    dump(out / 'RUN_CONFIG.json', dict(model=m, scope='DEV_ONLY_HISTORICAL_REPLAY', targets=171, planned_calls=171, max_tokens=256, temperature=0, holdout_reads=0, production_allowed=False, structured_slots=SLOTS, system=SYSTEM, user=USER))
    try:
        for i, r in enumerate(rows):
            if i % 20 == 0:
                need(api.model_id() == m, 'MODEL_CHANGED')
            t = '|'.join(api.key(r))
            x = infer(m, imgs[api.key(r)], by[t]['historical_prediction'], r, a.timeout)
            runs.append(x)
            dump(out / 'RUNS_LOCAL_ONLY.json', runs)
            print(i + 1, '/171', x['reason'], round(x['http_ms'], 1), x['error'], x['parse_error'], flush=True)
            need(x['error'] is None, 'HTTP_ERROR')
        need(api.model_id() == m, 'MODEL_CHANGED')
        review, mp = review_rows(by, runs)
        writecsv(out / 'V124_BLIND_REVIEW.csv', review, REVIEW_FIELDS)
        dump(out / 'ARM_KEY_LOCAL_ONLY.json', mp)
        stats, s = metrics(by, runs)
        writecsv(out / 'BY_CATEGORY_FIELD_BOUNDS.csv', stats)
        tm = sorted((r['http_ms'] for r in runs))
        s.update(model_calls=len(runs), valid_schema=sum((r['parsed'] is not None for r in runs)), mean_request_ms=statistics.mean(tm), p95_request_ms=tm[math.ceil(0.95 * len(tm)) - 1], reasons=dict(collections.Counter((r['reason'] for r in runs))), slot_nonnull={k: sum((r['parsed'] is not None and r['parsed'][k] is not None for r in runs)) for k in SLOTS}, changed_targets=sum((r['candidate_design'] != by[r['target']]['historical_prediction']['visible_design'] for r in runs)), coverage_by_category={c: {'targets': sum((r['gt_category'] == c for r in by.values())), 'valid_schema': sum((by[r['target']]['gt_category'] == c and r['parsed'] is not None for r in runs)), 'category_agreement': sum((by[r['target']]['gt_category'] == c and r['parsed'] is not None and (r['parsed']['category'] is not None) and (r['parsed']['category'] == by[r['target']]['historical_prediction']['category']) for r in runs)), 'changed': sum((by[r['target']]['gt_category'] == c and r['candidate_design'] != by[r['target']]['historical_prediction']['visible_design'] for r in runs)), 'A_design_nonnull': sum((r['gt_category'] == c and r['historical_prediction']['visible_design'] is not None for r in by.values())), 'B_design_nonnull': sum((by[r['target']]['gt_category'] == c and r['candidate_design'] is not None for r in runs))} for c in sorted({r['gt_category'] for r in by.values()})}, reference_sha256=REFHASH, notes=['Historical baseline; not contemporaneous A/B.', 'Request latency is incremental VLM pass, not end-to-end.', 'Category agreement is not category correctness.', 'Other fields frozen; copy not regenerated.', 'Blind review changed eligible design only; baseline scores remain locked.'])
        dump(out / 'SUMMARY.json', s)
        pack(out, a.result_dir / (NAME + '_RESULTS.zip'), ['RUN_CONFIG.json', 'SUMMARY.json', 'BY_CATEGORY_FIELD_BOUNDS.csv', 'V124_BLIND_REVIEW.csv'])
    except BaseException as exc:
        dump(out / 'FAILURE.json', dict(error=str(exc), completed=len(runs)))
        raise

def score(a, by):
    """Apply the experiment’s scoring procedure to the recorded predictions or review evidence.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .out, .review, .result_dir.
        by: Input to the operation; see its use in the implementation."""
    need(a.review is not None, 'REVIEW_REQUIRED')
    out = a.out
    runs = load(out / 'RUNS_LOCAL_ONLY.json')
    expected, mp = review_rows(by, runs)
    need(mp == load(out / 'ARM_KEY_LOCAL_ONLY.json'), 'ARM_DRIFT')
    ex = {r['target']: r for r in expected}
    rr = list(csv.DictReader(a.review.open(encoding='utf-8-sig')))
    need(len(rr) == len(ex) == len({r['target'] for r in rr}), 'REVIEW_COUNT')
    confirmed = {}
    disagreements = []
    for r in rr:
        t = r['target']
        need(t in ex, 'REVIEW_TARGET')
        need(all((r[k] == str(ex[t][k]) for k in REVIEW_FIELDS[:6])), 'REVIEW_DRIFT')
        need(r['X_score'] in ('0', '1') and r['Y_score'] in ('0', '1'), 'UNSCORED')
        b = next((l for l, v in mp[t].items() if v == 'B'))
        old = next((l for l, v in mp[t].items() if v == 'A'))
        confirmed[t] = int(r[b + '_score'])
        if r[old + '_score'] != by[t]['historical_scores']['visible_design']:
            disagreements.append(t)
    stats, s = metrics(by, runs, confirmed)
    s['historical_A_review_disagreements'] = disagreements
    s['gate_status'] = 'REVIEW_PROTOCOL_DISAGREEMENT' if disagreements else 'DEV_CANDIDATE_REQUIRES_HOLDOUT' if s['total']['B_lower'] > 447 and (not s['tail_confirmed_regression']) else 'HOLD'
    writecsv(out / 'BY_CATEGORY_FIELD_SCORED.csv', stats)
    dump(out / 'SCORED_SUMMARY.json', s)
    pack(out, a.result_dir / (NAME + '_SCORED_RESULTS.zip'), ['SCORED_SUMMARY.json', 'BY_CATEGORY_FIELD_SCORED.csv', 'SUMMARY.json'])

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'live', 'score'])
    p.add_argument('--source', type=Path, default=Path('/workspace/PRD32_1126_V96_TAGS_COPY_AB'))
    p.add_argument('--out', type=Path, default=H / 'output')
    p.add_argument('--result-dir', type=Path, default=Path('/workspace/00_PRD_LATEST/by_name'))
    p.add_argument('--review', type=Path)
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    if not a.source.exists() and a.source.with_suffix('.zip').is_file():
        a.source = a.source.with_suffix('.zip')
    rows, imgs, by = data(a.source)
    selftest(rows, imgs, by)
    if a.phase == 'preflight':
        need(a.confirm_local_model and a.confirm_data_authorization, 'CONFIRMATION_REQUIRED')
        print('V124_PREFLIGHT_PASS', api.model_id())
    elif a.phase == 'live':
        live(a, rows, imgs, by)
    elif a.phase == 'score':
        need(a.confirm_data_authorization, 'CONFIRMATION_REQUIRED')
        score(a, by)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L52: old is prediction only; no GT/score. category equality is a conservative guard, not correctness proof.
