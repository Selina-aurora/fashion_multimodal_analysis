# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Independent candidate-pool audit and frozen full/ROI paired probe. Local only."""
import argparse, collections as C, csv, hashlib, io, json, math, random, time, zipfile
from pathlib import Path
from PIL import Image, ImageDraw
import frozen_api as api
H = Path(__file__).resolve().parent
NAME = H.name
ANN = 'f6af94fb8712bd8170a49c857e842e1227e6806c4f33f32340db0c849133e006'
MAN = 'a32757171bd4231a272dd2d9053eb61c3a99862cc35819a32904d88c25078428'
PLAN = 'd9555ab781771135d39de3b01417fd187fc9f6cc44539e2d9eb2bebeda59b498'
MAP = {0: 'top', 1: 'top', 2: 'top', 3: 'outerwear', 4: 'outerwear', 5: 'top', 6: 'pants', 7: 'pants', 8: 'skirt', 9: 'outerwear', 10: 'dress', 12: 'outerwear', **{k: 'accessory' for k in [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25]}, 23: 'shoe', 24: 'bag'}
F = api.FIELDS[:4]
CATS = api.CATS
SEED = 'v142-val200-frozen-20261127'
N = 200
RESERVE = 500
LIMITS = ['Historical new_holdout status is not proof of zero prior exposure. User must verify logs and all training sources.', 'Exact SHA256 and dHash distance<=3 against known V67 train, V64 internal_val, DEV60; other historical training sources and product identity not verified.', 'Fashionpedia GT boxes: controlled attribute-stage probe only, not end-to-end acceptance.', 'A/B both use identical V140 prompt; not exact V98/V129 or V140 deployed pipeline reproduction.', 'Category mapping is a dataset proxy; semantic fields need blind visual review.', 'Final reserved set is not inferred or scored; no tuning on this evaluation.']

def need(ok, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        ok: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not ok:
        raise RuntimeError(msg)

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf-8-sig'))

def dump(p, x):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix.
        x: Input to the operation; see its use in the implementation."""
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    t.replace(p)

def checked(p, h):
    """Implement the checked operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .is_file, .read_bytes.
        h: Input to the operation; see its use in the implementation.

    Returns:
        result of read. See the branches below for exact values."""
    need(p.is_file(), 'MISSING:' + str(p))
    need(sha(p.read_bytes()) == h, 'HASH_DRIFT:' + str(p))
    return read(p)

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

def stable(h):
    """Implement the stable operation in this experiment.

    Args:
        h: Input to the operation; see its use in the implementation.

    Returns:
        result of sha. See the branches below for exact values."""
    return sha((SEED + ':' + h).encode())

def unique(rows, k):
    """Build a keyed index and reject ambiguous duplicate identities.

    Args:
        rows: Input to the operation; see its use in the implementation.
        k: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values."""
    d = {str(r[k]): r for r in rows}
    need(len(d) == len(rows), 'DUPLICATE:' + k)
    return d

def dh(b):
    """Implement the dh operation in this experiment.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        2-element tuple. See the branches below for exact values."""
    with Image.open(io.BytesIO(b)) as im:
        wh = im.size
        px = list(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return (sum((int(px[y * 9 + x] > px[y * 9 + x + 1]) << y * 8 + x for y in range(8) for x in range(8))), wh)

def near(v, others):
    """Implement the near operation in this experiment.

    Args:
        v: Input to the operation; see its use in the implementation.
        others: Input to the operation; see its use in the implementation.

    Returns:
        result of any. See the branches below for exact values."""
    return any(((v ^ o).bit_count() <= 3 for o in others))

def split_pool(pool, excluded):
    """Partition candidate records according to the experiment’s split procedure.

    Args:
        pool: Input to the operation; see its use in the implementation.
        excluded: Input to the operation; see its use in the implementation. Accesses: .values.

    Returns:
        3-element tuple. See the branches below for exact values."""
    kept = []
    finger = []
    drops = C.Counter()
    for r in sorted(pool, key=lambda r: stable(r['image_sha256'])):
        h = r['image_sha256']
        v = r['fingerprint']
        if h in excluded:
            drops['exact_known_overlap'] += 1
            continue
        if near(v, excluded.values()):
            drops['near_known_overlap'] += 1
            continue
        if near(v, finger):
            drops['near_holdout_duplicate'] += 1
            continue
        kept.append(r)
        finger.append(v)
    return (kept[:N], kept[N:], drops)

def bbox(x, wh):
    """Derive or validate the bounding box using the local coordinate convention.

    Args:
        x: Input to the operation; see its use in the implementation.
        wh: Input to the operation; see its use in the implementation.

    Returns:
        None, computed result. See the branches below for exact values."""
    try:
        l, t, w, h = x
        W, Hh = wh
        if not all((math.isfinite(v) for v in x)) or w <= 0 or h <= 0:
            return None
        b = [max(0, math.floor(l)), max(0, math.floor(t)), min(W, math.ceil(l + w)), min(Hh, math.ceil(t + h))]
        return b if b[0] < b[2] and b[1] < b[3] else None
    except (TypeError, ValueError, OverflowError):
        return None

def members(z):
    """Implement the members operation in this experiment.

    Args:
        z: Input to the operation; see its use in the implementation. Accesses: .namelist.

    Returns:
        `m`. See the branches below for exact values."""
    m = C.defaultdict(list)
    for n in z.namelist():
        if Path(n).suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
            m[Path(n).name].append(n)
    return m

def pack(a, suffix, files):
    """Package the designated experiment outputs for local review or transfer.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .result_dir, .out.
        suffix: Input to the operation; see its use in the implementation.
        files: Input to the operation; see its use in the implementation."""
    a.result_dir.mkdir(parents=True, exist_ok=True)
    p = a.result_dir / (NAME + '_' + suffix + '_RESULTS.zip')
    need(not p.exists(), 'PRESERVE_RESULT:' + str(p))
    tmp = p.with_suffix('.tmp')
    need(not tmp.exists(), 'PRESERVE_TMP')
    with zipfile.ZipFile(tmp, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(a.out / f, f)
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    tmp.replace(p)
    print('RESULT', p, flush=True)

def audit(a):
    """Inspect the relevant evidence and produce diagnostics without claiming acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .annotations, .plan, .archive, .out, .manifest."""
    need(not a.out.exists(), 'PRESERVE_OUTPUT')
    need(not (a.result_dir / (NAME + '_AUDIT_RESULTS.zip')).exists(), 'PRESERVE_RESULT')
    d = checked(a.annotations, ANN)
    m = unique(checked(a.manifest, MAN)['images'], 'image_id')
    plan = checked(a.plan, PLAN)['records']
    ims = unique(d['images'], 'id')
    ann = unique(d['annotations'], 'id')
    dev = set(read(H / 'DEV171_HASHES.json'))
    val = {r['image_sha256'] for r in plan if r['split'] == 'internal_val'}
    train = {r['image_sha256'] for r in m.values() if r['split'] == 'new_train'}
    hold = {r['image_sha256'] for r in m.values() if r['split'] == 'new_holdout'}
    need(len(train) == 4351 and len(hold) == 768 and (len(dev) == 60) and (len(val) == 558), 'HISTORICAL_COUNTS_DRIFT')
    need(not train & hold, 'TRAIN_HOLDOUT_EXACT_OVERLAP')
    excluded_hash = train | dev | val
    excluded = {}
    pool = []
    bad = []
    by = C.defaultdict(list)
    seen = set()
    for x in ann.values():
        if int(x['category_id']) in MAP:
            by[str(x['image_id'])].append(x)
    with zipfile.ZipFile(a.archive) as z:
        paths = members(z)
        todo = [(i, r) for i, r in m.items() if r['image_sha256'] in excluded_hash | hold]
        for j, (i, r) in enumerate(todo):
            h = r['image_sha256']
            im = ims[i]
            ns = paths[Path(im['file_name']).name]
            need(len(ns) == 1, 'ARCHIVE_MEMBER:' + i)
            raw = z.read(ns[0])
            need(sha(raw) == h, 'IMAGE_HASH_DRIFT:' + i)
            f, wh = dh(raw)
            need(wh == (im['width'], im['height']), 'SIZE_DRIFT:' + i)
            if h in excluded_hash:
                excluded[h] = f
            if h in hold and h not in seen:
                seen.add(h)
                targets = []
                for x in sorted(by[i], key=lambda x: str(x['id'])):
                    b = bbox(x.get('bbox'), wh)
                    if b is None:
                        bad.append({'reason': 'invalid_bbox', 'category': MAP[int(x['category_id'])]})
                        continue
                    targets.append(dict(annotation_id=str(x['id']), bbox=b, category=MAP[int(x['category_id'])]))
                pool.append(dict(image_id=i, image_sha256=h, member=ns[0], size=list(wh), fingerprint=f, targets=targets))
            if (j + 1) % 250 == 0:
                print('AUDIT_FINGERPRINT', j + 1, '/', len(todo), flush=True)
    for h, p in read(H / 'DEV_PATHS.json').items():
        if h not in excluded_hash or h in excluded or (not Path(p).is_file()):
            continue
        raw = Path(p).read_bytes()
        need(sha(raw) == h, 'DEV_HASH_DRIFT')
        excluded[h] = dh(raw)[0]
    missing = excluded_hash - set(excluded)
    if missing:
        for p in a.dev_dir.rglob('*'):
            if not p.is_file() or p.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
                continue
            raw = p.read_bytes()
            h = sha(raw)
            if h in missing:
                excluded[h] = dh(raw)[0]
                missing.remove(h)
            if not missing:
                break
    need(seen == hold, 'HOLDOUT_FINGERPRINT_INCOMPLETE')
    need(not missing, 'KNOWN_EXCLUSION_FINGERPRINT_INCOMPLETE:' + str(len(missing)))
    empty = sum((not r['targets'] for r in pool))
    selected, reserve, drops = split_pool([r for r in pool if r['targets']], excluded)
    for j, r in enumerate(selected):
        r['review_image_id'] = 'E%04d' % (j + 1)
        for k, t in enumerate(r['targets']):
            t['target_id'] = r['review_image_id'] + '_%02d' % (k + 1)

    def stats(rr):
        """Compute statistics for the supplied evaluation records.

        Args:
            rr: Evaluation or output records.

        Returns:
            mapping. See the branches below for exact values."""
        count = C.Counter((t['category'] for r in rr for t in r['targets']))
        images = C.Counter((c for r in rr for c in {t['category'] for t in r['targets']}))
        return {'images': len(rr), 'instances': sum(count.values()), 'instances_by_category': {c: count[c] for c in CATS}, 'images_by_category': {c: images[c] for c in CATS}}
    su = dict(status='POOL_READY_PROVENANCE_CONFIRMATION_REQUIRED' if len(selected) == N else 'INSUFFICIENT_POOL', historical_holdout_images=len(hold), known_exclusion_unique_images=len(excluded), dropped=dict(drops), empty_mapped_images=empty, invalid_boxes=len(bad), selected=stats(selected), reserve=stats(reserve), validation_image_gap=max(0, N - len(selected)), final_reserve_image_gap=max(0, RESERVE - len(reserve)), validation_target_gap_to_1500=max(0, 1500 - stats(selected)['instances']), reserve_target_gap_to_1500=max(0, 1500 - stats(reserve)['instances']), validation_tail_gap_to_100={c: max(0, 100 - stats(selected)['instances_by_category'][c]) for c in ('shoe', 'bag', 'accessory')}, reserve_tail_gap_to_100={c: max(0, 100 - stats(reserve)['instances_by_category'][c]) for c in ('shoe', 'bag', 'accessory')}, model_calls=0, semantic_gt_ready=False, production_allowed=False, limitations=LIMITS)
    a.out.mkdir(parents=True)
    dump(a.out / 'SUMMARY.json', su)
    dump(a.out / 'LOCAL_ONLY_SELECTION.json', selected)
    dump(a.out / 'LOCAL_ONLY_RESERVE.json', reserve)
    dump(a.out / 'LOCK.json', {'selected': sha((a.out / 'LOCAL_ONLY_SELECTION.json').read_bytes()), 'reserve': sha((a.out / 'LOCAL_ONLY_RESERVE.json').read_bytes()), 'api': sha((H / 'frozen_api.py').read_bytes()), 'script': sha(Path(__file__).read_bytes())})
    pack(a, 'AUDIT', ['SUMMARY.json'])
    print(json.dumps(su, ensure_ascii=False), flush=True)

def verified(a):
    """Implement the verified operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .out.

    Returns:
        `r`. See the branches below for exact values."""
    l = read(a.out / 'LOCK.json')
    need(sha((a.out / 'LOCAL_ONLY_SELECTION.json').read_bytes()) == l['selected'] and sha((a.out / 'LOCAL_ONLY_RESERVE.json').read_bytes()) == l['reserve'], 'SELECTION_DRIFT')
    need(sha((H / 'frozen_api.py').read_bytes()) == l['api'] and sha(Path(__file__).read_bytes()) == l['script'], 'PROTOCOL_DRIFT')
    r = read(a.out / 'LOCAL_ONLY_SELECTION.json')
    need(len(r) == N, 'NOT_VAL200')
    return r

def views(im, b):
    """Implement the views operation in this experiment.

    Args:
        im: Image input. Accesses: .size, .copy.
        b: Second operand or bounding-box input, as used below.

    Returns:
        mapping. See the branches below for exact values."""
    x, y, X, Y = b
    w, h = im.size
    dx = 0.1 * (X - x)
    dy = 0.1 * (Y - y)
    bb = [max(0, math.floor(x - dx)), max(0, math.floor(y - dy)), min(w, math.ceil(X + dx)), min(h, math.ceil(Y + dy))]
    mark = im.copy()
    ImageDraw.Draw(mark).rectangle((x, y, X - 1, Y - 1), outline=(255, 0, 0), width=max(2, min(im.size) // 180))
    return {'A': mark, 'B': mark.crop(bb)}

def infer(model, im, timeout):
    """Run the configured inference operation and collect its output.

    Args:
        model: Model object or model identifier used by the current operation.
        im: Image input. Accesses: .save.
        timeout: Request timeout in seconds.

    Returns:
        `r`. See the branches below for exact values."""
    import base64
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    p = api.payload(model, {}, buf.getvalue(), 'A')
    p['messages'][1]['content'][0]['image_url']['url'] = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    start = time.perf_counter()
    r = {'parsed': None, 'error': None, 'request_sha256': sha(json.dumps(p, sort_keys=True, ensure_ascii=False).encode())}
    try:
        q = api.call('/chat/completions', p, timeout)
        r['parsed'] = api.parse(q['choices'][0]['message']['content'] or '')
    except Exception as e:
        r['error'] = type(e).__name__ + ':' + str(e)[:120]
    r['http_ms'] = (time.perf_counter() - start) * 1000
    return r

def summarize(rows):
    """Aggregate per-record evidence using this experiment’s grouping rules.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""

    def calc(q):
        """Implement the calc operation in this experiment.

        Args:
            q: Input to the operation; see its use in the implementation.

        Returns:
            result of dict. See the branches below for exact values."""
        n = len(q)
        A = sum((r['A'] == 1 for r in q))
        B = sum((r['B'] == 1 for r in q))
        fix = sum((r['A'] == 0 and r['B'] == 1 for r in q))
        reg = sum((r['A'] == 1 and r['B'] == 0 for r in q))
        return dict(n=n, A_correct=A, B_correct=B, A_accuracy=A / n if n else None, B_accuracy=B / n if n else None, fixes=fix, regressions=reg, net=fix - reg)
    by = C.defaultdict(list)
    for r in rows:
        by[r['image_id']].append(r)
    result = calc(rows)
    groups = [(len(q), sum((r['B'] - r['A'] for r in q))) for q in by.values()]
    boot = []
    rng = random.Random(20261127)
    if groups:
        for _ in range(3000):
            sample = rng.choices(groups, k=len(groups))
            boot.append(sum((b for _, b in sample)) / sum((n for n, _ in sample)))
        boot.sort()
        result['paired_image_bootstrap_delta_95CI'] = [boot[75], boot[2924]]
    else:
        result['paired_image_bootstrap_delta_95CI'] = None
    result['image_clusters'] = len(groups)
    return {'overall': result, 'by_category': {c: calc([r for r in rows if r['category'] == c]) for c in CATS}, 'by_field': {f: calc([r for r in rows if r['field'] == f]) for f in F}}

def prepare(a):
    """Prepare the experiment inputs and output artifacts before the requested phase.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .out, .archive."""
    r = verified(a)
    need(not (a.out / 'LOCAL_ONLY_REFERENCE_TEMPLATE.csv').exists(), 'PRESERVE_REFERENCE')
    need(not (a.out / 'RUNS_LOCAL_ONLY.json').exists(), 'PREDICTIONS_ALREADY_EXIST')
    picdir = a.out / 'LOCAL_ONLY_REVIEW_IMAGES'
    picdir.mkdir(exist_ok=False)
    rows = []
    with zipfile.ZipFile(a.archive) as z:
        for row in r:
            raw = z.read(row['member'])
            need(sha(raw) == row['image_sha256'], 'IMAGE_DRIFT')
            im = Image.open(io.BytesIO(raw)).convert('RGB')
            need(list(im.size) == row['size'], 'SIZE_DRIFT')
            for t in row['targets']:
                tid = t['target_id']
                views(im, t['bbox'])['A'].save(picdir / (tid + '.jpg'), quality=92)
                rows.append(dict(target=tid, image_file=tid + '.jpg', reference_category=t['category'], **{f + '_reference': '' for f in F[1:]}, notes=''))
    table(a.out / 'LOCAL_ONLY_REFERENCE_TEMPLATE.csv', rows, list(rows[0]))
    print('REFERENCE_TEMPLATE', a.out / 'LOCAL_ONLY_REFERENCE_TEMPLATE.csv', 'TARGETS', len(rows), flush=True)

def lock_reference(a):
    """Implement the lock reference operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .confirm_blind_review, .out, .review."""
    verified(a)
    need(a.review is not None and a.confirm_blind_review, 'REFERENCE_REVIEW_CONFIRM_REQUIRED')
    need(not (a.out / 'RUNS_LOCAL_ONLY.json').exists(), 'PREDICTIONS_ALREADY_EXIST')
    need(not (a.out / 'LOCAL_ONLY_REFERENCE_LOCK.json').exists(), 'PRESERVE_REFERENCE_LOCK')
    expected = unique(list(csv.DictReader((a.out / 'LOCAL_ONLY_REFERENCE_TEMPLATE.csv').open(encoding='utf-8-sig'))), 'target')
    got = unique(list(csv.DictReader(a.review.open(encoding='utf-8-sig'))), 'target')
    need(set(got) == set(expected), 'REFERENCE_SCOPE')
    for tid, r in got.items():
        need(all((r[k] == expected[tid][k] for k in ('target', 'image_file', 'reference_category'))), 'REFERENCE_ID_DRIFT')
        need(all((r[f + '_reference'].strip() for f in F[1:])), 'REFERENCE_BLANK:' + tid)
    dump(a.out / 'LOCAL_ONLY_REFERENCE_LOCK.json', got)
    dump(a.out / 'REFERENCE_HASH.json', {'sha256': sha((a.out / 'LOCAL_ONLY_REFERENCE_LOCK.json').read_bytes())})
    print('REFERENCE_LOCKED', len(got), flush=True)

def locked_reference(a):
    """Implement the locked reference operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .out.

    Returns:
        result of read. See the branches below for exact values."""
    p = a.out / 'LOCAL_ONLY_REFERENCE_LOCK.json'
    need(p.is_file(), 'LOCK_REFERENCE_BEFORE_LIVE')
    need(sha(p.read_bytes()) == read(a.out / 'REFERENCE_HASH.json')['sha256'], 'REFERENCE_DRIFT')
    return read(p)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .confirm_holdout_unexposed, .confirm_local_model, .archive, .out, .result_dir."""
    need(a.confirm_holdout_unexposed and a.confirm_local_model, 'CONFIRM_PROVENANCE_AND_LOCAL_MODEL_REQUIRED')
    r = verified(a)
    refs = locked_reference(a)
    need(not (a.out / 'RUNS_LOCAL_ONLY.json').exists(), 'PRESERVE_LIVE_OUTPUT')
    need(not (a.result_dir / (NAME + '_LIVE_RESULTS.zip')).exists(), 'PRESERVE_RESULT')
    model = api.model_id()
    runs = []
    sc = []
    blind = []
    keys = {}
    rng = random.Random(20261127)
    k = 0
    total = sum((len(im['targets']) for im in r))
    with zipfile.ZipFile(a.archive) as z:
        for row in r:
            raw = z.read(row['member'])
            need(sha(raw) == row['image_sha256'], 'IMAGE_DRIFT')
            im = Image.open(io.BytesIO(raw)).convert('RGB')
            need(list(im.size) == row['size'], 'SIZE_DRIFT')
            for t in row['targets']:
                v = views(im, t['bbox'])
                tid = t['target_id']
                x = {'target': tid, 'image_id': row['review_image_id'], 'category': t['category']}
                for arm in 'AB' if k % 2 == 0 else 'BA':
                    x[arm] = infer(model, v[arm], a.timeout)
                runs.append(x)
                sc.append(dict(target=tid, image_id=row['review_image_id'], category=t['category'], field='category', **{arm: int((x[arm]['parsed'] or {}).get('category') == t['category']) for arm in 'AB'}))
                order = list('AB')
                rng.shuffle(order)
                keys[tid] = dict(zip('XY', order))
                b = dict(target=tid, image_file=tid + '.jpg', reference_category=t['category'])
                for q, arm in keys[tid].items():
                    p = x[arm]['parsed'] or {}
                    b[q + '_prediction'] = json.dumps({f: p.get(f) for f in F}, ensure_ascii=False)
                    b.update({q + '_' + f + '_score': '' for f in F[1:]})
                b.update({f + '_reference': refs[tid][f + '_reference'] for f in F[1:]})
                b['notes'] = ''
                blind.append(b)
                k += 1
                dump(a.out / 'RUNS_LOCAL_ONLY.json', runs)
                print('LIVE', k, '/', total, [(arm, x[arm]['error']) for arm in 'AB'], flush=True)
    need(api.model_id() == model, 'MODEL_CHANGED')
    dump(a.out / 'LOCAL_ONLY_ARM_KEY.json', keys)
    table(a.out / 'LOCAL_ONLY_BLIND_REVIEW.csv', blind, list(blind[0]))
    dump(a.out / 'CATEGORY_ROWS_LOCAL_ONLY.json', sc)
    su = dict(status='BLIND_SEMANTIC_REVIEW_REQUIRED', model=model, images=len(r), targets=total, model_calls=2 * total, valid_json={arm: sum((x[arm]['parsed'] is not None for x in runs)) for arm in 'AB'}, category_proxy=summarize(sc), semantic_scores=None, production_allowed=False, limitations=LIMITS)
    dump(a.out / 'LIVE_SUMMARY.json', su)
    pack(a, 'LIVE', ['LIVE_SUMMARY.json'])
    print(json.dumps(su, ensure_ascii=False), flush=True)

def score(a):
    """Apply the experiment’s scoring procedure to the recorded predictions or review evidence.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .confirm_blind_review, .out, .review."""
    verified(a)
    refs = locked_reference(a)
    need(a.review is not None and a.confirm_blind_review, 'BLIND_REVIEW_CONFIRM_REQUIRED')
    expected = unique(list(csv.DictReader((a.out / 'LOCAL_ONLY_BLIND_REVIEW.csv').open(encoding='utf-8-sig'))), 'target')
    got = unique(list(csv.DictReader(a.review.open(encoding='utf-8-sig'))), 'target')
    need(set(got) == set(expected), 'REVIEW_SCOPE')
    keys = read(a.out / 'LOCAL_ONLY_ARM_KEY.json')
    base = read(a.out / 'CATEGORY_ROWS_LOCAL_ONLY.json')
    ix = {r['target']: r for r in base}
    rows = list(base)
    na = C.Counter()
    for tid, r in got.items():
        e = expected[tid]
        need(all((r[k] == e[k] for k in ('target', 'image_file', 'reference_category', 'X_prediction', 'Y_prediction'))), 'REVIEW_INPUT_DRIFT')
        for f in F[1:]:
            x, y = (r['X_' + f + '_score'].strip(), r['Y_' + f + '_score'].strip())
            ref = r[f + '_reference'].strip()
            need(x in ('0', '1', 'NA') and y in ('0', '1', 'NA'), 'UNSCORED_FIELD:' + tid + ':' + f)
            need(ref == refs[tid][f + '_reference'].strip(), 'LOCKED_REFERENCE_DRIFT:' + tid + ':' + f)
            need(bool(ref), 'REFERENCE_REQUIRED:' + tid + ':' + f)
            need((x == 'NA') == (y == 'NA'), 'ASYMMETRIC_NA')
            need(ref.upper() == 'NA' if x == 'NA' else ref.upper() != 'NA', 'NA_REFERENCE_MISMATCH')
            if x == 'NA':
                na[f] += 1
                continue
            for label, ss in [('X', x), ('Y', y)]:
                if json.loads(e[label + '_prediction']).get(f) is None:
                    need(ss == '0', 'NULL_PREDICTION_MUST_FAIL:' + tid + ':' + f)
            v = {keys[tid]['X']: int(x), keys[tid]['Y']: int(y)}
            rows.append(dict(target=tid, image_id=ix[tid]['image_id'], category=ix[tid]['category'], field=f, **v))
    stats = summarize(rows)
    n = stats['overall']['n']
    goal = math.ceil(0.9 * n)
    su = dict(status='CONTROLLED_HOLDOUT_PROBE_SCORED_NOT_ACCEPTANCE', stats=stats, na_exclusions=dict(na), target_correct_for_90pct=goal, A_gap=max(0, goal - stats['overall']['A_correct']), B_gap=max(0, goal - stats['overall']['B_correct']), production_allowed=False, limitations=LIMITS + ['NA only for truly unobservable/nonapplicable reference fields, never model abstentions.', 'Manual visual scoring required to follow pre-existing rubric; reviewer attestation is not automatic evidence of independence.'])
    dump(a.out / 'SCORED_SUMMARY.json', su)
    pack(a, 'SCORED', ['SCORED_SUMMARY.json'])
    print(json.dumps(su, ensure_ascii=False), flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    im = Image.new('RGB', (100, 100), 'white')
    b = io.BytesIO()
    im.save(b, format='PNG')
    need(dh(b.getvalue()) == (0, (100, 100)), 'DH')
    need(bbox([10, 10, 20, 30], (100, 100)) == [10, 10, 30, 40], 'BBOX')
    need(views(im, [10, 10, 30, 40])['B'].size == (24, 36), 'CROP')
    p = [dict(image_sha256='a', fingerprint=0), dict(image_sha256='b', fingerprint=2 ** 64 - 1)]
    s, r, d = split_pool(p, {'c': 0})
    need(len(s) == 1 and d['near_known_overlap'] == 1, 'DEDUPE')
    x = summarize([dict(image_id='1', category='top', field='category', A=0, B=1), dict(image_id='2', category='shoe', field='category', A=1, B=0)])
    need(x['overall']['net'] == 0 and x['overall']['fixes'] == 1 and (x['overall']['regressions'] == 1), 'PAIRED')
    print('V142_SELFTEST_PASS', flush=True)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'audit', 'prepare', 'lock-reference', 'live', 'score'], required=True)
    for k, v in {'annotations': '/workspace/fashion_data/raw/fashionpedia/annotations/instances_attributes_train2020.json', 'manifest': '/workspace/PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json', 'plan': '/workspace/PRD32_1125_V64_PATTERN_QUALITY_GATE/output/V64_SCREENED_PLAN.json', 'archive': '/workspace/fashion_data/raw/fashionpedia/train2020.zip', 'dev-dir': '/workspace/fashion_data/raw/train/train/image', 'out': str(H / 'output'), 'result-dir': '/workspace/00_PRD_LATEST/by_name'}.items():
        p.add_argument('--' + k, type=Path, default=Path(v))
    for k in ('confirm-data-authorization', 'confirm-holdout-unexposed', 'confirm-local-model', 'confirm-blind-review'):
        p.add_argument('--' + k, action='store_true')
    p.add_argument('--review', type=Path)
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    selftest()
    if a.phase == 'selftest':
        return
    need(a.confirm_data_authorization, 'AUTH_REQUIRED')
    {'audit': audit, 'prepare': prepare, 'lock-reference': lock_reference, 'live': live, 'score': score}[a.phase](a)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L35: Deterministic hash ordering; no labels/predictions used to select or replace images.
# Original L81: No image-level selection by prediction or difficulty; only minimum evaluability.
# Original L84: DEV and val outside the expansion manifest may need original image paths.
