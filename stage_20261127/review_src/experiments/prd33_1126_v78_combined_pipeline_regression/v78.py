# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V60 full visual HTTP pipeline: A default PNG, B PNG level 1, all else frozen."""
import argparse, hashlib, io, json, math, os, shutil, statistics, sys, time, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
O = H / 'output'
LEG = 'PRD33_1125_V60_DUAL_TIER_HTTP'
EXE = '/usr/local/miniconda3/envs/py312/bin/python'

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

def write(p, x):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix.
        x: Input to the operation; see its use in the implementation."""
    p = Path(p)
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    t.replace(p)

def digest(b):
    """Implement the digest operation in this experiment.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of digest. See the branches below for exact values."""
    return digest(Path(p).read_bytes())

def encode(im, w, h, arm):
    """Encode the supplied input using this module’s representation or model.

    Args:
        im: Image input. Accesses: .resize.
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.

    Returns:
        result of buf.getvalue. See the branches below for exact values."""
    from PIL import Image
    buf = io.BytesIO()
    im.resize((w, h), Image.Resampling.BICUBIC).save(buf, format='PNG', **{'compress_level': 1} if arm == 'B' else {})
    return buf.getvalue()

def prompt(r, w, h):
    """Implement the prompt operation in this experiment.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['expression'].
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return f"""定位图中描述的唯一服饰目标：{r['expression']}。输入图像宽{w}像素、高{h}像素。只返回一个JSON对象 {{"bbox":[x1,y1,x2,y2]}}，坐标为此图像绝对像素，左上右下，不要归一化。如果目标不存在或不能唯一确定，返回 {{"bbox":null}}。不要解释。"""

def verify_pixels(im, w, h):
    """Implement the verify pixels operation in this experiment.

    Args:
        im: Image input. Accesses: .resize.
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.

    Returns:
        `hashes`. See the branches below for exact values."""
    from PIL import Image
    target = im.resize((w, h), Image.Resampling.BICUBIC).tobytes()
    hashes = {}
    for arm in 'AB':
        raw = encode(im, w, h, arm)
        with Image.open(io.BytesIO(raw)) as d:
            need(d.mode == 'RGB' and d.size == (w, h) and (d.tobytes() == target), 'PIXEL_DRIFT')
        hashes[arm] = digest(raw)
    return hashes

def load(ws):
    """Implement the load operation in this experiment.

    Args:
        ws: Input to the operation; see its use in the implementation.

    Returns:
        `v60`. See the branches below for exact values."""
    root = ws / LEG
    lock = read(H / 'V60_LOCK.json')
    need(len(lock) == 55, 'V60_LOCK_COUNT')
    for k, h in lock.items():
        need((root / k).is_file() and sha(root / k) == h, 'V60_SOURCE_DRIFT:' + k)
    sys.path.insert(0, str(root))
    import v60
    need(Path(v60.__file__).resolve() == (root / 'v60.py').resolve(), 'V60_IMPORT_DRIFT')
    return v60

def patched(v, arm, hashes):
    """Implement the patched operation in this experiment.

    Args:
        v: Input to the operation; see its use in the implementation. Accesses: .__file__.
        arm: Declared comparison arm.
        hashes: Input to the operation; see its use in the implementation.

    Returns:
        `ns`. See the branches below for exact values."""
    source = Path(v.__file__).read_text(encoding='utf8')
    ns = dict(vars(v), v78_encode=encode, v78_arm=arm, v78_hashes=hashes)
    edits = [("k=r['case_id'];im=v86.get_image(r);w,h=lang.size(*im.size);buf=io.BytesIO();im.resize((w,h),Image.Resampling.BICUBIC).save(buf,format='PNG');payload=buf.getvalue()", "prep_start=time.perf_counter();k=r['case_id'];im=v86.get_image(r);w,h=lang.size(*im.size);payload=v78_encode(im,w,h,v78_arm)"), ("hashlib.sha256(payload).hexdigest()==old['payload_sha256']", 'hashlib.sha256(payload).hexdigest()==v78_hashes[k][v78_arm]'), ('  def language_call():', '  prep_ms=(time.perf_counter()-prep_start)*1000\n  def language_call():'), ('return q,dict(binding=binding,', 'return q,dict(prep_ms=prep_ms,binding=binding,')]
    start = source.index('def live_inner(')
    end = source.index('\ndef pack():', start)
    code = source[start:end]
    for old, new in edits:
        need(code.count(old) == 1, 'PATCH_ANCHOR_DRIFT')
        code = code.replace(old, new, 1)
    exec(compile(code, str(v.__file__) + '::V78', 'exec'), ns)
    return ns

def tm(xs):
    """Implement the tm operation in this experiment.

    Args:
        xs: Input to the operation; see its use in the implementation.

    Returns:
        result of dict. See the branches below for exact values."""
    need(bool(xs), 'EMPTY_TIMING')
    return dict(n=len(xs), mean_ms=statistics.mean(xs), p95_ms=sorted(xs)[math.ceil(0.95 * len(xs)) - 1])

def compare(runs):
    """Compare the designated arms under this experiment’s fixed comparison rules.

    Args:
        runs: Input to the operation; see its use in the implementation. Accesses: [0].

    Returns:
        2-element tuple. See the branches below for exact values."""
    need([r['arm'] for r in runs] == list('ABBA'), 'ORDER')
    ids = set(runs[0]['ev'])
    need(len(ids) == 47 and all((set(r['ev']) == set(r['pairs']) == ids for r in runs)), 'CASE_DRIFT')
    rows = []
    for k in sorted(ids):
        e = [r['ev'][k] for r in runs]
        p = [r['pairs'][k] for r in runs]
        same = lambda key: all((x[key] == e[0][key] for x in e))
        wrong = [x['accepted'] and (not x['correct']) for x in p]
        correct = [x['correct'] for x in p]
        rows.append(dict(case_id=k, output_exact=same('output'), binding_exact=same('binding') and same('arm'), language_exact=same('parser_status') and same('bbox_original'), correct=correct, wrong_accept=wrong, http_ms=[x['http_ms'] for x in p], prep_ms=[x['prep_ms'] for x in e], attribute_ms=[x['attribute_ms'] for x in p]))
    arms = {}
    for a, idx in [('A', [0, 3]), ('B', [1, 2])]:
        rr = [runs[i]['summary'] for i in idx]
        arms[a] = dict(bind_http=tm([p['http_ms'][i] for p in rows for i in idx]), prep=tm([p['prep_ms'][i] for p in rows for i in idx]), correct=sum((s['correct'] for s in rr)), wrong_accept=sum((s['wrong_accept'] for s in rr)), requests=sum((s['requests'] for s in rr)), contract_exact=sum((s['exact'] for s in rr)), under_400=sum((s['under_400'] for s in rr)), visual_qps=94 / sum((s['elapsed_s'] for s in rr)))
    mean = lambda i: statistics.mean((p['http_ms'][i] for p in rows))
    gains = [100 * (1 - mean(1) / mean(0)), 100 * (1 - mean(2) / mean(3))]
    gain = 100 * (1 - arms['B']['bind_http']['mean_ms'] / arms['A']['bind_http']['mean_ms'])
    quality = all((r['summary']['development_gate'] and r['summary']['same_v59_output'] == 47 and (r['summary']['exact_detection_reproduction'] == 47) for r in runs))
    eq = all((p['output_exact'] and p['binding_exact'] and p['language_exact'] and (len(set(p['correct'])) == 1) and (len(set(p['wrong_accept'])) == 1) for p in rows))
    perf = gain >= 5 and min(gains) > 0 and (arms['B']['bind_http']['p95_ms'] <= arms['A']['bind_http']['p95_ms'])
    return (dict(status='DEV_FULL_PIPELINE_REGRESSION_NOT_ACCEPTANCE', arms=arms, cases=47, visual_requests=188, mixed_http_requests=1880, order='ABBA', quality_gate=quality, equivalence_gate=eq, performance_gate=perf, development_candidate_gate=quality and eq and perf, pooled_bind_reduction_pct=gain, paired_bind_reduction_pct=gains, output_exact=sum((p['output_exact'] for p in rows)), binding_exact=sum((p['binding_exact'] for p in rows)), language_exact=sum((p['language_exact'] for p in rows)), holdout_reads=0, production_promotion=False, service_changes=0, limitations=['V60 original dual-tier segmentation; V68 single-pass excluded because equivalence failed. Only PNG compression changes.', 'Two clients, 90% lightweight HTTP; full visual bind includes fresh segmentation, Qwen, CLIP and session interface, not a production all-visual benchmark.', 'GT checks localization/category and historical attribute equivalence, not new attribute accuracy. No formal acceptance or new KB.', '5% full visual bind screening threshold is a V78 development criterion, not the formal PRD latency threshold.']), rows)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    for k, h in read(H / 'LOCK.json').items():
        need(sha(H / k) == h, 'PACKAGE_DRIFT:' + k)
    a = read(H / 'V77_SUMMARY.json')
    b = read(H / 'V68_SUMMARY.json')
    need(a['cases'] == 47 and a['candidates']['B']['development_candidate_gate'] and (a['holdout_reads'] == 0) and (not b['candidate_gate']) and (not b['equivalence_gate']), 'PRIOR_GATE')
    from PIL import Image
    im = Image.new('RGB', (56, 28), (11, 22, 33))
    need(len(verify_pixels(im, 56, 28)) == 2, 'PIXEL_TEST')
    rs = []
    for arm in 'ABBA':
        ev = {str(i): dict(output={'category': 'top'} if i < 43 else None, binding=i, arm='A', parser_status='BOX_VALID', bbox_original=[1, 2, 3, 4], prep_ms=100 if arm == 'A' else 40) for i in range(47)}
        pairs = {str(i): dict(correct=i < 42, accepted=i < 43, http_ms=800 if arm == 'A' else 730, attribute_ms=20) for i in range(47)}
        rs.append(dict(arm=arm, ev=ev, pairs=pairs, summary=dict(development_gate=True, same_v59_output=47, exact_detection_reproduction=47, correct=42, wrong_accept=1, requests=470, exact=470, under_400=0, elapsed_s=20)))
    need(compare(rs)[0]['development_candidate_gate'], 'MOCK_GATE')
    rs[1]['ev']['0']['binding'] = -1
    need(not compare(rs)[0]['development_candidate_gate'], 'MOCK_REGRESSION')
    print('V78_SELFTEST_PASS: prior gates, PNG pixel equality, synthetic full-chain score and regression protection', flush=True)

def preflight(a, v):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace, .model.
        v: Input to the operation; see its use in the implementation. Accesses: .selftest, .preflight, .v59, .lang.

    Returns:
        `hashes`. See the branches below for exact values."""
    ws = Path(a.workspace)
    v.selftest()
    v.preflight(ws)
    br, rows, prior, _ = v.v59.fixture(ws)
    from PIL import Image
    hashes = {}
    need(len(rows) == 47, 'CASE_COUNT')
    for r in rows:
        k = r['case_id']
        p = Path(r['source_image_path'])
        need(sha(p) == r['image_sha256'], 'IMAGE_DRIFT:' + k)
        with Image.open(p) as im:
            im = im.convert('RGB')
            im.load()
        need(im.size == (r['width'], r['height']) and digest(im.tobytes()) == r['raw_rgb_sha256'], 'RGB_DRIFT:' + k)
        w, h = v.lang.size(*im.size)
        old = prior[k]
        x = verify_pixels(im, w, h)
        need([w, h] == old['input_size'] and digest(prompt(r, w, h).encode()) == old['prompt_sha256'], 'PROMPT_OR_SIZE_DRIFT:' + k)
        need(x['A'] == old['payload_sha256'], 'A_PAYLOAD_DRIFT:' + k)
        hashes[k] = x
    for arm in 'AB':
        patched(v, arm, hashes)
    models = [m['id'] for m in v.lang.call('/models')['data']]
    m = a.model or (models[0] if len(models) == 1 else None)
    need(m in models and 'qwen2.5-vl-7b-instruct' in m.lower(), 'MODEL_ID')
    print('V78_PREFLIGHT_PASS: V60 locks, 47 original images, original prompt/PNG hashes and level 1 pixel equality', flush=True)
    return hashes

def pack(ws):
    """Package the designated experiment outputs for local review or transfer.

    Args:
        ws: Input to the operation; see its use in the implementation."""
    dest = H / (H.name + '_RESULTS.zip')
    tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in ('V78_SUMMARY.json', 'V78_PAIRED.json', 'V78_RUNS.json', 'V78_BLOCKER.json'):
            if (O / n).is_file():
                z.write(O / n, n)
        for d in O.glob('[1-4]_*'):
            for n in ('V60_SUMMARY.json', 'V60_PAIRED.json', 'V60_EVENTS.json'):
                if (d / n).is_file():
                    z.write(d / n, d.name + '/' + n)
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'CRC')
    tmp.replace(dest)
    latest = ws / '00_PRD_LATEST/by_name'
    latest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, latest / dest.name)
    print('UPLOAD:', latest / dest.name, flush=True)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'live'])
    ap.add_argument('--workspace', default='/workspace')
    ap.add_argument('--model')
    ap.add_argument('--timeout', type=float, default=90)
    for f in ('confirm-local-model', 'allow-live-gpu', 'confirm-data-authorization'):
        ap.add_argument('--' + f, action='store_true')
    a = ap.parse_args()
    selftest()
    ws = Path(a.workspace)
    if a.phase == 'selftest':
        return
    if a.phase == 'live':
        need(a.confirm_local_model and a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
    O.mkdir(exist_ok=True)
    need(not any(O.glob('[1-4]_*')), 'PRESERVE_RESULTS')
    runs = []
    try:
        v = load(ws)
        hashes = preflight(a, v)
        if a.phase == 'preflight':
            return
        import gc, torch
        for i, arm in enumerate('ABBA', 1):
            d = O / f'{i}_{arm}'
            d.mkdir()
            ns = patched(v, arm, hashes)
            ns['O'] = d
            print('V78_BLOCK', i, arm, flush=True)
            worker = v.SegWorker(a.workspace, d / 'worker.log', EXE)
            try:
                ns['live_inner'](a, worker)
            finally:
                worker.close()
            s = read(d / 'V60_SUMMARY.json')
            p = read(d / 'V60_PAIRED.json')
            ev = read(d / 'V60_LOCAL_EVIDENCE.json')
            need(s['cases'] == 47 and s['requests'] == 470 and (len(p) == len(ev) == worker.calls == 47), 'RUN_COUNT')
            runs.append(dict(arm=arm, summary=s, pairs={x['case_id']: x for x in p}, ev=ev))
            write(O / 'V78_RUNS.json', [dict(arm=r['arm'], summary=r['summary'], prep=tm([x['prep_ms'] for x in r['ev'].values()])) for r in runs])
            del ns
            gc.collect()
            torch.cuda.empty_cache()
        s, p = compare(runs)
        write(O / 'V78_SUMMARY.json', s)
        write(O / 'V78_PAIRED.json', p)
        print(json.dumps(s, ensure_ascii=False, indent=2), flush=True)
        (O / 'V78_BLOCKER.json').unlink(missing_ok=True)
        pack(ws)
    except BaseException as e:
        write(O / 'V78_BLOCKER.json', dict(status='BLOCKED', error_type=type(e).__name__, detail=str(e) if str(e).startswith(('A_PAYLOAD_DRIFT:', 'PROMPT_OR_SIZE_DRIFT:', 'RGB_DRIFT:', 'IMAGE_DRIFT:', 'V60_SOURCE_DRIFT:', 'PATCH_ANCHOR_DRIFT')) and len(str(e)) < 180 else 'CHECK_LOCAL_TERMINAL', completed_blocks=len(runs), holdout_reads=0, service_changes=0))
        pack(ws)
        raise
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L35: Execute the verified original in a separate namespace, with exactly four checked replacements.
# Original L41: Only live_inner is compiled; no main block or module-level side effects.
