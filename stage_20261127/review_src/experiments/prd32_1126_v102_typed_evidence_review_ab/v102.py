# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""DEV40 only, same existing local FP16 endpoint. No reference answers in inference payloads."""
import argparse, base64, collections, csv, hashlib, io, json, math, random, statistics, time, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
BASE = 'http://127.0.0.1:8000/v1'
TYPES = ('属性查询', '设计解析', '工艺说明', '穿搭建议')
POLICY = {'属性查询': '只按问题所问属性作答；先辨认目标服饰，再逐项核对颜色、图案及可见结构，遮挡内容不猜测。', '设计解析': '按问题涉及部位观察目标：领口、肩部、袖部、腰身、下摆或鞋的覆盖范围。区分图案自身方向与衣物轮廓；仅描述真实可见结构，不能依据相邻衣物推断。', '工艺说明': '将可见外观和工艺结论分开。若仅凭照片不足以确定制作方法，说明缺少的工艺或材料证据；如问题同时询问图案或纹理，先明确回答可见部分。', '穿搭建议': '先确认目标类别及所请求的搭配单品类别是否相符，再给出具体搭配及配色理由。不要把上装当下装，不虚构材质。'}
VERIFY = '你是服饰视觉复核助手。重新查看同一标记图像和原问题，核查初稿每个可见结构及图案方向、部位和目标归属，纠正不符的细节，补全题目所需信息。不要假设初稿正确；不可见的内容明确不确定。最终只输出修订后的简洁自然语言答案，不输出分析过程。'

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
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf8'))

def write(p, o):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix, .parent.
        o: Input to the operation; see its use in the implementation."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(o, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    t.replace(p)

def data():
    """Implement the data operation in this experiment.

    Returns:
        2-element tuple. See the branches below for exact values."""
    for n, v in read(H / 'LOCK.json').items():
        need(sha((H / n).read_bytes()) == v, 'LOCK_DRIFT:' + n)
    need(sha((R / 'V41_PLAN.json').read_bytes()) == read(R / 'V41_LOCK.json')['plan_sha256'], 'PLAN_DRIFT')
    rows = read(R / 'V41_PLAN.json')['rows']
    need(len(rows) == 40 and len({r['question_id'] for r in rows}) == 40, 'COUNT')
    need(collections.Counter((r['question_type'] for r in rows)) == {t: 10 for t in TYPES}, 'TYPES')
    images = {}
    with zipfile.ZipFile(R / 'V42_IMAGES.zip') as z:
        for n in z.namelist():
            k = Path(n).name
            if k in {r['image_name'] for r in rows}:
                need(k not in images, 'DUP_IMAGE')
                images[k] = z.read(n)
    need(len(images) == 40, 'MISSING_IMAGE')
    for r in rows:
        b = images[r['image_name']]
        need(sha(b) == r['image_sha256'], 'IMAGE_DRIFT:' + r['question_id'])
        need(b.startswith(b'\xff\xd8'), 'NOT_JPEG')
    return (rows, images)

def payload(model, r, b, arm):
    """Build the request body for the declared inference arm.

    Args:
        model: Model object or model identifier used by the current operation.
        r: Input to the operation; see its use in the implementation. Accesses: ['question_type'], ['question'].
        b: Second operand or bounding-box input, as used below.
        arm: Declared comparison arm.

    Returns:
        mapping. See the branches below for exact values."""
    system = (R / 'baseline_system.txt').read_text(encoding='utf8')
    if arm in ('A', 'B'):
        system += ' ' + POLICY[r['question_type']] + ' 回答前检查问题要求是否全部覆盖；最终仅输出自然语言答案，不输出检查过程。'
    return {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(b).decode('ascii')}}, {'type': 'text', 'text': r['question']}]}], 'temperature': 0, 'top_p': 1, 'max_tokens': 256, 'stream': False}

def call(path, body=None, timeout=90):
    """Issue the configured request and return its decoded result.

    Args:
        path: Path of the local artifact.
        body: Input to the operation; see its use in the implementation.
        timeout: Request timeout in seconds.

    Returns:
        result of json.load. See the branches below for exact values."""
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as f:
        return json.load(f)

def model_id():
    """Obtain and validate the configured model identifier.

    Returns:
        `m`. See the branches below for exact values."""
    m = call('/models')['data']
    need(len(m) == 1, 'EXPECTED_SINGLE_MODEL')
    m = m[0]['id']
    need(m == '/workspace/models/Qwen2.5-VL-7B-Instruct', 'EXPECTED_ORIGINAL_MODEL')
    return m

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    rows, images = data()
    r = rows[0]
    a = payload('test', r, images[r['image_name']], 'A')
    b = payload('test', r, images[r['image_name']], 'B')
    need(a['messages'][1] == b['messages'][1], 'INPUT_DRIFT')
    need(a == b, 'FIRST_PASS_DRIFT')
    need(sum((1 for i in range(40) if i % 2 == 0)) == 20, 'ORDER')
    v = verify_payload(b, 'synthetic draft')
    need(v['messages'][1]['content'][0] == b['messages'][1]['content'][0] and v['messages'][1]['content'][-1]['text'].endswith('synthetic draft'), 'VERIFY_PAYLOAD')
    print('V102_SELFTEST_PASS 40 locked JPEGs, 4 types x 10, paired request schema; NO_GPU')

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Returns:
        3-element tuple. See the branches below for exact values."""
    rows, images = data()
    m = model_id()
    print('V102_PREFLIGHT_PASS 40 original marked images; local endpoint; no inference')
    return (rows, images, m)

def infer(body, timeout):
    """Run the configured inference operation and collect its output.

    Args:
        body: Input to the operation; see its use in the implementation.
        timeout: Request timeout in seconds.

    Returns:
        `out`. See the branches below for exact values."""
    t = time.perf_counter()
    out = {'raw_answer': '', 'finish_reason': None, 'usage': {}, 'error': None, 'request_sha256': sha(json.dumps(body, ensure_ascii=False, sort_keys=True).encode())}
    try:
        ret = call('/chat/completions', body, timeout)
        c = ret['choices'][0]
        out['raw_answer'] = c['message']['content'] or ''
        need(isinstance(out['raw_answer'], str), 'INVALID_ANSWER')
        out['finish_reason'] = c['finish_reason']
        out['usage'] = ret.get('usage') or {}
        need(bool(out['raw_answer'].strip()), 'EMPTY_ANSWER')
    except Exception as e:
        out['error'] = type(e).__name__ + (':' + str(e.code) if hasattr(e, 'code') else '')
    out['http_ms'] = (time.perf_counter() - t) * 1000
    return out

def verify_payload(body, draft):
    """Implement the verify payload operation in this experiment.

    Args:
        body: Input to the operation; see its use in the implementation.
        draft: Input to the operation; see its use in the implementation.

    Returns:
        `v`. See the branches below for exact values."""
    import copy
    v = copy.deepcopy(body)
    v['messages'][0]['content'] = VERIFY
    v['messages'][1]['content'][-1]['text'] += '\n以下是待核查的模型初稿（可能错误，不是标准答案）：\n' + draft
    return v

def one(m, r, b, arm, timeout):
    """Implement the one operation in this experiment.

    Args:
        m: Failure message or metric input, as used below.
        r: Input to the operation; see its use in the implementation. Accesses: ['question_type'], ['question_id'].
        b: Second operand or bounding-box input, as used below.
        arm: Declared comparison arm.
        timeout: Request timeout in seconds.

    Returns:
        `out`. See the branches below for exact values."""
    body = payload(m, r, b, arm)
    t = time.perf_counter()
    first = infer(body, timeout)
    steps = [first]
    final = first
    if first['error'] is None and (r['question_type'] == '设计解析' or (arm == 'B' and r['question_type'] in ('属性查询', '工艺说明'))):
        vb = verify_payload(body, first['raw_answer'])
        if r['question_type'] == '属性查询':
            vb['messages'][0]['content'] = '重新观察红框目标和原问题，检查初稿所述颜色、图案、可见部位与目标归属；纠正错误，逐项回答问题，不凭相邻衣物猜测。只输出最终自然语言答案。'
        if r['question_type'] == '工艺说明':
            vb['messages'][0]['content'] = '重新观察红框目标与原问题，区分可见图案、纹理、缝线等证据和无法从照片确认的制造工艺。核查初稿是否回答每个子问题，纠正不可靠结论，不编造材料或制造方式。只输出最终自然语言答案。'
        final = infer(vb, timeout)
        steps.append(final)
    out = dict(final)
    out.update(question_id=r['question_id'], question_type=r['question_type'], arm=arm, image_sha256=sha(b), steps=steps, model_calls=len(steps), http_ms=(time.perf_counter() - t) * 1000)
    out['usage'] = {'completion_tokens': sum((x['usage'].get('completion_tokens', 0) or 0 for x in steps))}
    return out

def stats(rows):
    """Compute statistics for the supplied evaluation records.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    good = [r for r in rows if r['error'] is None]
    xs = sorted((r['http_ms'] for r in good))
    tok = [r['usage'].get('completion_tokens') for r in good]
    tok = [t for t in tok if isinstance(t, int)]
    return {'n': len(rows), 'successful': len(good), 'nonempty': sum((bool(r['raw_answer'].strip()) for r in good)), 'length_stopped': sum((r['finish_reason'] == 'length' for r in good)), 'errors': len(rows) - len(good), 'mean_http_ms': statistics.mean(xs) if xs else None, 'p95_http_ms': xs[math.ceil(0.95 * len(xs)) - 1] if xs else None, 'http_le_200': sum((x <= 200 for x in xs)), 'mean_completion_tokens': statistics.mean(tok) if tok else None, 'semantic_accuracy': None}

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / (H.name + '_RESULTS.zip')
    temp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(O.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(O))
    with zipfile.ZipFile(temp) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    temp.replace(dest)
    latest = Path('/workspace/00_PRD_LATEST/by_name')
    if latest.is_dir():
        import shutil
        t = latest / (dest.name + '.tmp')
        shutil.copy2(dest, t)
        t.replace(latest / dest.name)
    print('RESULT_ZIP', dest)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .timeout."""
    rows, images, m = preflight()
    O.mkdir(exist_ok=True)
    need(not any(O.iterdir()) and (not (H.parent / (H.name + '_RESULTS.zip')).exists()) and (not (Path('/workspace/00_PRD_LATEST/by_name') / (H.name + '_RESULTS.zip')).exists()), 'OUTPUT_EXISTS: preserve previous evidence; use a fresh extracted copy for rerun')
    write(O / 'V102_RUN_CONFIG.json', {'model': m, 'endpoint': BASE, 'order': 'paired AB/BA alternation', 'candidate': 'A=V95 B, B=additional visual verification for attribute and craft; unchanged design and outfit', 'max_tokens': 256, 'temperature': 0, 'download_overlap_allowed': False, 'scope': 'DEV_ONLY_DIAGNOSTIC', 'holdout_reads': 0, 'historical_v41_timing_comparable': False})
    runs = []
    warm = []
    try:
        from PIL import Image, ImageDraw
        im = Image.new('RGB', (224, 224), 'white')
        ImageDraw.Draw(im).rectangle((40, 40, 180, 180), outline='red', width=3)
        buf = io.BytesIO()
        im.save(buf, format='JPEG')
        b = buf.getvalue()
        r = {'question_id': 'synthetic', 'question_type': '属性查询', 'question': '红框内是否有可辨认的服饰？'}
        for arm in 'ABBA':
            e = one(m, r, b, arm, a.timeout)
            warm.append(e)
            write(O / 'V102_WARMUP.json', warm)
            need(e['error'] is None and bool(e['raw_answer'].strip()), 'WARMUP_FAILED')
        for i, r in enumerate(rows):
            need(model_id() == m, 'MODEL_ID_CHANGED')
            for arm in 'AB' if i % 2 == 0 else 'BA':
                e = one(m, r, images[r['image_name']], arm, a.timeout)
                runs.append(e)
                write(O / 'V102_RAW.json', runs)
                print(r['question_id'], arm, e['finish_reason'], round(e['http_ms'], 1), e['error'], flush=True)
                need(e['error'] is None, 'LIVE_API_ERROR: stopped to preserve partial results')
        need(model_id() == m, 'MODEL_ID_CHANGED')
        by = {(e['question_id'], e['arm']): e for e in runs}
        need(len(by) == 80, 'INCOMPLETE')
        refs = {x['question_id']: x for x in read(R / 'review_reference.json')}
        rng = random.Random(20261126)
        key = {}
        review = []
        for r in rows:
            q = r['question_id']
            order = ['A', 'B']
            rng.shuffle(order)
            key[q] = {'X': order[0], 'Y': order[1]}
            review.append({'question_id': q, 'question_type': r['question_type'], 'image_file': 'images/' + r['image_name'], 'question': r['question'], 'reference_answer': refs[q]['reference_answer'], 'reference_status': 'NEEDS_ARBITRATION' if refs[q]['score'] not in ('0', '1') else 'HISTORICAL_REFERENCE', 'answer_X': by[q, order[0]]['raw_answer'], 'answer_Y': by[q, order[1]]['raw_answer'], 'score_X': '', 'score_Y': '', 'reason': ''})
        with (O / 'V102_BLIND_REVIEW.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(review[0]))
            w.writeheader()
            w.writerows(review)
        write(O / 'V102_ARM_KEY_DO_NOT_OPEN_BEFORE_REVIEW.json', key)
        (O / 'images').mkdir()
        for n, b in images.items():
            (O / 'images' / n).write_bytes(b)
        write(O / 'V102_SUMMARY.json', {'status': 'AWAITING_BLIND_REVIEW', 'formal_requests': len(runs), 'formal_model_calls': sum((e['model_calls'] for e in runs)), 'warmup_model_calls': sum((e['model_calls'] for e in warm)), 'warmups': len(warm), 'arms': {arm: {'all': stats([e for e in runs if e['arm'] == arm]), 'by_type': {t: stats([e for e in runs if e['arm'] == arm and e['question_type'] == t]) for t in TYPES}} for arm in 'AB'}, 'exact_answer_match': sum((by[r['question_id'], 'A']['raw_answer'] == by[r['question_id'], 'B']['raw_answer'] for r in rows)), 'semantic_gate': None, 'production_promotion': False, 'holdout_reads': 0, 'limitations': ['Current HTTP server differs from V41 historical engine configuration. Only same-run paired comparison is valid.', 'Repeated images may warm server caches; alternation mitigates but does not eliminate order effects.', 'AWQ background downloads may interfere with timing; diagnostic only.', 'Marked image VQA, not full-chain localization or new attribute-head evaluation. No reference or GT passed to model. Design verification is shared; B adds one visual verification call for each attribute/craft question. DEV comparison only. DEV40 has been used for design; independent holdout not accessed.']})
    except BaseException as e:
        write(O / 'V102_FAILURE.json', {'status': 'BLOCKED', 'error_type': type(e).__name__, 'message': str(e), 'completed_requests': len(runs), 'warmups': len(warm)})
        raise
    finally:
        pack()
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'live'])
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    selftest()
    if a.phase == 'preflight':
        preflight()
    if a.phase == 'live':
        need(a.confirm_local_model and a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATION_REQUIRED')
        live(a)

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L56: Only the original image/question and first generated answer; no reference answer or score.
# Original L98: Reference answers are opened only after the complete raw prediction file is saved.
