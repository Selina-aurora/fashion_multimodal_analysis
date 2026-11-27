# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Matched DEV subset, local FP16 only. No GT in model payload. Not acceptance."""
import argparse, base64, collections, csv, hashlib, json, math, random, shutil, statistics, time, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
BASE = 'http://127.0.0.1:8000/v1'
FIELDS = ('category', 'primary_color', 'pattern', 'visible_design', 'copy')
CATS = ('top', 'pants', 'skirt', 'outerwear', 'dress', 'shoe', 'bag', 'accessory')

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

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf8'))

def write(n, x):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        n: Input to the operation; see its use in the implementation.
        x: Input to the operation; see its use in the implementation."""
    O.mkdir(exist_ok=True)
    p = O / n
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    t.replace(p)

def key(x):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: ['case_id'], ['instance_id'].

    Returns:
        2-element tuple. See the branches below for exact values."""
    return (x['case_id'], x['instance_id'])

def data():
    """Implement the data operation in this experiment.

    Returns:
        3-element tuple. See the branches below for exact values."""
    for n, s in read(H / 'LOCK.json').items():
        need(sha((H / n).read_bytes()) == s, 'REFERENCE_DRIFT:' + n)
    tags = read(R / 'tag_inputs.json')
    binding = read(R / 'binding_inputs.json')
    need(len(tags) == len({key(x) for x in tags}) == 171, 'TAG_COUNT')
    need(len(binding) == len({key(x) for x in binding}) == 139, 'BINDING_COUNT')
    bm = {key(x): x for x in binding}
    images = {}
    rows = []
    missing = []
    with zipfile.ZipFile(R / 'V43_MARKED_IMAGES.zip') as z:
        for t in tags:
            k = key(t)
            b = bm.get(k)
            im = z.read(t['tags_marked_sha256'] + '.jpg')
            need(sha(im) == t['tags_marked_sha256'], 'MARKED_HASH:' + str(k))
            if b:
                need(b['image_sha256'] == t['source_image_sha256'], 'SOURCE_HASH:' + str(k))
            if not b or b['global'] is None:
                missing.append({'case_id': k[0], 'instance_id': k[1], 'status': 'OUTSIDE_139' if not b else 'UNMATCHED'})
                continue
            g = b['global']
            p = {'category': g['seg_label'], 'primary_color': g['pred']['primary_color'], 'pattern': g['pred']['pattern']}
            need(p['category'] in CATS and all((isinstance(v, str) and v for v in p.values())), 'INVALID_HINT')
            rows.append({'case_id': k[0], 'instance_id': k[1], 'image_sha256': t['tags_marked_sha256'], 'pred': p})
            images[k] = im
    need(len(rows) == 114 and len(missing) == 57, 'MATCH_COUNT')
    return (rows, images, missing)
SYSTEM = '你是电商服饰视觉解析助手。仅描述红框目标，不借用其他服饰的特征。类别必须属于 top,pants,skirt,outerwear,dress,shoe,bag,accessory。输出单个JSON对象，字段为 category,primary_color,pattern,visible_design,copy。颜色和图案用中文简洁描述；visible_design描述实际可见的领口、袖型、轮廓、结构或装饰，不可辨认用null。copy是一句简洁的中文商品描述，不虚构材质、工艺、品牌、功能、品质；不确定的细节不写入文案。不能识别的字段用null。禁止输出额外字段或分析过程。'

def payload(model, row, im, arm):
    """Build the request body for the declared inference arm.

    Args:
        model: Model object or model identifier used by the current operation.
        row: One experiment record. Accesses: ['pred'].
        im: Image input.
        arm: Declared comparison arm.

    Returns:
        mapping. See the branches below for exact values."""
    text = '识别红框内目标，输出完整商品标签和一条商品描述。'
    if arm == 'B':
        text += ' 以下是已匹配的上游预测（不是人工真值，可能有误）：' + json.dumps(row['pred'], ensure_ascii=False) + '。保持这三个预测字段原样输出；仅根据红框视觉证据补充visible_design。文案仅在与图像及预测一致时生成；如预测与图像冲突，copy设为null，禁止自行编造。'
    return {'model': model, 'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(im).decode()}}, {'type': 'text', 'text': text}]}], 'temperature': 0, 'top_p': 1, 'max_tokens': 192, 'stream': False}

def parse(s):
    """Parse and validate the returned structured data according to the local schema.

    Args:
        s: Input to the operation; see its use in the implementation. Accesses: .strip, .startswith, .endswith, .split.

    Returns:
        `x`. See the branches below for exact values."""
    s = s.strip()
    if s.startswith('```') and s.endswith('```'):
        s = s.split('\n', 1)[1][:-3].strip()

    def unique(pairs):
        """Build a keyed index and reject ambiguous duplicate identities.

        Args:
            pairs: Input to the operation; see its use in the implementation.

        Returns:
            `d`. See the branches below for exact values."""
        d = {}
        for k, v in pairs:
            need(k not in d, 'DUPLICATE_KEY')
            d[k] = v
        return d
    x = json.loads(s, object_pairs_hook=unique)
    need(isinstance(x, dict) and set(x) == set(FIELDS), 'SCHEMA')
    need(all((v is None or (isinstance(v, str) and bool(v.strip())) for v in x.values())), 'FIELD_TYPE')
    need(x['category'] is None or x['category'] in CATS, 'CATEGORY')
    return x

def call(path, body=None, timeout=90):
    """Issue the configured request and return its decoded result.

    Args:
        path: Path of the local artifact.
        body: Input to the operation; see its use in the implementation.
        timeout: Request timeout in seconds.

    Returns:
        result of json.load. See the branches below for exact values."""
    q = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q, timeout=timeout) as f:
        return json.load(f)

def model_id():
    """Obtain and validate the configured model identifier.

    Returns:
        `n`. See the branches below for exact values."""
    m = call('/models')['data']
    need(len(m) == 1, 'SINGLE_MODEL_REQUIRED')
    n = m[0]['id']
    need('qwen2.5-vl-7b-instruct' in n.lower() and (not any((x in n.lower() for x in ('awq', 'gptq')))), 'ORIGINAL_MODEL_REQUIRED')
    return n

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    rows, images, missing = data()
    r = rows[0]
    im = images[key(r)]
    a = payload('test', r, im, 'A')
    b = payload('test', r, im, 'B')
    need(a['messages'][1]['content'][0] == b['messages'][1]['content'][0], 'IMAGE_DRIFT')
    x = dict(r['pred'], visible_design=None, copy=None)
    need(parse(json.dumps(x)) == x, 'PARSER')
    try:
        parse('{"a":1,"a":2}')
    except Exception:
        pass
    else:
        raise RuntimeError('DUPLICATE_NOT_REJECTED')
    print('V96_SELFTEST_PASS: 171 locked images, 114 paired targets, 57 missing; no model calls')

def infer(m, r, im, arm, timeout):
    """Run the configured inference operation and collect its output.

    Args:
        m: Failure message or metric input, as used below.
        r: Input to the operation; see its use in the implementation. Accesses: ['case_id'], ['instance_id'], ['image_sha256'], ['pred'].
        im: Image input.
        arm: Declared comparison arm.
        timeout: Request timeout in seconds.

    Returns:
        `x`. See the branches below for exact values."""
    p = payload(m, r, im, arm)
    t = time.perf_counter()
    x = {'case_id': r['case_id'], 'instance_id': r['instance_id'], 'arm': arm, 'image_sha256': r['image_sha256'], 'request_sha256': sha(json.dumps(p, sort_keys=True, ensure_ascii=False).encode()), 'raw': '', 'parsed': None, 'error': None, 'parse_error': None, 'hint_consistent': None}
    try:
        q = call('/chat/completions', p, timeout)
        x['raw'] = q['choices'][0]['message']['content'] or ''
        x['finish_reason'] = q['choices'][0]['finish_reason']
        x['usage'] = q.get('usage', {})
    except Exception as e:
        x['error'] = type(e).__name__
    x['http_ms'] = (time.perf_counter() - t) * 1000
    if not x['error']:
        try:
            x['parsed'] = parse(x['raw'])
            x['hint_consistent'] = all((x['parsed'][f] == v for f, v in r['pred'].items())) if arm == 'B' else None
        except Exception as e:
            x['parse_error'] = type(e).__name__ + ':' + str(e)[:80]
    x['candidate_usable'] = x['parsed'] is not None and (arm == 'A' or x['hint_consistent'] is True)
    return x

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / (H.name + '_RESULTS.zip')
    tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(O.iterdir()):
            if p.is_file():
                z.write(p, p.name)
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'CRC')
    tmp.replace(dest)
    latest = Path('/workspace/00_PRD_LATEST/by_name')
    latest.mkdir(parents=True, exist_ok=True) if Path('/workspace').is_dir() else None
    if latest.is_dir():
        shutil.copy2(dest, latest / dest.name)
    print('RESULT:', dest)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .timeout."""
    rows, images, missing = data()
    m = model_id()
    need(not O.exists() or not any(O.iterdir()), 'OUTPUT_EXISTS')
    write('V96_SCOPE.json', {'model': m, 'scope': 'DEV_MATCHED_ONLY', 'paired': 114, 'original_targets': 171, 'unmatched': 57, 'holdout_reads': 0, 'publication_allowed': False, 'timing': 'diagnostic only; background download may interfere'})
    write('V96_UNMATCHED.json', missing)
    runs = []
    try:
        for i, r in enumerate(rows):
            for arm in 'AB' if i % 2 == 0 else 'BA':
                x = infer(m, r, images[key(r)], arm, a.timeout)
                runs.append(x)
                write('V96_RAW.json', runs)
                print(i + 1, '/114', arm, round(x['http_ms'], 1), x['error'], x['parse_error'], flush=True)
                need(x['error'] is None, 'HTTP_ERROR')
        need(model_id() == m, 'MODEL_CHANGED')
        by = {(key(x), x['arm']): x for x in runs}
        need(len(by) == 228, 'INCOMPLETE')
        refs = {key(x): x for x in read(R / 'tag_reference.json')}
        rng = random.Random(20261126)
        review = []
        mapping = {}
        for r in rows:
            k = key(r)
            g = refs[k]
            arms = list('AB')
            rng.shuffle(arms)
            mapping['|'.join(k)] = {'X': arms[0], 'Y': arms[1]}
            z = {'case_id': k[0], 'instance_id': k[1], 'image_file': r['image_sha256'] + '.jpg', **{f'g_{f}': g.get('gt_' + f) for f in FIELDS[:4]}}
            for label, arm in zip('XY', arms):
                x = by[k, arm]
                z[label + '_output'] = x['raw']
                z[label + '_usable'] = x['candidate_usable']
                z.update({label + '_' + f + '_score': '' for f in FIELDS[:4]})
                z[label + '_copy_rating_1_5'] = ''
                z[label + '_copy_satisfied_1_0'] = ''
                z[label + '_reason'] = ''
            review.append(z)
        with (O / 'V96_BLIND_REVIEW.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(review[0]))
            w.writeheader()
            w.writerows(review)
        write('V96_ARM_KEY_DO_NOT_OPEN_BEFORE_REVIEW.json', mapping)
        stats = {}
        for arm in 'AB':
            xs = [x for x in runs if x['arm'] == arm]
            ts = sorted((x['http_ms'] for x in xs))
            stats[arm] = {'n': len(xs), 'valid_json': sum((x['parsed'] is not None for x in xs)), 'usable': sum((x['candidate_usable'] for x in xs)), 'complete_tags': sum((x['candidate_usable'] and all((x['parsed'][f] is not None for f in FIELDS[:4])) for x in xs)), 'copy_nonempty': sum((x['candidate_usable'] and x['parsed']['copy'] is not None for x in xs)), 'mean_http_ms': statistics.mean(ts), 'p95_http_ms': ts[math.ceil(0.95 * len(ts)) - 1]}
        write('V96_SUMMARY.json', {'status': 'REVIEW_REQUIRED', 'arms': stats, 'paired_targets': 114, 'original_targets': 171, 'unmatched_not_inferred': 57, 'formal_model_calls': len(runs), 'quality_scores': None, 'holdout_reads': 0, 'production_allowed': False, 'limitations': ['New same-run unified tags/copy baseline, not historical V43 prompt reproduction.', 'Candidate uses historical matched upstream predictions, not fresh end-to-end detection.', 'Paired matched subset excludes 57 original targets; report full coverage separately.', 'No semantic accuracy or merchant satisfaction until review.', 'Timing diagnostic only.']})
    except BaseException as e:
        write('V96_FAILURE.json', {'error': str(e), 'completed': len(runs)})
        raise
    finally:
        pack()
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'preflight', 'live'], required=True)
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    selftest()
    if a.phase == 'preflight':
        print('V96_PREFLIGHT_PASS', model_id())
    if a.phase == 'live':
        need(a.confirm_local_model and a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATION_REQUIRED')
        live(a)

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
