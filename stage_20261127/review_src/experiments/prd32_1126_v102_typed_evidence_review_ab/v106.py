# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V106: single-pass coverage-preserving concise outfit responses. Run next to original v102.py and v103.py."""
import argparse, collections, csv, io, random, shutil, time, zipfile
import v103 as prior
import v104 as last
import v105 as previous
from pathlib import Path
from unittest.mock import patch
import v102 as base
H = Path(__file__).resolve().parent
O = H / 'output_v106'
NAME = 'PRD32_1126_V106_COVERAGE_OUTFIT_AB_RESULTS.zip'
DEST = H.parent / NAME
LATEST = Path('/workspace/00_PRD_LATEST/by_name') / NAME
need, sha, read, write = (base.need, base.sha, base.read, base.write)
OUTFIT_RULE = ' 先区分红框目标服饰与题目要求推荐的单品类别，再逐项确认题目要求的单品、颜色、款式或廓形及理由。 每个明确要求的搭配类别都必须回答，推荐单品必须属于所要求的类别。 理由应具体说明配色、廓形或风格如何协调，而不是只说好看或休闲。 用简洁自然语言直接回答，合并重复信息，不额外推荐无关单品；完整性优先于字数，不输出检查过程。'
BASE_SHA = '842f7e96ada518f613905ebdd93c9df5bce21a272c226e0406d0f4ae5660c92e'
PRIOR_SHA = '3d51ab1793dc78f82d2ae4c74b0fda6718e7d3347c112288f5c61ce9c7c473ff'

def payload(m, r, b, arm):
    """Build the request body for the declared inference arm.

    Args:
        m: Failure message or metric input, as used below.
        r: Input to the operation; see its use in the implementation. Accesses: ['question_type'].
        b: Second operand or bounding-box input, as used below.
        arm: Declared comparison arm.

    Returns:
        `body`. See the branches below for exact values."""
    need(arm in ('A', 'B'), 'INVALID_ARM')
    body = base.payload(m, r, b, 'A')
    if arm == 'B' and r['question_type'] == '穿搭建议':
        body['messages'][0]['content'] += OUTFIT_RULE
    return body

def one(m, r, b, arm, timeout):
    """Implement the one operation in this experiment.

    Args:
        m: Failure message or metric input, as used below.
        r: Input to the operation; see its use in the implementation. Accesses: ['question_id'], ['question_type'].
        b: Second operand or bounding-box input, as used below.
        arm: Declared comparison arm.
        timeout: Request timeout in seconds.

    Returns:
        `out`. See the branches below for exact values."""
    body = payload(m, r, b, arm)
    t = time.perf_counter()
    first = base.infer(body, timeout)
    out = dict(first)
    out.update(question_id=r['question_id'], question_type=r['question_type'], arm=arm, image_sha256=sha(b), steps=[first], model_calls=1, http_ms=(time.perf_counter() - t) * 1000)
    out['usage'] = {'completion_tokens': first['usage'].get('completion_tokens', 0) or 0}
    return out

def orders(rows):
    """Implement the orders operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation."""
    seen = collections.Counter()
    for r in rows:
        typ = r['question_type']
        i = seen[typ]
        seen[typ] += 1
        yield ('AB' if i % 2 == 0 else 'BA')

def logic_test(rows, images):
    """Implement the logic test operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.
        images: Input to the operation; see its use in the implementation."""
    for typ in base.TYPES:
        r = next((r for r in rows if r['question_type'] == typ))
        b = images[r['image_name']]
        calls = []

        def fake(body, timeout):
            """Implement the fake operation in this experiment.

            Args:
                body: Input to the operation; see its use in the implementation.
                timeout: Request timeout in seconds.

            Returns:
                mapping. See the branches below for exact values."""
            calls.append(body)
            return {'raw_answer': 'synthetic response', 'error': None, 'finish_reason': 'stop', 'usage': {'completion_tokens': 3}, 'request_sha256': 'synthetic', 'http_ms': 1.0}
        with patch.object(base, 'infer', side_effect=fake):
            a = one('test', r, b, 'A', 90)
            c = one('test', r, b, 'B', 90)
        aa, bb = calls
        need(aa == base.payload('test', r, b, 'A'), 'BASELINE_DRIFT')
        need(aa['messages'][1] == bb['messages'][1], 'USER_INPUT_DRIFT')
        need({k: v for k, v in aa.items() if k != 'messages'} == {k: v for k, v in bb.items() if k != 'messages'}, 'DECODE_DRIFT')
        need(bb['messages'][0]['content'] == aa['messages'][0]['content'] + (OUTFIT_RULE if typ == '穿搭建议' else ''), 'SYSTEM_DRIFT')
        need((aa != bb) == (typ == '穿搭建议'), 'CONTROL_DRIFT')
        need(a['model_calls'] == c['model_calls'] == 1 and len(calls) == 2, 'CALL_COUNT')
        need(a['usage']['completion_tokens'] == c['usage']['completion_tokens'] == 3, 'TOKEN_COUNT')
    c = collections.Counter(((r['question_type'], order) for r, order in zip(rows, orders(rows))))
    need(all((c[t, o] == 5 for t in base.TYPES for o in ('AB', 'BA'))), 'STRATIFIED_ORDER')

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    need(sha(Path(previous.__file__).read_bytes()) == '943c90cb1da5d7ddc506806df3da92e04828a773e664d85eb4f84c1b068ddf39', 'V105_SOURCE_DRIFT')
    need(sha(Path(last.__file__).read_bytes()) == 'fda1cd9e3a52d87f857a45491349d7388f21ff23458388879c9a6c1849be0764', 'V104_SOURCE_DRIFT')
    need(sha(Path(base.__file__).read_bytes()) == BASE_SHA, 'V102_SOURCE_DRIFT')
    need(sha(Path(prior.__file__).read_bytes()) == PRIOR_SHA, 'V103_SOURCE_DRIFT')
    base.selftest()
    rows, images = base.data()
    logic_test(rows, images)
    print('V106_SELFTEST_PASS: 4 types, outfit-only system delta, stratified order, A=40/B=40 expected calls; NO_GPU', flush=True)

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Returns:
        3-element tuple. See the branches below for exact values."""
    rows, images, m = base.preflight()
    need(len(rows) == 40, 'DEV40_REQUIRED')
    print('V106_PREFLIGHT_PASS: existing FP16, locked DEV40, no inference', flush=True)
    return (rows, images, m)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    need(not DEST.exists() and (not LATEST.exists()), 'PRESERVE_RESULTS')
    tmp = DEST.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(O.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(O))
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    tmp.rename(DEST)
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    lt = LATEST.with_suffix('.tmp')
    with DEST.open('rb') as src, lt.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    lt.rename(LATEST)
    print('RESULT_ZIP', LATEST, flush=True)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .timeout."""
    rows, images, m = preflight()
    need(not O.exists() and (not DEST.exists()) and (not LATEST.exists()), 'OUTPUT_EXISTS: preserve previous evidence')
    O.mkdir(exist_ok=False)
    write(O / 'V106_RUN_CONFIG.json', {'model': m, 'endpoint': base.BASE, 'order': 'paired AB/BA alternation within each question type', 'candidate': 'A=V103 B single pass; B=single pass with generic coverage-preserving concise outfit rule only', 'outfit_rule': OUTFIT_RULE, 'max_tokens': 256, 'temperature': 0, 'top_p': 1, 'scope': 'DEV_ONLY_DIAGNOSTIC', 'holdout_reads': 0, 'v102_source_sha256': sha(Path(base.__file__).read_bytes()), 'v103_source_sha256': sha(Path(prior.__file__).read_bytes()), 'v106_source_sha256': sha(Path(__file__).read_bytes()), 'v104_source_sha256': sha(Path(last.__file__).read_bytes()), 'v105_source_sha256': sha(Path(previous.__file__).read_bytes()), 'expected_formal_requests': 80, 'expected_formal_model_calls': 80})
    runs = []
    warm = []
    try:
        from PIL import Image, ImageDraw
        im = Image.new('RGB', (224, 224), 'white')
        ImageDraw.Draw(im).rectangle((40, 40, 180, 180), outline='red', width=3)
        buf = io.BytesIO()
        im.save(buf, format='JPEG')
        b = buf.getvalue()
        r = {'question_id': 'synthetic', 'question_type': '穿搭建议', 'question': '请建议一件搭配单品并解释配色理由。'}
        for arm in 'ABBA':
            e = one(m, r, b, arm, a.timeout)
            warm.append(e)
            write(O / 'V106_WARMUP.json', warm)
            need(e['error'] is None and bool(e['raw_answer'].strip()), 'WARMUP_FAILED')
        for r, order in zip(rows, orders(rows)):
            need(base.model_id() == m, 'MODEL_ID_CHANGED')
            for arm in order:
                e = one(m, r, images[r['image_name']], arm, a.timeout)
                runs.append(e)
                write(O / 'V106_RAW.json', runs)
                print(r['question_id'], arm, e['model_calls'], e['finish_reason'], round(e['http_ms'], 1), e['error'], flush=True)
                need(e['error'] is None and all((s['error'] is None for s in e['steps'])), 'LIVE_API_ERROR: preserve partial results')
        need(base.model_id() == m, 'MODEL_ID_CHANGED')
        by = {(e['question_id'], e['arm']): e for e in runs}
        need(len(by) == 80, 'INCOMPLETE')
        need(sum((e['model_calls'] for e in runs if e['arm'] == 'A')) == 40, 'A_CALL_COUNT')
        need(sum((e['model_calls'] for e in runs if e['arm'] == 'B')) == 40, 'B_CALL_COUNT')
        need(all(((by[r['question_id'], 'A']['steps'][0]['request_sha256'] != by[r['question_id'], 'B']['steps'][0]['request_sha256']) == (r['question_type'] == '穿搭建议') for r in rows)), 'REQUEST_HASH_DRIFT')
        refs = {x['question_id']: x for x in read(base.R / 'review_reference.json')}
        rng = random.SystemRandom()
        key = {}
        review = []
        for r in rows:
            q = r['question_id']
            order = ['A', 'B']
            rng.shuffle(order)
            key[q] = {'X': order[0], 'Y': order[1]}
            review.append({'question_id': q, 'question_type': r['question_type'], 'image_file': 'images/' + r['image_name'], 'question': r['question'], 'reference_answer': refs[q]['reference_answer'], 'reference_status': 'NEEDS_ARBITRATION' if refs[q]['score'] not in ('0', '1') else 'HISTORICAL_REFERENCE', 'answer_X': by[q, order[0]]['raw_answer'], 'answer_Y': by[q, order[1]]['raw_answer'], 'score_X': '', 'score_Y': '', 'reason': ''})
        with (O / 'V106_BLIND_REVIEW.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(review[0]))
            w.writeheader()
            w.writerows(review)
        write(O / 'V106_ARM_KEY_DO_NOT_OPEN_BEFORE_REVIEW.json', key)
        (O / 'images').mkdir()
        for n, b in images.items():
            (O / 'images' / n).write_bytes(b)
        arms = {arm: {'model_calls': sum((e['model_calls'] for e in runs if e['arm'] == arm)), 'all': base.stats([e for e in runs if e['arm'] == arm]), 'by_type': {t: base.stats([e for e in runs if e['arm'] == arm and e['question_type'] == t]) for t in base.TYPES}} for arm in 'AB'}
        write(O / 'V106_SUMMARY.json', {'status': 'AWAITING_BLIND_REVIEW', 'formal_requests': len(runs), 'formal_model_calls': sum((e['model_calls'] for e in runs)), 'warmups': len(warm), 'warmup_model_calls': sum((e['model_calls'] for e in warm)), 'arms': arms, 'exact_answer_match': sum((by[r['question_id'], 'A']['raw_answer'] == by[r['question_id'], 'B']['raw_answer'] for r in rows)), 'changed_payload_count': sum((by[r['question_id'], 'A']['request_sha256'] != by[r['question_id'], 'B']['request_sha256'] for r in rows)), 'first_pass_answer_match': sum((by[r['question_id'], 'A']['steps'][0]['raw_answer'] == by[r['question_id'], 'B']['steps'][0]['raw_answer'] for r in rows)), 'semantic_gate': None, 'production_promotion': False, 'holdout_reads': 0, 'limitations': ['DEV40 marked image VQA, not full-chain evaluation.', 'Cache and order effects remain possible; same-run paired timing only.', 'No GT or reference answers in model payload.', 'Semantic accuracy requires blinded scoring and independent holdout before promotion.', 'Coverage rule developed using DEV40 errors; results are exploratory, not independent validation.', 'Non-outfit arms are unchanged controls; any response or timing differences there indicate execution variability.']})
    except BaseException as e:
        write(O / 'V106_FAILURE.json', {'status': 'BLOCKED', 'error_type': type(e).__name__, 'message': str(e), 'completed_requests': len(runs), 'warmups': len(warm)})
        raise
    finally:
        pack()

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'live'])
    for flag in ('confirm-local-model', 'allow-live-gpu', 'confirm-data-authorization', 'confirm-exclusive-service'):
        p.add_argument('--' + flag, action='store_true')
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    selftest()
    if a.phase == 'preflight':
        preflight()
    if a.phase == 'live':
        need(a.confirm_local_model and a.allow_live_gpu and a.confirm_data_authorization and a.confirm_exclusive_service, 'CONFIRMATION_REQUIRED')
        live(a)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L18: Fixed generic instruction; no case IDs, scores, or reference answers in payload.
# Original L86: Preserve all V102 output; publish only new V106 evidence.
# Original L133: References are only loaded after all raw predictions are on disk.
