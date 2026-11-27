# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""VAL200 stage 2: freeze new tasks, validate part review, score existing paired Tags. Local data only."""
import argparse, base64, collections as C, csv, hashlib, io, json, math, statistics, sys, time, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
FIELDS = ('category', 'primary_color', 'pattern', 'visible_design')
PAIR = {'E0116': 'E0049', 'E0142': 'E0139'}
QUESTIONS = {'category': '红框所指服饰属于哪一类？', 'primary_color': '红框目标的主要颜色是什么？', 'pattern': '红框目标有哪些可见图案或纹理？', 'visible_design': '红框目标有哪些主要可见设计或结构特征？'}

def need(x, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(m)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .read_bytes.

    Returns:
        result of hashlib.sha256(p.read_bytes()).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf-8-sig'))

def rows(p):
    """Read tabular records from the specified CSV input.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of list. See the branches below for exact values."""
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def unique(rr, k):
    """Build a keyed index and reject ambiguous duplicate identities.

    Args:
        rr: Evaluation or output records.
        k: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values."""
    d = {r[k]: r for r in rr}
    need(len(d) == len(rr), 'DUPLICATE:' + k)
    return d

def write(p, rr):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .parent, .open.
        rr: Evaluation or output records. Accesses: [0]."""
    need(bool(rr), 'EMPTY_TABLE')
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)

def dump(p, x):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .parent, .open.
        x: Input to the operation; see its use in the implementation."""
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf8') as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False)

def pack(a, name, s):
    """Package the designated experiment outputs for local review or transfer.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace.
        name: Input to the operation; see its use in the implementation.
        s: Input to the operation; see its use in the implementation."""
    p = a.workspace / '00_PRD_LATEST/by_name' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    need(not p.exists(), 'PRESERVE_RESULT:' + str(p))
    with zipfile.ZipFile(p, 'x', zipfile.ZIP_DEFLATED) as z:
        z.writestr('SUMMARY.json', json.dumps(s, ensure_ascii=False, indent=2, allow_nan=False))
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None, 'CRC')
    print(json.dumps(s, ensure_ascii=False, indent=2), flush=True)
    print('RESULT', p, flush=True)

def rank(s):
    """Implement the rank operation in this experiment.

    Args:
        s: Input to the operation; see its use in the implementation.

    Returns:
        result of hashlib.sha256(('VAL200-stage2-20261127:' + s).encode()).hexdiges. See the branches below for exact values."""
    return hashlib.sha256(('VAL200-stage2-20261127:' + s).encode()).hexdigest()

def sample(rr, n, field):
    """Implement the sample operation in this experiment.

    Args:
        rr: Evaluation or output records.
        n: Input to the operation; see its use in the implementation.
        field: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    by = C.defaultdict(list)
    for r in sorted(rr, key=lambda x: rank(field + x['target'])):
        by[r['reference_category']].append(r)
    used = set()
    out = []
    while len(out) < n:
        before = len(out)
        for c in sorted(by):
            while by[c] and by[c][0]['group'] in used:
                by[c].pop(0)
            if by[c] and len(out) < n:
                r = by[c].pop(0)
                out.append(r)
                used.add(r['group'])
        if len(out) == before:
            break
    return out

def setup(a):
    """Assemble the local inputs and dependencies required by this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace.

    Returns:
        6-element tuple. See the branches below for exact values."""
    root = a.workspace / 'PRD32_1127_V142_INDEPENDENT_EVAL'
    par = a.workspace / 'PRD31_32_1127_VAL200_PARALLEL'
    sys.path[:0] = [str(par), str(root)]
    import run_eval as p
    v, r, ref, _ = p.setup(a)
    index = {t['target_id']: (im, t) for im in r for t in im['targets']}
    need(set(index) == set(ref), 'REF_SCOPE')
    return (v, r, ref, index, par, root)

def prepare(a, v, r, ref, index, par, root):
    """Prepare the experiment inputs and output artifacts before the requested phase.

    Args:
        a: Parsed configuration or first operand, as used below.
        v: Input to the operation; see its use in the implementation.
        r: Input to the operation; see its use in the implementation.
        ref: Input to the operation; see its use in the implementation. Accesses: .items.
        index: Input to the operation; see its use in the implementation.
        par: Input to the operation; see its use in the implementation.
        root: Input to the operation; see its use in the implementation."""
    out = H / 'tasks'
    need(not out.exists(), 'PRESERVE_TASKS')
    out.mkdir()
    base = [{**x, 'target': k, 'group': index[k][0]['review_image_id']} for k, x in ref.items()]
    q = []
    for f in FIELDS:
        key = 'reference_category' if f == 'category' else f + '_reference'
        valid = [x for x in base if x[key].strip().upper() != 'NA']
        ss = sample(valid, 125, f)
        need(len(ss) == 125, 'INSUFFICIENT_QUESTION_POOL:' + f)
        for x in ss:
            q.append(dict(question_id=f'Q{len(q) + 1:04d}', target=x['target'], image_group=x['group'], image_file=x['image_file'], field=f, question=QUESTIONS[f], reference=x[key], review_status='UNREVIEWED', review_note=''))
    cp = []
    for im in r:
        cand = [x for x in base if x['group'] == im['review_image_id']]
        need(cand, 'NO_TARGET')
        x = min(cand, key=lambda x: (-sum((x[f + '_reference'].strip().upper() != 'NA' for f in FIELDS[1:])), rank('copy' + x['target'])))
        cp.append(dict(task_id=f'C{len(cp) + 1:04d}', target=x['target'], image_group=x['group'], image_file=x['image_file'], reference_category=x['reference_category'], **{f + '_reference': x[f + '_reference'] for f in FIELDS[1:]}, instruction='只描述红框目标，写一句简洁中文商品文案，不虚构不可见信息。', review_status='UNREVIEWED', review_note=''))
    write(out / 'LOCAL_ONLY_VQA_TASKS.csv', q)
    write(out / 'LOCAL_ONLY_COPY_TASKS.csv', cp)
    dump(out / 'TASK_MANIFEST.json', {'reference_lock_sha256': sha(root / 'output/LOCAL_ONLY_REFERENCE_LOCK.json'), 'vqa_sha256': sha(out / 'LOCAL_ONLY_VQA_TASKS.csv'), 'copy_sha256': sha(out / 'LOCAL_ONLY_COPY_TASKS.csv'), 'questions': 500, 'copy': 200})
    pack(a, 'PRD31_32_1127_VAL200_STAGE2_PREP_RESULTS.zip', {'status': 'TASK_REVIEW_REQUIRED', 'vqa_questions': len(q), 'vqa_by_field': dict(C.Counter((x['field'] for x in q))), 'vqa_unique_images': len({x['image_group'] for x in q}), 'copy_tasks': len(cp), 'copy_images': len({x['image_group'] for x in cp}), 'model_calls': 0, 'limitations': ['Questions are fixed attribute-grounded open-answer probes, not a complete PRD VQA suite; add independently authored relation/comparison/absence tasks where required.', 'Copy references describe observable content only; satisfaction requires separate human ratings.', 'Provenance pending; no acceptance claim.']})

def lock_parts(a, v, r, ref, index, par, root):
    """Validate the completed part review and lock the approved evaluation records.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace, .review, .confirm_review.
        v: Input to the operation; see its use in the implementation.
        r: Input to the operation; see its use in the implementation.
        ref: Input to the operation; see its use in the implementation.
        index: Input to the operation; see its use in the implementation.
        par: Input to the operation; see its use in the implementation.
        root: Input to the operation; see its use in the implementation."""
    need(a.review and a.confirm_review, 'REVIEW_CONFIRM_REQUIRED')
    src = a.workspace / 'PRD31_32_1127_VAL200_REVIEW_PREP/output/LOCAL_ONLY_PART_REVIEW.csv'
    key = lambda x: (x['image_group'], x['part_annotation_id'])
    expected = {key(x): x for x in rows(src)}
    got = rows(a.review)
    need(len(got) == len(expected) == 674 and len({key(x) for x in got}) == 674 and (set(map(key, got)) == set(expected)), 'PART_SCOPE')
    valid = []
    ex = []
    for x in got:
        e = expected[key(x)]
        need(all((x[k] == v for k, v in e.items() if k not in ('confirmed_target', 'review_status', 'review_note'))), 'IMMUTABLE_PART_DRIFT')
        st = x['review_status'].strip().upper()
        t = x['confirmed_target'].strip()
        need(st in ('CONFIRMED', 'EXCLUDED', 'UNCERTAIN'), 'PART_STATUS:' + str(key(x)))
        if st == 'CONFIRMED':
            need(t in e['allowed_parent_ids'].split(';') and t in index and (index[t][0]['review_image_id'] == x['image_group']), 'INVALID_PARENT')
            valid.append(x)
        else:
            need(not t and x['review_note'].strip(), 'EXCLUSION_REASON')
            ex.append(x)
    need(valid, 'NO_VALID_PARTS')
    out = H / 'parts'
    need(not out.exists(), 'PRESERVE_PARTS')
    out.mkdir()
    write(out / 'LOCAL_ONLY_CONFIRMED_PARTS.csv', valid)
    dump(out / 'PART_LOCK.json', {'source_sha256': sha(src), 'review_sha256': sha(a.review), 'confirmed_sha256': sha(out / 'LOCAL_ONLY_CONFIRMED_PARTS.csv'), 'confirmed': len(valid), 'excluded': len(ex)})
    pack(a, 'PRD31_1127_VAL200_PART_LOCK_RESULTS.zip', {'status': 'POSITIVE_PART_GT_LOCKED', 'confirmed': len(valid), 'excluded': len(ex), 'by_part': dict(C.Counter((x['part_name'] for x in valid))), 'unique_parent_part_queries': len({(x['confirmed_target'], x['part_name']) for x in valid}), 'limitations': ['No negatives inferred. Repeated same-name parts must be grouped according to the existing PRD query contract before inference. No model predictions scored.']})

def tags_score(a, v, r, ref, index, par, root):
    """Score the existing paired Tags predictions against locked references.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .review, .confirm_review.
        v: Input to the operation; see its use in the implementation. Accesses: .summarize.
        r: Input to the operation; see its use in the implementation.
        ref: Input to the operation; see its use in the implementation.
        index: Input to the operation; see its use in the implementation.
        par: Input to the operation; see its use in the implementation.
        root: Input to the operation; see its use in the implementation."""
    need(a.review and a.confirm_review, 'REVIEW_CONFIRM_REQUIRED')
    p = par / 'tags'
    e = unique(rows(p / 'LOCAL_ONLY_BLIND_REVIEW.csv'), 'target')
    g = unique(rows(a.review), 'target')
    keys = read(p / 'LOCAL_ONLY_ARM_KEY.json')
    b = read(p / 'LOCAL_ONLY_CATEGORY_ROWS.json')
    need(set(e) == set(g) == set(ref) == set(keys) and len(b) == 611, 'TAG_SCOPE')
    ix = unique(b, 'target')
    need(set(ix) == set(ref), 'CATEGORY_SCOPE')
    rr = list(b)
    for tid, x in g.items():
        old = e[tid]
        need(all((x[k] == val for k, val in old.items() if not k.endswith('_score') and k != 'notes')), 'REVIEW_DRIFT:' + tid)
        need(set(keys[tid]) == {'X', 'Y'} and set(keys[tid].values()) == {'A', 'B'}, 'ARM_KEY')
        for f in FIELDS[1:]:
            refval = ref[tid][f + '_reference'].strip()
            need(x[f + '_reference'].strip() == refval, 'REF_DRIFT')
            sc = {q: x[q + '_' + f + '_score'].strip().upper() for q in 'XY'}
            if refval.upper() == 'NA':
                need(set(sc.values()) == {'NA'}, 'FIXED_NA:' + tid)
                continue
            need(set(sc.values()) <= {'0', '1'}, 'UNSCORED:' + tid + ':' + f)
            for q in 'XY':
                if json.loads(old[q + '_prediction']).get(f) is None:
                    need(sc[q] == '0', 'NULL_FAIL')
            rr.append(dict(target=tid, image_id=ix[tid]['image_id'], category=ix[tid]['category'], field=f, **{keys[tid][q]: int(sc[q]) for q in 'XY'}))
    need(len(rr) == 2345, 'FIELD_SCOPE')
    st = v.summarize(rr)
    goal = math.ceil(0.9 * len(rr))
    o = st['overall']
    out = H / 'tag_score'
    need(not out.exists(), 'PRESERVE_SCORE')
    out.mkdir()
    write(out / 'LOCAL_ONLY_FIELD_LEDGER.csv', rr)
    pack(a, 'PRD32_1127_VAL200_TAGS_SCORED_RESULTS.zip', {'status': 'CONTROLLED_AB_SCORED_NOT_ACCEPTANCE', 'stats': st, 'target_correct_for_90pct': goal, 'A_gap': max(0, goal - o['A_correct']), 'B_gap': max(0, goal - o['B_correct']), 'review_sha256': sha(a.review), 'limitations': ['GT box controlled diagnostic, not exact historical pipeline comparison or end-to-end result. Provenance pending.']})

def live_tasks(a, v, r, ref, index, par, root):
    """Run the specified task against the locked local evaluation inputs.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .confirm_review, .confirm_local_model, .phase, .workspace, .timeout.
        v: Input to the operation; see its use in the implementation. Accesses: .api, .views.
        r: Input to the operation; see its use in the implementation.
        ref: Input to the operation; see its use in the implementation.
        index: Input to the operation; see its use in the implementation.
        par: Input to the operation; see its use in the implementation.
        root: Input to the operation; see its use in the implementation."""
    from PIL import Image
    need(a.confirm_review and a.confirm_local_model, 'CONFIRM_REVIEW_AND_LOCAL_MODEL_REQUIRED')
    kind = a.phase.split('-')[1]
    taskdir = H / 'tasks'
    man = read(taskdir / 'TASK_MANIFEST.json')
    need(man['reference_lock_sha256'] == sha(root / 'output/LOCAL_ONLY_REFERENCE_LOCK.json'), 'REFERENCE_DRIFT')
    source = taskdir / ('LOCAL_ONLY_VQA_TASKS.csv' if kind == 'vqa' else 'LOCAL_ONLY_COPY_TASKS.csv')
    need(sha(source) == man[kind + '_sha256'], 'TASK_DRIFT')
    tasks = rows(source)
    need(len(tasks) == (500 if kind == 'vqa' else 200), 'TASK_SCOPE')
    out = H / ('live_' + kind)
    need(not out.exists(), 'PRESERVE_LIVE')
    model = v.api.model_id()
    out.mkdir()
    results = []
    reviews = []
    by = C.defaultdict(list)
    for q in tasks:
        by[q['image_group']].append(q)
    with zipfile.ZipFile(a.workspace / 'fashion_data/raw/fashionpedia/train2020.zip') as z, (out / 'LOCAL_ONLY_RUNS.jsonl').open('x', encoding='utf8') as log:
        for group, qq in by.items():
            imrow = index[qq[0]['target']][0]
            raw = z.read(imrow['member'])
            need(hashlib.sha256(raw).hexdigest() == imrow['image_sha256'], 'IMAGE_DRIFT')
            im = Image.open(io.BytesIO(raw)).convert('RGB')
            need(list(im.size) == imrow['size'], 'SIZE_DRIFT')
            for q in qq:
                row, t = index[q['target']]
                need(row['review_image_id'] == group, 'TASK_BINDING')
                view = v.views(im, t['bbox'])['B']
                buf = io.BytesIO()
                view.save(buf, format='PNG')
                question = q['question'] if kind == 'vqa' else q['instruction']
                system = '只根据红框目标的可见信息回答。不得借用相邻服饰信息或虚构不可见属性。无法辨认就回答不确定。直接输出简洁答案。'
                payload = {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()}}, {'type': 'text', 'text': question}]}], 'temperature': 0, 'top_p': 1, 'max_tokens': 96, 'stream': False}
                start = time.perf_counter()
                answer = None
                error = None
                try:
                    res = v.api.call('/chat/completions', payload, a.timeout)
                    answer = res['choices'][0]['message']['content'].strip()
                    need(answer, 'EMPTY_RESPONSE')
                except Exception as e:
                    error = type(e).__name__ + ':' + str(e)[:100]
                    answer = None
                ms = (time.perf_counter() - start) * 1000
                rec = {'id': q['question_id'] if kind == 'vqa' else q['task_id'], 'target': q['target'], 'answer': answer, 'error': error, 'http_ms': ms}
                results.append(rec)
                log.write(json.dumps(rec, ensure_ascii=False) + '\n')
                log.flush()
                review = {**q, 'model_answer': answer or '', 'runtime_error': error or ''}
                review.update({'correct_0_1': '', 'score_note': ''} if kind == 'vqa' else {'factual_correct_0_1': '', 'satisfied_0_1': '', 'hallucination_0_1': '', 'score_note': ''})
                reviews.append(review)
                print(kind.upper(), len(results), '/', len(tasks), error or 'OK', flush=True)
    need(v.api.model_id() == model, 'MODEL_DRIFT')
    write(out / 'LOCAL_ONLY_SCORE_REVIEW.csv', reviews)
    tt = sorted((x['http_ms'] for x in results))
    pack(a, 'PRD32_1127_VAL200_' + kind.upper() + '_PROBE_RESULTS.zip', {'status': 'REVIEW_REQUIRED', 'task_count': len(tasks), 'model': model, 'responses_ok': sum((x['answer'] is not None for x in results)), 'mean_http_ms': statistics.mean(tt), 'p95_http_ms': tt[math.ceil(0.95 * len(tt)) - 1], 'accuracy': None, 'limitations': ['New frozen controlled GT-ROI probe, not reproduction of the deployed VQA/copy pipeline.', 'No reference answers passed to the model. Human scoring pending.', 'HTTP latency is not isolated production latency. Provenance pending.']})

def score_tasks(a, v, r, ref, index, par, root):
    """Score the existing task results using the supplied review evidence.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .review, .confirm_review, .phase.
        v: Input to the operation; see its use in the implementation.
        r: Input to the operation; see its use in the implementation.
        ref: Input to the operation; see its use in the implementation.
        index: Input to the operation; see its use in the implementation.
        par: Input to the operation; see its use in the implementation.
        root: Input to the operation; see its use in the implementation."""
    need(a.review and a.confirm_review, 'REVIEW_CONFIRM_REQUIRED')
    kind = a.phase.split('-')[1]
    key = 'question_id' if kind == 'vqa' else 'task_id'
    old = unique(rows(H / ('live_' + kind) / 'LOCAL_ONLY_SCORE_REVIEW.csv'), key)
    new = unique(rows(a.review), key)
    need(set(old) == set(new) and len(old) == (500 if kind == 'vqa' else 200), 'TASK_SCOPE')
    fields = ['correct_0_1'] if kind == 'vqa' else ['factual_correct_0_1', 'satisfied_0_1', 'hallucination_0_1']
    count = C.Counter()
    by = C.defaultdict(list)
    for k, x in new.items():
        e = old[k]
        need(all((x[f] == val for f, val in e.items() if f not in fields + ['score_note'])), 'SCORE_INPUT_DRIFT:' + k)
        need(all((x[f].strip() in ('0', '1') for f in fields)), 'UNSCORED:' + k)
        if not e['model_answer'].strip():
            need(all((x[f].strip() == '0' for f in fields)), 'FAILED_REQUEST_MUST_NOT_PASS:' + k)
        for f in fields:
            count[f] += int(x[f])
        by[x.get('field', x.get('reference_category', 'unknown'))].append(x)
    n = len(new)
    goal = math.ceil(0.85 * n)
    measure = 'correct_0_1' if kind == 'vqa' else 'satisfied_0_1'
    success = sum((bool(x['model_answer'].strip()) for x in new.values()))
    summary = {'status': 'CONTROLLED_PROBE_SCORED_NOT_ACCEPTANCE', 'n': n, 'responses_ok': success, 'counts': dict(count), 'rates': {f: count[f] / n for f in fields}, 'target_85pct_correct_or_satisfied': goal, 'gap_to_85pct': max(0, goal - count[measure]), 'by_group': {g: {'n': len(q), **{f: sum((int(x[f]) for x in q)) / len(q) for f in fields}} for g, q in by.items()}, 'review_sha256': sha(a.review), 'limitations': ['Manual scoring; no end-to-end or official PRD acceptance claim. Satisfaction is reviewer judgement, not user study. For copy, hallucination rate uses all requests; also report rate among returned answers. Provenance pending.']}
    if kind == 'copy':
        summary['hallucination_among_responses'] = count['hallucination_0_1'] / success if success else None
    pack(a, 'PRD32_1127_VAL200_' + kind.upper() + '_SCORED_RESULTS.zip', summary)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    fake = [dict(target=str(i), group=str(i), reference_category=str(i % 3)) for i in range(130)]
    s = sample(fake, 125, 'category')
    need(len(s) == 125 and len({x['group'] for x in s}) == 125, 'SAMPLE')
    need(s == sample(fake[::-1], 125, 'category'), 'DETERMINISM')
    print('SELFTEST_PASS', flush=True)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'prepare', 'lock-parts', 'score-tags', 'live-vqa', 'live-copy', 'score-vqa', 'score-copy'])
    p.add_argument('--workspace', type=Path, default=Path('/workspace'))
    p.add_argument('--review', type=Path)
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--confirm-review', action='store_true')
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--timeout', type=float, default=90)
    a = p.parse_args()
    selftest()
    if a.phase == 'selftest':
        return
    need(a.confirm_data_authorization, 'AUTH_REQUIRED')
    args = setup(a)
    {'prepare': prepare, 'lock-parts': lock_parts, 'score-tags': tags_score, 'live-vqa': live_tasks, 'live-copy': live_tasks, 'score-vqa': score_tasks, 'score-copy': score_tasks}[a.phase](a, *args)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L31: Select at most one target per source image per field; round-robin class buckets.
