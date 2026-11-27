# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Coordinate deviation diagnostic; compare actual recorded coordinate conditions."""
import argparse, collections, hashlib, json, math, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
HASH = 'dd8c9179784f3ebb63f301cb01c7efbfd7ca747e66af9c2123dd48dc18d425c6'

def need(v, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        v: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not v:
        raise RuntimeError(m)

def unique(pairs):
    """Build a keyed index and reject ambiguous duplicate identities.

    Args:
        pairs: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError('duplicate')
        d[k] = v
    return d

def classify(raw, w, h, finish='stop'):
    """Compute the declared classification outputs from the supplied features and heads.

    Args:
        raw: Input to the operation; see its use in the implementation.
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.
        finish: Input to the operation; see its use in the implementation.

    Returns:
        list, computed result. See the branches below for exact values."""
    if finish != 'stop':
        return ['NON_STOP']
    if not isinstance(raw, str):
        return ['NON_STRING_RESPONSE']
    try:
        d = json.loads(raw, object_pairs_hook=unique)
    except json.JSONDecodeError:
        return ['INVALID_JSON']
    except ValueError:
        return ['DUPLICATE_KEY']
    if not isinstance(d, dict):
        return ['NOT_OBJECT']
    if set(d) != {'bbox'}:
        return ['FIELD_MISMATCH']
    b = d['bbox']
    if b is None:
        return ['ABSTAIN']
    if not isinstance(b, list) or len(b) != 4:
        return ['INVALID_ARRAY_SHAPE']
    if not all((type(x) in (int, float) for x in b)):
        return ['NON_NUMERIC']
    try:
        if not all((math.isfinite(x) for x in b)):
            return ['NONFINITE']
    except OverflowError:
        return ['NONFINITE']
    x1, y1, x2, y2 = b
    f = []
    if min(b) < 0:
        f.append('NEGATIVE')
    if max(x1, x2) > w:
        f.append('X_OUT_OF_BOUNDS')
    if max(y1, y2) > h:
        f.append('Y_OUT_OF_BOUNDS')
    if x1 >= x2:
        f.append('X_NONINCREASING')
    if y1 >= y2:
        f.append('Y_NONINCREASING')
    return f or ['BOX_VALID']

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    for raw, expected in [('{"bbox":[0,1,28,27]}', ['BOX_VALID']), ('{"bbox":[0,1,29,30]}', ['X_OUT_OF_BOUNDS', 'Y_OUT_OF_BOUNDS']), ('{"bbox":[2,1,1,1]}', ['X_NONINCREASING', 'Y_NONINCREASING']), ('{"bbox":[-1,0,20,20]}', ['NEGATIVE']), ('{"bbox":[false,0,20,20]}', ['NON_NUMERIC']), ('{"bbox":null}', ['ABSTAIN']), ('{"bbox":null,"bbox":null}', ['DUPLICATE_KEY']), ('{"bbox":[0,0,NaN,20]}', ['NONFINITE']), ('```json', ['INVALID_JSON'])]:
        assert classify(raw, 28, 28) == expected
    assert classify('{}', 28, 28, 'length') == ['NON_STOP']
    print('V89_1_SELFTEST_PASS; synthetic tests only')

def diagnose(workspace):
    """Implement the diagnose operation in this experiment.

    Args:
        workspace: Input to the operation; see its use in the implementation."""
    p = Path(workspace) / 'PRD32_1125_V89_STRUCTURED_LANGUAGE/output/V89_LOCAL_EVENTS.json'
    raw = p.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == HASH, 'V89_EVENTS_SHA_MISMATCH')
    events = json.loads(raw)
    pairs = json.loads((H / 'reference/V89_PAIRED.json').read_text())
    need(len(events) == len(pairs) == 47, 'COUNT')
    need(len(set((e['case_id'] for e in events))) == 47, 'DUPLICATES')
    rows = []
    for e, q in zip(events, pairs):
        need(e['case_id'] == q['case_id'] and e['parser_status'] == q['parser_status'] and (e['binding']['status'] == q['binding_status']), 'PAIR_DRIFT')
        w, h = e['input_size']
        need(type(w) == type(h) == int and min(w, h) > 0, 'SIZE')
        flags = classify(e['raw'], w, h, e['finish_reason'])
        expected = flags[0] if flags[0] in ('BOX_VALID', 'ABSTAIN', 'NON_STOP') else 'INVALID_JSON_OR_BOX'
        need(expected == e['parser_status'], 'PARSER_REPRODUCTION:' + e['case_id'])
        rows.append(dict(case_id=e['case_id'], parser_status=e['parser_status'], flags=flags, finish_reason=e['finish_reason'], old_bound_correct=q['old_bound_correct'], live_bound_correct=q['live_bound_correct']))
    bad = [r for r in rows if r['parser_status'] != 'BOX_VALID']
    need(len(bad) == 13 and sum((r['old_bound_correct'] for r in bad)) == 9, 'BASELINE_DRIFT')
    report = dict(status='DEV47_COORD_DIAGNOSTIC_NOT_ACCEPTANCE', cases=47, invalid=len(bad), invalid_flag_counts=dict(collections.Counter((f for r in bad for f in r['flags']))), invalid_flag_combinations=dict(collections.Counter(('+'.join(r['flags']) for r in bad))), finish_reason_counts=dict(collections.Counter((str(r['finish_reason']) for r in rows))), invalid_old_correct=sum((r['old_bound_correct'] for r in bad)), source_sha256=HASH, new_api_calls=0, new_gpu_calls=0, holdout_reads=0, notes=['Flags can overlap. No correction or scale guessing. Raw responses and coordinates remain local.'])
    O = H / 'output'
    need(not O.exists(), 'PRESERVE_PRIOR_OUTPUT')
    O.mkdir()
    for n, v in [('V89_1_SUMMARY.json', report), ('V89_1_PAIRED.json', rows)]:
        (O / n).write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n')
    dest = H.parent / 'PRD32_1125_V89_1_COORD_DIAG_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in O.glob('*.json'):
            z.write(f, f.name)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'CRC')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(dest)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'diagnose'])
    p.add_argument('--workspace', default='/workspace')
    a = p.parse_args()
    selftest()
    if a.phase == 'diagnose':
        diagnose(a.workspace)
