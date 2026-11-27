# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Execute and check the frozen V99 routing cases."""
import csv, json, hashlib, platform, time, statistics
from pathlib import Path
import joblib, numpy as np, sklearn
import v98, v99
H = Path(__file__).parent
O = H / 'output'
O.mkdir(exist_ok=True)
locks = json.loads((H / 'LOCK_V99.json').read_text())
assert all((hashlib.sha256((H / n).read_bytes()).hexdigest() == h for n, h in locks.items()))
r = v98.Router(joblib.load(H / 'V96_MODEL.joblib'))

def state_tests(file, cls):
    """Implement the state tests operation in this experiment.

    Args:
        file: Input to the operation; see its use in the implementation.

    Returns:
        `events`. See the branches below for exact values."""
    spec = json.loads((H / file).read_text())
    d = cls(r)
    events = []
    for x in spec['cases']:
        sid = (x['session'], x.get('image', 'i1'))
        before = len(d.calls)
        z = d.handle(sid, x['query'], spec['registries'][x.get('registry', 'default')], x.get('fail', False))
        calls = d.calls[before:]
        st = d.sessions[sid]
        e = x['expected']
        a = dict(action=z['action'], target=z['target'], state=[st['current'], st['previous']], calls=len(calls))
        if 'fields' in e:
            a['fields'] = z['fields']
        if 'tool' in e:
            a['tool'] = calls[0][1] if len(calls) == 1 else None
        events.append(dict(x, actual=a, details=z, passed=a == e))
    return events
results = {f'{n}_{v}': state_tests(f, c) for n, f in [('regression', 'STATE_DRAFT.json'), ('v98_challenge', 'CHALLENGE.json'), ('v99_challenge', 'V99_CHALLENGE.json')] for v, c in [('V98', v98.Dispatcher), ('V99', v99.Dispatcher)]}
checks = []
mode = 'ok'
log = []

def handler(p):
    """Implement the handler operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .copy, ['image_id'], ['target_id'], ['fields'].

    Returns:
        `out`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    log.append(p.copy())
    out = dict(ok=True, image_id=p['image_id'], target_id=p['target_id'], fields=p['fields'], data={'fixture': True})
    if mode == 'exception':
        raise RuntimeError('injected failure')
    if mode == 'wrong_target':
        out['target_id'] = 'wrong'
    if mode == 'wrong_image':
        out['image_id'] = 'wrong'
    if mode == 'wrong_fields':
        out['fields'] = []
    if mode == 'no_data':
        out.pop('data')
    if mode == 'not_ok':
        out['ok'] = False
    return out
api = v99.Adapter(r, dict(attribute=handler, knowledge=handler, generate=handler))
reg = json.loads((H / 'V99_CHALLENGE.json').read_text())['registries']['mix']
base = dict(session_id='a', image_id='1', instances=reg)

def check(name, q, action, target, state, attempts, **patch):
    """Implement the check operation in this experiment.

    Args:
        name: Input to the operation; see its use in the implementation.
        q: Input to the operation; see its use in the implementation.
        action: Input to the operation; see its use in the implementation.
        target: Input to the operation; see its use in the implementation.
        state: Input to the operation; see its use in the implementation.
        attempts: Input to the operation; see its use in the implementation.
        patch: Input to the operation; see its use in the implementation."""
    before = len(log)
    z = api.handle(dict(base, query=q, **patch))
    passed = (z['result']['action'], z['result']['target'], z['state']['current'], z['handler_attempts'], len(log) - before) == (action, target, state, attempts, attempts)
    checks.append(dict(id=name, passed=passed, actual=z))
check('initial', '左边衬衫是什么颜色？', 'attribute', 't', 't', 1)
check('fallback', '那件衣服的颜色和面料呢？', 'attribute', 't', 't', 1)
for m in ['exception', 'wrong_target', 'wrong_image', 'wrong_fields', 'no_data', 'not_ok']:
    mode = m
    check(m, '右边衣服是什么颜色？', 'tool_error', 'o', 't', 1)
mode = 'ok'
check('switch_success', '右边衣服是什么颜色？', 'attribute', 'o', 'o', 1)
check('reject', '这件衣服还有库存吗？', 'reject', None, 'o', 0)
check('image_isolation', '它是什么颜色？', 'clarify', None, None, 0, image_id='2')
check('session_isolation', '它是什么颜色？', 'clarify', None, None, 0, session_id='b')
api.handlers.pop('attribute')
check('missing_handler', '左边衬衫是什么颜色？', 'tool_error', 't', 'o', 0)
try:
    api.handle(dict(base, query='颜色？', instances=reg[:1]))
    ok = False
except ValueError:
    ok = True
checks.append(dict(id='revision_guard', passed=ok))
api.handlers['attribute'] = handler
check('generation', '给这件衣服写一段文案。', 'generate', 'o', 'o', 1)
check('knowledge', '什么是针织面料？', 'knowledge', None, 'o', 1)

def summ(x):
    """Implement the summ operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.

    Returns:
        result of dict. See the branches below for exact values."""
    return dict(passed=sum((y['passed'] for y in x)), total=len(x), failed_ids=[y['id'] for y in x if not y['passed']])
rows = list(csv.DictReader((H / 'ROUTE_DRAFT.csv').open(encoding='utf-8-sig')))
route = [dict(x, actual=r.classify(x['query'])['route']) for x in rows]
route = [dict(x, passed=x['actual'] == x['expected']) for x in route]
s = dict(status='CPU_DIAGNOSTIC_INJECTED_FIXTURES_ONLY', state={k: summ(v) for k, v in results.items()}, route=summ(route), adapter=summ(checks), fixture_handler_calls=len(log), real_tool_calls=0, acceptance_ready=False, environment=dict(python=platform.python_version(), sklearn=sklearn.__version__), locks=locks)
s['diagnostic_gate'] = all((v['passed'] == v['total'] for k, v in s['state'].items() if k.endswith('V99'))) and all((s[k]['passed'] == s[k]['total'] for k in ('route', 'adapter')))
for f, obj in [('SUMMARY.json', s), ('STATE_EVENTS.json', results), ('ADAPTER_CHECKS.json', checks), ('ROUTE_EVENTS.json', route)]:
    (O / f).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')
print(json.dumps(s, ensure_ascii=False, indent=2))
for k, v in results.items():
    for x in v:
        if not x['passed']:
            print(k, x['id'], x['query'], x['actual'], x['details']['reason'])
for x in checks:
    if not x['passed']:
        print('adapter', x)
