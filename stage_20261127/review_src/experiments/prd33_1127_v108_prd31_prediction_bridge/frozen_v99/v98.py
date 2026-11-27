# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""CPU-only candidate. Frozen V97 classifier; target/operation guards; mock interface."""
import re
from v97 import Router as Router97, Dispatcher as Dispatcher97, resolve as resolve97
from v97 import ATTR, CAT, CAT_RE, POSITIONS, HISTORY, GEN, CLEAR, SWITCH, POLICY, ALIASES
FAMILY = re.compile('衣服|服装|衣物|衣裳|服饰')
GARMENTS = {'top', 'outerwear', 'pants', 'skirt', 'dress'}
DEICTIC = re.compile('这件|这条|这款|这个|这双|那件|那款|那一款|当前|选中|那边那个')
MULTI = re.compile('两件|两个|两条|分别|对比|比较|都有哪些')
FRAGMENT = re.compile('^(?:那边|这边|左边|右边|中间)?(?:那|这)(?:件|个|款|条|双)(?:衣服|服装|外套|包|鞋子)?[。！？?！\\s]*$')
EXPLICIT_HISTORY = re.compile('上次|上一轮|前一轮|刚才|刚刚|方才|之前|沿用|接着')

class Router(Router97):
    """Router encapsulates the state and operations for this experiment.

    Public methods: classify.
    Base classes: Router97."""

    def classify(self, q):
        """Compute the declared classification outputs from the supplied features and heads.

        Args:
            q: Input to the operation; see its use in the implementation. Accesses: .strip.

        Returns:
            `r`. See the branches below for exact values."""
        r = super().classify(q)
        if r['reason'] == 'capability_guard' or CLEAR.search(q) or SWITCH.search(q):
            return r
        if FRAGMENT.fullmatch(q.strip()):
            r.update(route='clarify', reason='missing_operation')
        elif r['route'] == 'clarify' and r['reason'] == 'low_margin' and (r['baseline'] == 'context') and EXPLICIT_HISTORY.search(q) and any((re.search(p, q) for p in ATTR.values())):
            r.update(route='context', reason='explicit_history_attribute')
        return r

def resolve(q, registry, state, route):
    """Resolve the supplied identity or request according to local constraints.

    Args:
        q: Input to the operation; see its use in the implementation.
        registry: Input to the operation; see its use in the implementation.
        state: Input to the operation; see its use in the implementation. Accesses: ['current'].
        route: Input to the operation; see its use in the implementation.

    Returns:
        result of resolve97, 3-element tuple. See the branches below for exact values."""
    if not FAMILY.search(q):
        return resolve97(q, registry, state, route)
    fields = [k for k, p in ATTR.items() if re.search(p, q)]
    pos = {k for k, p in POSITIONS.items() if re.search(p, q)}
    cats = {CAT[m.group()] for m in CAT_RE.finditer(q)}
    if len(pos) > 1 or len(cats) > 1 or MULTI.search(q):
        return (None, fields, 'multi_target')
    allowed = GARMENTS & cats if cats else GARMENTS
    candidates = [x for x in registry if x['category'] in allowed and (not pos or x['position'] in pos)]
    current = next((x for x in registry if x['id'] == state['current']), None)
    if HISTORY.search(q) or (not pos and DEICTIC.search(q) and (current is not None)):
        if current is None or current not in candidates:
            return (None, fields, 'category_or_history_conflict')
        return (current['id'], fields, 'compatible_history')
    if len(candidates) == 1:
        return (candidates[0]['id'], fields, 'unique_category_family')
    return (None, fields, 'ambiguous_category_family')

class Dispatcher(Dispatcher97):
    """Dispatcher encapsulates the state and operations for this experiment.

    Public methods: handle.
    Base classes: Dispatcher97."""

    def handle(self, session, q, registry, fail=False):
        """Handle one request using the adapter’s declared routing and validation rules.

        Args:
            session: Input to the operation; see its use in the implementation.
            q: Input to the operation; see its use in the implementation.
            registry: Input to the operation; see its use in the implementation.
            fail: Input to the operation; see its use in the implementation.

        Returns:
            result of super().handle, result of result. See the branches below for exact values."""
        state = self.sessions.setdefault(session, {'current': None, 'previous': None})
        r = self.router.classify(q)
        route = r['route']
        valid = {x['id'] for x in registry}

        def result(action, target=None, fields=None, reason=None):
            """Implement the result operation in this experiment.

            Args:
                action: Input to the operation; see its use in the implementation.
                target: Input to the operation; see its use in the implementation.
                fields: Input to the operation; see its use in the implementation.
                reason: Input to the operation; see its use in the implementation.

            Returns:
                result of dict. See the branches below for exact values."""
            return dict(action=action, target=target, fields=fields or [], reason=reason or r['reason'], route=route, baseline=r['baseline'], margin=r['margin'])
        if route in ('unsupported', 'clarify', 'knowledge') or (route == 'context' and (CLEAR.search(q) or SWITCH.search(q))):
            return super().handle(session, q, registry, fail)
        target, fields, reason = resolve(q, registry, state, route)
        if target is None:
            return result('clarify', fields=fields, reason=reason)
        action = 'generate' if route == 'generate' or (route == 'context' and GEN.search(q)) else 'attribute'
        if action == 'attribute' and (not fields):
            return result('clarify', reason='missing_supported_attribute')
        self.calls.append((session, action, target, fields))
        if fail:
            return result('tool_error', target, fields, reason)
        if target != state['current']:
            state['previous'], state['current'] = (state['current'], target)
        return result(action, target, fields, reason)

class MockAPI:
    """Proposed integration boundary; no real tools. IDs must be stable per image revision."""

    def __init__(self, router):
        self.dispatcher = Dispatcher(router)

    def handle(self, request, fail=False):
        """Handle one request using the adapter’s declared routing and validation rules.

        Args:
            request: Input to the operation; see its use in the implementation. Accesses: .get, ['session_id'], ['image_id'], ['query'].
            fail: Input to the operation; see its use in the implementation.

        Returns:
            result of dict. See the branches below for exact values.

        Raises:
            ValueError: When its explicit validation branch is reached."""
        if not isinstance(request, dict):
            raise ValueError('request must be object')
        for k in ('session_id', 'image_id', 'query'):
            if not isinstance(request.get(k), str) or not request[k].strip():
                raise ValueError('invalid ' + k)
        registry = request.get('instances')
        if not isinstance(registry, list):
            raise ValueError('invalid instances')
        ids = set()
        for x in registry:
            if not isinstance(x, dict) or not isinstance(x.get('id'), str) or (not x['id'].strip()) or (x['id'] in ids) or (x.get('category') not in ALIASES) or (x.get('position') not in (*POSITIONS, 'unknown')):
                raise ValueError('invalid instance')
            ids.add(x['id'])
        scope = (request['session_id'], request['image_id'])
        before = len(self.dispatcher.calls)
        r = self.dispatcher.handle(scope, request['query'], registry, fail)
        calls = self.dispatcher.calls[before:]
        return dict(result=r, state=self.dispatcher.sessions[scope].copy(), mock_tool_calls=[dict(tool=c[1], target_id=c[2], fields=c[3], image_id=request['image_id']) for c in calls], real_tool_calls=0)
