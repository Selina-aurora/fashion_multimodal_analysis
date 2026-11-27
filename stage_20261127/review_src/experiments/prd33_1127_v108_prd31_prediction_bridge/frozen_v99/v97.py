# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Guarded text router and local mock dispatcher; no external actions."""
import re, time, json, csv, hashlib, argparse, statistics, platform, zipfile
from pathlib import Path
from collections import Counter
import joblib, numpy as np, sklearn
H = Path(__file__).resolve().parent
POLICY = re.compile('库存|现货|余货|剩余件数|还剩几件|还有货|有货吗|缺货|补货|到货|下单|购物车|付款|支付|退款|退货|退掉|换货|物流|快递|运单|发货|送到|配送|客服|投诉|联系(?:商家|卖家|商户)|折扣|优惠|优惠券|售价|价格|报价|多少钱|便宜多少|销量|卖了多少|利润|所属公司|购买链接|购买地址|购买渠道|在哪(?:儿|里)?买|哪里能买|能否购买|可以购买|怎么买|帮我买|替我买|购买记录|交易记录|订单')
NEG = re.compile('不要|不用|无需|不必|并非|不是|无须|别|不需要|不想|不查|不问|不关心|不涉及|与.{0,10}无关')
META = re.compile('什么意思|是什么意思|含义|定义|术语|是指什么|指的是什么|概念|什么叫')
CLEAR = re.compile('(?:清除|清空|取消|忘掉|移除|解除|重置).{0,12}(?:目标|选择|选中|对象)|(?:取消|解除)选中')
SWITCH = re.compile('(?:回到|恢复|切回|换回|撤回).{0,16}(?:上一个|前一个|上一件|前一件|原先|之前|先前|上一轮|前一轮)|(?:回到|切回).{0,5}上次')
HISTORY = re.compile('刚才|刚刚|方才|前面(?:确定|选|确认|分析|提到)|之前|上次|上一轮|前一轮|原先|沿用|仍然|接着|不换对象|不换目标|^那它|^它|^那件')
GEN = re.compile('文案|广告语|推广词|商品名称|上架描述|详情页|产品卡片|商品标签|搜索标签|写一段|写一句|写两句|简短介绍|生成标题|拟.{0,5}标题')
POSITIONS = {'left': '左边|左侧|左方|左上|左下', 'right': '右边|右侧|右方|右上|右下', 'center': '中间|中央|正中', 'front': '最前面|前排', 'back': '最后面|后排'}
ALIASES = {'outerwear': ['外套', '风衣', '大衣', '夹克', '西装外套'], 'top': ['衬衣', '衬衫', '上衣', '针织衫', 'T恤', '毛衣', '卫衣'], 'pants': ['裤子', '裤装', '长裤', '短裤', '牛仔裤'], 'skirt': ['半身裙', '短裙', '裙子'], 'dress': ['连衣裙'], 'bag': ['手提包', '背包', '挎包', '包袋', '包'], 'shoe': ['靴子', '鞋子', '靴', '鞋'], 'accessory': ['帽子', '围巾', '饰品', '帽']}
CAT = {a: k for k, vs in ALIASES.items() for a in vs}
CAT_RE = re.compile('|'.join(map(re.escape, sorted(CAT, key=len, reverse=True))))
ATTR = {'color': '颜色|色系|主色|色调|什么色', 'pattern': '图案|花纹|纹理|印花', 'material': '面料|材质|质地', 'sleeve': '袖长|袖子|短袖|长袖|七分袖|袖口', 'collar': '领口|领型|领子', 'fit': '版型|修身|宽松|剪裁', 'closure': '纽扣|扣子|拉链|门襟', 'decoration': '装饰|饰件|肩章|补丁', 'waist': '腰部|腰头|高腰|低腰', 'hem': '下摆|裤脚', 'handle': '提手|背带|肩带'}

class Router:
    """Router encapsulates the state and operations for this experiment.

    Public methods: base, classify."""

    def __init__(self, model):
        self.model = model

    def base(self, q):
        """Implement the base operation in this experiment.

        Args:
            q: Input to the operation; see its use in the implementation.

        Returns:
            3-element tuple. See the branches below for exact values."""
        s = self.model.decision_function([q])[0]
        order = np.argsort(s)
        return (str(self.model.classes_[order[-1]]), float(s[order[-1]] - s[order[-2]]), float(s[order[-1]]))

    def classify(self, q):
        """Compute the declared classification outputs from the supplied features and heads.

        Args:
            q: Input to the operation; see its use in the implementation.

        Returns:
            `r`. See the branches below for exact values."""
        pred, margin, score = self.base(q)
        r = {'baseline': pred, 'margin': margin, 'top_score': score, 'route': pred, 'reason': 'classifier'}
        if POLICY.search(q):
            r.update(route='clarify' if NEG.search(q) or META.search(q) else 'unsupported', reason='capability_guard')
            return r
        if (CLEAR.search(q) or SWITCH.search(q)) and NEG.search(q):
            r.update(route='clarify', reason='negated_context_action')
            return r
        if CLEAR.search(q) or SWITCH.search(q):
            r.update(route='context', reason='explicit_context_action')
            return r
        if margin < 0.2 or score < 0:
            r.update(route='clarify', reason='low_margin')
        return r

def resolve(q, registry, state, route):
    """Resolve the supplied identity or request according to local constraints.

    Args:
        q: Input to the operation; see its use in the implementation.
        registry: Input to the operation; see its use in the implementation. Accesses: [0].
        state: Input to the operation; see its use in the implementation. Accesses: ['current'].
        route: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple, computed result. See the branches below for exact values."""
    positions = {k for k, p in POSITIONS.items() if re.search(p, q)}
    categories = {CAT[m.group()] for m in CAT_RE.finditer(q)}
    fields = [k for k, p in ATTR.items() if re.search(p, q)]
    if len(positions) > 1 or len(categories) > 1 or re.search('两件|两个|两条|分别|对比|比较|都有哪些', q):
        return (None, fields, 'multi_target')
    if positions or categories:
        matches = [x['id'] for x in registry if (not positions or x['position'] in positions) and (not categories or x['category'] in categories)]
        if HISTORY.search(q) and state['current'] and (matches != [state['current']]):
            return (None, fields, 'history_conflict')
        return (matches[0], fields, 'explicit_selector') if len(matches) == 1 else (None, fields, 'ambiguous_or_missing_selector')
    valid = {x['id'] for x in registry}
    if HISTORY.search(q) or route == 'context' or re.search('当前|选中|这件|这条|这款|这个|这双', q):
        if state['current'] in valid:
            return (state['current'], fields, 'current')
        if HISTORY.search(q) or route == 'context':
            return (None, fields, 'no_valid_history')
    if len(registry) == 1:
        return (registry[0]['id'], fields, 'single_visible_target')
    return (None, fields, 'no_unique_target')

class Dispatcher:
    """Dispatcher encapsulates the state and operations for this experiment.

    Public methods: handle."""

    def __init__(self, router):
        self.router = router
        self.sessions = {}
        self.calls = []

    def handle(self, session, q, registry, fail=False):
        """Handle one request using the adapter’s declared routing and validation rules.

        Args:
            session: Input to the operation; see its use in the implementation.
            q: Input to the operation; see its use in the implementation.
            registry: Input to the operation; see its use in the implementation.
            fail: Input to the operation; see its use in the implementation.

        Returns:
            result of result. See the branches below for exact values."""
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
        if route == 'unsupported':
            return result('reject')
        if route == 'clarify':
            return result('clarify')
        if route == 'context' and CLEAR.search(q):
            state.update(current=None, previous=None)
            return result('cleared')
        if route == 'context' and SWITCH.search(q):
            if state['previous'] not in valid:
                return result('clarify', reason='no_valid_previous')
            state['current'], state['previous'] = (state['previous'], state['current'])
            return result('switched', state['current'])
        if route == 'knowledge':
            self.calls.append((session, 'knowledge', None, []))
            return result('tool_error' if fail else 'knowledge')
        target, fields, reason = resolve(q, registry, state, route)
        if target is None:
            return result('clarify', fields=fields, reason=reason)
        action = 'generate' if route == 'generate' or (route == 'context' and GEN.search(q)) else 'attribute'
        self.calls.append((session, action, target, fields))
        if fail:
            return result('tool_error', target, fields, reason)
        if target != state['current']:
            state['previous'], state['current'] = (state['current'], target)
        return result(action, target, fields, reason)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=H / 'output')
    a = ap.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    locks = json.loads((H / 'LOCK.json').read_text())
    assert all((hashlib.sha256((H / n).read_bytes()).hexdigest() == h for n, h in locks.items())), 'LOCK_DRIFT'
    router = Router(joblib.load(H / 'V96_MODEL.joblib'))
    with (H / 'ROUTE_DRAFT.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    events = []
    for row in rows:
        r = router.classify(row['query'])
        events.append(dict(row, **r, baseline_correct=r['baseline'] == row['expected'], correct=r['route'] == row['expected']))

    def metrics(key):
        """Implement the metrics operation in this experiment.

        Args:
            key: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        sup = [r for r in events if r['expected'] in ('attribute', 'knowledge', 'generate', 'context')]
        uns = [r for r in events if r['expected'] == 'unsupported']
        amb = [r for r in events if r['expected'] == 'clarify']
        return {'supported': len(sup), 'correct': sum((r[key] == r['expected'] for r in sup)), 'accuracy': sum((r[key] == r['expected'] for r in sup)) / len(sup), 'supported_clarify': sum((r[key] == 'clarify' for r in sup)), 'supported_reject': sum((r[key] == 'unsupported' for r in sup)), 'unsupported': len(uns), 'rejected': sum((r[key] == 'unsupported' for r in uns)), 'blocked_including_clarify': sum((r[key] in ('unsupported', 'clarify') for r in uns)), 'clarify_expected': len(amb), 'clarify_correct': sum((r[key] == 'clarify' for r in amb)), 'by_class': {k: dict(Counter((r[key] for r in events if r['expected'] == k))) for k in sorted({r['expected'] for r in events})}}
    spec = json.loads((H / 'STATE_DRAFT.json').read_text())
    d = Dispatcher(router)
    st = []
    for t in spec['cases']:
        registry = spec['registries'][t.get('registry', 'default')]
        sid = t['session']
        before = len(d.calls)
        result = d.handle(sid, t['query'], registry, t.get('fail', False))
        calls = d.calls[before:]
        state = d.sessions[sid].copy()
        expected = t['expected']
        actual = {'action': result['action'], 'target': result['target'], 'state': [state['current'], state['previous']], 'calls': len(calls)}
        if 'fields' in expected:
            actual['fields'] = result['fields']
        if 'tool' in expected:
            actual['tool'] = calls[0][1] if len(calls) == 1 else None
        st.append(dict(t, actual=actual, details=result, tool_calls=calls, passed=actual == expected))
    times = {}
    for name, fn in [('V96', router.base), ('V97', router.classify)]:
        for r in rows:
            fn(r['query'])
        ts = []
        for _ in range(10):
            for r in rows:
                t = time.perf_counter_ns()
                fn(r['query'])
                ts.append((time.perf_counter_ns() - t) / 1000000.0)
        times[name] = {'n': len(ts), 'mean_ms': statistics.mean(ts), 'p95_ms': float(np.percentile(ts, 95))}
    b, m = (metrics('baseline'), metrics('route'))
    passed = sum((r['passed'] for r in st))
    summary = {'status': 'AI_DRAFT_CPU_DIAGNOSTIC_ONLY', 'V96': b, 'V97': m, 'state': {'passed': passed, 'total': len(st), 'failed_ids': [r['id'] for r in st if not r['passed']]}, 'timing': times, 'provisional_gate': m['accuracy'] >= 0.95 and m['rejected'] == m['unsupported'] and (m['clarify_correct'] == m['clarify_expected']) and (passed == len(st)), 'real_tool_calls': 0, 'acceptance_ready': False, 'model_unchanged': True, 'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__}, 'locks': locks}
    for n, o in [('SUMMARY.json', summary), ('STATE_EVENTS.json', st)]:
        (out / n).write_text(json.dumps(o, ensure_ascii=False, indent=2), encoding='utf8')
    for n, rs in [('ROUTE_EVENTS.csv', events), ('ROUTE_ERRORS.csv', [r for r in events if not r['correct']])]:
        with (out / n).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(events[0]))
            w.writeheader()
            w.writerows(rs)
    with zipfile.ZipFile(out / 'PRD33_1127_V97_GUARDED_DISPATCH_RESULTS.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for n in ['SUMMARY.json', 'STATE_EVENTS.json', 'ROUTE_EVENTS.csv', 'ROUTE_ERRORS.csv']:
            z.write(out / n, n)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L7: Narrow capability boundary, not general intent classification. Entire mixed request is blocked
# Original L8: on a positive commerce action; negated or metalinguistic mentions get clarification.
# Original L17: Longest first so e.g. 手提包 does not become another separate alias.
# Original L33: This is a heuristic decision margin, not calibrated confidence.
# Original L41: Do not guess from a multi-object or comparative reference.
# Original L45: explicit selectors take precedence over state; conflicting historical request is ambiguous
