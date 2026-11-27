# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Prepare cases for the V99 routing evaluation."""
import json
from pathlib import Path
H = Path(__file__).parent
reg = {'mix': [dict(id='t', category='top', position='left'), dict(id='b', category='bag', position='center'), dict(id='o', category='outerwear', position='right')]}
c = []

def a(s, q, action, target, cur, prev, n, image='1', fields=None, fail=False):
    """Implement the a operation in this experiment.

    Args:
        s: Input to the operation; see its use in the implementation.
        q: Input to the operation; see its use in the implementation.
        action: Input to the operation; see its use in the implementation.
        target: Input to the operation; see its use in the implementation.
        cur: Input to the operation; see its use in the implementation.
        prev: Input to the operation; see its use in the implementation.
        n: Input to the operation; see its use in the implementation.
        image: Input to the operation; see its use in the implementation.
        fields: Input to the operation; see its use in the implementation.
        fail: Input to the operation; see its use in the implementation."""
    e = dict(action=action, target=target, state=[cur, prev], calls=n)
    if fields is not None:
        e['fields'] = fields
    c.append(dict(id=f'C{len(c) + 1:02}', session=s, image=image, query=q, registry='mix', expected=e, fail=fail))
a('a', '左边衬衫是什么颜色？', 'attribute', 't', 't', None, 1)
a('a', '那件衣服的颜色和面料呢？', 'attribute', 't', 't', None, 1, fields=['color', 'material'])
a('a', '它是什么颜色？', 'attribute', 't', 't', None, 1, fields=['color'])
a('a', '那件衣服的颜色和价格呢？', 'reject', None, 't', None, 0)
a('a', '那件衣服的颜色是什么意思？', 'clarify', None, 't', None, 0)
a('a', '不是那件衣服的颜色呢？', 'clarify', None, 't', None, 0)
a('a', '中间的包是什么颜色？', 'attribute', 'b', 'b', 't', 1)
a('a', '那件衣服是什么颜色？', 'clarify', None, 'b', 't', 0)
a('a', '那件衣服的颜色和面料呢？', 'clarify', None, 'b', 't', 0)
a('a', '它是什么颜色？', 'attribute', 'b', 'b', 't', 1)
a('a', '那件衣服的颜色和面料呢？', 'clarify', None, None, None, 0, image='2')
a('b', '它是什么颜色？', 'clarify', None, None, None, 0)
a('a', '右边衣服是什么颜色？', 'attribute', 'o', 'o', 'b', 1)
a('a', '那件服装的材质呢？', 'attribute', 'o', 'o', 'b', 1, fields=['material'])
a('a', '那件衣服的颜色和面料呢？', 'tool_error', 'o', 'o', 'b', 1, fields=['color', 'material'], fail=True)
a('a', '请清除当前目标。', 'cleared', None, None, None, 0)
a('a', '它是什么颜色？', 'clarify', None, None, None, 0)
(H / 'V99_CHALLENGE.json').write_text(json.dumps(dict(registries=reg, cases=c), ensure_ascii=False, indent=2), encoding='utf8')
