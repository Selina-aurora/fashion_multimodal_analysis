# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Explicit standard COCO bbox inputs only. Run locally; never upload manifest."""
import argparse, json, collections
from pathlib import Path
from v108 import CATS, POS, COLORS, pos, norm

def xyxy(b):
    """Implement the xyxy operation in this experiment.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        list. See the branches below for exact values."""
    x, y, w, h = b
    return [x, y, x + w, y + h]

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--image-root', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('LOCAL_MANIFEST.json'))
    p.add_argument('--score', type=float, required=True, help='frozen detector confidence threshold')
    p.add_argument('--max-cases', type=int, default=20)
    a = p.parse_args()
    if not 0 <= a.score <= 1 or not 1 <= a.max_cases <= 20:
        p.error('invalid limits')
    gt = json.loads(a.annotations.read_text())
    pred = json.loads(a.predictions.read_text())
    assert isinstance(pred, list), 'expected COCO detection results list'
    cat = {c['id']: c['name'].lower() for c in gt['categories']}
    images = {i['id']: i for i in gt['images']}
    g = collections.defaultdict(list)
    d = collections.defaultdict(list)
    for x in gt['annotations']:
        if not x.get('iscrowd') and cat.get(x['category_id']) in CATS:
            g[x['image_id']].append(x)
    for x in pred:
        if x['image_id'] not in images:
            raise ValueError('prediction image ID not in annotation images')
        if x['category_id'] not in cat:
            raise ValueError('prediction category ID not in annotation categories')
        if cat[x['category_id']] in CATS and x['score'] >= a.score:
            d[x['image_id']].append(x)
    if not g:
        raise ValueError('no supported canonical categories: ' + ','.join(CATS))
    out = []
    n = 0
    missing = 0
    for k in sorted(g, key=str):
        im = images[k]
        w, h = (im['width'], im['height'])
        path = (a.image_root / im['file_name']).resolve()
        cases = []
        groups = collections.Counter(((cat[x['category_id']], pos(xyxy(x['bbox']), w)) for x in g[k]))
        for x in sorted(g[k], key=lambda x: str(x['id'])):
            c = cat[x['category_id']]
            b = xyxy(x['bbox'])
            side = pos(b, w)
            if groups[c, side] != 1:
                continue
            color = norm(x.get('color') or (x.get('attributes') or {}).get('color'))
            color = color if color in COLORS else ''
            missing += not bool(color)
            cases.append(dict(query=POS[side] + CATS[c] + '是什么颜色？', gt_bbox_xyxy=b, gt_category=c, expected_color=color))
            n += 1
            if n >= a.max_cases:
                break
        if cases:
            out.append(dict(id='scene-' + str(len(out) + 1), image=str(path), width=w, height=h, predictions=[dict(id='pred-' + str(i + 1), category=cat[x['category_id']], bbox_xyxy=xyxy(x['bbox'])) for i, x in enumerate(d[k])], cases=cases))
        if n >= a.max_cases:
            break
    if not n:
        raise ValueError('no unambiguous cases')
    a.out.write_text(json.dumps(dict(scenes=out), ensure_ascii=False, indent=2))
    print(json.dumps(dict(scenes=len(out), cases=n, missing_independent_color_labels=missing, local_manifest_only=True), indent=2))
if __name__ == '__main__':
    main()
