# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V108: use existing local PRD31 predicted boxes; no live detector or oracle fallback."""
import argparse, base64, io, json, math, os, shutil, statistics, time, zipfile
from pathlib import Path
from PIL import Image, ImageDraw
from integration import load_router, v99
from v104 import Client
ROOT = Path(__file__).resolve().parent
CATS = {'top': '上衣', 'outerwear': '外套', 'pants': '裤子', 'skirt': '半身裙', 'dress': '连衣裙', 'bag': '背包', 'shoe': '鞋子', 'accessory': '帽子'}
POS = {'left': '左边', 'center': '中间', 'right': '右边'}
COLORS = {'black', 'white', 'red', 'blue', 'green', 'yellow', 'brown', 'gray', 'grey', 'pink', 'purple', 'orange', 'beige', 'navy', 'multicolor'}
PROMPT = 'What is the main color of the target item, excluding the background? Answer with only one English color word.'

def norm(s):
    """Implement the norm operation in this experiment.

    Args:
        s: Input to the operation; see its use in the implementation. Accesses: .lower.

    Returns:
        result of {'grey': 'gray'}.get. See the branches below for exact values."""
    s = s.lower().strip(' .!。') if isinstance(s, str) else ''
    return {'grey': 'gray'}.get(s, s)

def bbox(b, w, h):
    """Require finite XYXY coordinates strictly inside the image bounds.

    Args:
        b: Second operand or bounding-box input, as used below.
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.

    Returns:
        list. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    if not isinstance(b, list) or len(b) != 4 or any((type(x) not in (int, float) or not math.isfinite(x) for x in b)):
        raise ValueError('invalid bbox')
    x1, y1, x2, y2 = b
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError('bbox outside image; check coordinate format')
    return [x1, y1, x2, y2]

def pos(b, w):
    """Derive the left/center/right position from the normalized box center.

    Args:
        b: Second operand or bounding-box input, as used below. Accesses: [0], [2].
        w: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    x = (b[0] + b[2]) / 2 / w
    return 'left' if x < 1 / 3 else 'right' if x >= 2 / 3 else 'center'

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: [2], [0], [3], [1].
        b: Second operand or bounding-box input, as used below. Accesses: [2], [0], [3], [1].

    Returns:
        0.0, computed result. See the branches below for exact values."""
    if not a:
        return 0.0
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

def pad(im, b):
    """Crop the validated box and pad to multiples of 28, rejecting sides above 2048.

    Args:
        im: Image input. Accesses: .crop.
        b: Second operand or bounding-box input, as used below.

    Returns:
        computed result. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    x1, y1, x2, y2 = b
    roi = im.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)))
    w, h = roi.size
    W, H = (max(224, math.ceil(w / 28) * 28), max(224, math.ceil(h / 28) * 28))
    # Prevent hidden resize from changing the visual input and coordinate semantics.
    if max(W, H) > 2048:
        raise ValueError('ROI exceeds max side 2048; no silent resize')
    canvas = Image.new('RGB', (W, H), (245, 245, 245))
    canvas.paste(roi, ((W - w) // 2, (H - h) // 2))
    buf = io.BytesIO()
    canvas.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()

def load_manifest(path, strict=True):
    """Validate scene IDs, EXIF orientation, image dimensions, predicted boxes and case labels.

    Args:
        path: Path of the local artifact. Accesses: .read_text, .parent.
        strict: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    data = json.loads(path.read_text(encoding='utf-8'))
    scenes = data['scenes']
    out = []
    seen = set()
    n = 0
    if not isinstance(scenes, list) or not scenes:
        raise ValueError('no scenes')
    for s in scenes:
        sid = s['id']
        p = Path(s['image'])
        p = p if p.is_absolute() else path.parent / p
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError('duplicate or invalid scene ID')
        seen.add(sid)
        with Image.open(p) as im:
            if im.getexif().get(274, 1) != 1:
                raise ValueError('EXIF orientation not normalized; align image and coordinates locally')
            w, h = im.size
        if s.get('width', w) != w or s.get('height', h) != h:
            raise ValueError('image dimensions mismatch')
        preds = {}
        for d in s['predictions']:
            k = d['id']
            c = d['category']
            if not isinstance(k, str) or not k or k in preds or (c not in CATS):
                raise ValueError('invalid predicted ID/category')
            b = bbox(d['bbox_xyxy'], w, h)
            preds[k] = dict(id=k, category=c, bbox_xyxy=b, position=pos(b, w))
        cases = []
        for c in s['cases']:
            gt = bbox(c['gt_bbox_xyxy'], w, h)
            cat = c['gt_category']
            color = norm(c.get('expected_color'))
            if cat not in CATS or not isinstance(c['query'], str) or (not c['query'].strip()):
                raise ValueError('invalid case')
            # Independent reference labels are needed only for evaluation, not tool input.
            if strict and color not in COLORS:
                raise ValueError('each case needs independent English color label; inspect local manifest')
            cases.append(dict(query=c['query'], gt_bbox_xyxy=gt, gt_category=cat, expected_color=color))
            n += 1
        if cases:
            out.append((sid, p, preds, cases))
    if not 1 <= n <= 20:
        raise ValueError('require 1–20 frozen cases')
    return (out, n)

class Vision:
    """Vision encapsulates the state and operations for this experiment.

    Public methods: ask."""

    def __init__(self, client):
        self.client = client
        self.calls = []

    def ask(self, img):
        """Implement the ask operation in this experiment.

        Args:
            img: Input to the operation; see its use in the implementation.

        Returns:
            `ans`. See the branches below for exact values.

        Raises:
            ValueError: When its explicit validation branch is reached."""
        t = time.perf_counter()
        event = {'ok': False}
        self.calls.append(event)
        try:
            body = {'model': self.client.model, 'temperature': 0, 'max_tokens': 12, 'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': img}}, {'type': 'text', 'text': PROMPT}]}]}
            ans = self.client.request('/chat/completions', body)['choices'][0]['message']['content']
            if not isinstance(ans, str) or not ans.strip():
                raise ValueError('empty answer')
            event['ok'] = True
            return ans
        finally:
            event['ms'] = (time.perf_counter() - t) * 1000

class Fixture:
    """Fixture encapsulates the state and operations for this experiment.

    Public methods: ask."""

    def __init__(self):
        self.calls = []

    def ask(self, img):
        """Implement the ask operation in this experiment.

        Args:
            img: Input to the operation; see its use in the implementation. Accesses: .split.

        Returns:
            computed result. See the branches below for exact values."""
        im = Image.open(io.BytesIO(base64.b64decode(img.split(',')[1])))
        self.calls.append({'ok': True, 'ms': 0})
        pixels = list(im.getdata())
        return 'red' if pixels.count((200, 0, 0)) > pixels.count((0, 0, 200)) else 'blue'

def run(scenes, vision):
    """Execute the experiment procedure defined by this module.

    Args:
        scenes: Input to the operation; see its use in the implementation.
        vision: Input to the operation; see its use in the implementation. Accesses: .ask, .calls.

    Returns:
        `rows`. See the branches below for exact values."""
    router = load_router()
    rows = []
    for sid, p, preds, cases in scenes:
        t = time.perf_counter()
        with Image.open(p) as raw:
            im = raw.convert('RGB')
        load_ms = (time.perf_counter() - t) * 1000
        reg = [{k: d[k] for k in ('id', 'category', 'position')} for d in preds.values()]

        def handler(payload):
            """Implement the handler operation in this experiment.

            Args:
                payload: Structured request data. Accesses: ['target_id'], ['image_id'], ['fields'].

            Returns:
                result of dict. See the branches below for exact values.

            Raises:
                ValueError: When its explicit validation branch is reached."""
            if payload['image_id'] != sid or payload['fields'] != ['color']:
                raise ValueError('unsupported tool request')
            d = preds[payload['target_id']]
            ans = vision.ask(pad(im, d['bbox_xyxy']))
            return dict(ok=True, image_id=sid, target_id=d['id'], fields=payload['fields'], data={'color': ans})
        adapter = v99.Adapter(router, {'attribute': handler})
        for j, c in enumerate(cases):
            before = len(vision.calls)
            t = time.perf_counter()
            r = adapter.handle(dict(session_id='case-' + str(j), image_id=sid, instances=reg, query=c['query']))
            dt = (time.perf_counter() - t) * 1000
            d = preds.get(r['result'].get('target'))
            overlap = iou(d['bbox_xyxy'], c['gt_bbox_xyxy']) if d else 0
            attempts = len(vision.calls) - before
            available = any((d0['category'] == c['gt_category'] and iou(d0['bbox_xyxy'], c['gt_bbox_xyxy']) >= 0.5 for d0 in preds.values()))
            bound = bool(d and d['category'] == c['gt_category'] and (overlap >= 0.5) and (r['result']['action'] == 'attribute') and (attempts == 1))
            ans = (r['data'] or {}).get('color')
            correct = norm(ans) == c['expected_color']
            rows.append(dict(scene=sid, case=j, query=c['query'], target=r['result'].get('target'), action=r['result']['action'], reason=r['result']['reason'], iou=round(overlap, 4), detector_candidate_available=available, binding_pass=bound, color_pass=correct, joint_pass=bound and correct, expected_color=c['expected_color'], answer=ans, query_ms=round(dt, 3), image_load_ms=round(load_ms, 3), http_attempts=attempts))
    return rows

def timing(v):
    """Implement the timing operation in this experiment.

    Args:
        v: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return {'n': len(v), 'mean_ms': round(statistics.mean(v), 3), 'p95_nearest_rank_ms': round(sorted(v)[math.ceil(0.95 * len(v)) - 1], 3)} if v else None

def summary(rows, vision, phase):
    """Aggregate the experiment evidence without changing the underlying records.

    Args:
        rows: Input to the operation; see its use in the implementation.
        vision: Input to the operation; see its use in the implementation. Accesses: .calls.
        phase: Input to the operation; see its use in the implementation.

    Returns:
        result of dict. See the branches below for exact values."""
    return dict(phase=phase, cases=len(rows), detector_candidate_available=sum((x['detector_candidate_available'] for x in rows)), binding_pass=sum((x['binding_pass'] for x in rows)), color_pass=sum((x['color_pass'] for x in rows)), joint_pass=sum((x['joint_pass'] for x in rows)), http_attempts=len(vision.calls) if phase == 'live' else 0, http_success=sum((x['ok'] for x in vision.calls)) if phase == 'live' else 0, query_timing_all=timing([x['query_ms'] for x in rows]), query_timing_called=timing([x['query_ms'] for x in rows if x['http_attempts']]), http_timing=timing([x['ms'] for x in vision.calls if x['ok']]) if phase == 'live' else None, acceptance_ready=False, limitations='Recorded predicted boxes; detector runtime excluded, image decode excluded from query timing. Color only. Position is center x thirds. No mask, no oracle fallback. Summary contains aggregate counts only. Fixture not real inference.')

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression.

    Returns:
        computed result. See the branches below for exact values.

    Raises:
        AssertionError: When its explicit validation branch is reached."""
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / 'im.png'
        im = Image.new('RGB', (448, 224), (245, 245, 245))
        dr = ImageDraw.Draw(im)
        dr.rectangle((30, 40, 149, 159), fill=(200, 0, 0))
        dr.rectangle((298, 40, 417, 159), fill=(0, 0, 200))
        im.save(p)
        pred = [dict(id='r', category='top', bbox_xyxy=[28, 38, 151, 162]), dict(id='b', category='top', bbox_xyxy=[296, 38, 419, 162])]
        cases = [dict(query=POS[side] + '衬衫是什么颜色？', gt_bbox_xyxy=b, gt_category='top', expected_color=c) for side, b, c in [('left', [30, 40, 150, 160], 'red'), ('right', [298, 40, 418, 160], 'blue')]]
        m = Path(t) / 'm.json'
        m.write_text(json.dumps({'scenes': [dict(id='scene1', image=str(p), predictions=pred, cases=cases), dict(id='scene2', image=str(p), predictions=pred[:1], cases=cases)]}))
        s, n = load_manifest(m)
        v = Fixture()
        rows = run(s, v)
        assert [r['joint_pass'] for r in rows] == [True, True, True, False], rows
        assert not rows[-1]['detector_candidate_available'] and rows[-1]['http_attempts'] == 0
        assert iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0
        try:
            bbox([0, 0, 449, 100], 448, 224)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid bbox accepted')
        return summary(rows, v, 'selftest') | {'checks_passed': 7, 'expected_missing_detection_cases': 1}

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'preflight', 'live'], default='selftest')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--timeout', type=float, default=30)
    a = p.parse_args()
    if a.phase == 'selftest':
        print(json.dumps(selftest(), indent=2))
        return
    if not a.manifest or not a.confirm_local_model or (not 0 < a.timeout <= 120):
        p.error('manifest, local model confirmation and valid timeout required')
    scenes, n = load_manifest(a.manifest)
    load_router()
    client = Client(8000, a.timeout)
    client.discover()
    if a.phase == 'preflight':
        print(json.dumps({'scenes': len(scenes), 'cases': n, 'model_id_match': True, 'gpu_calls': 0}))
        return
    if not a.allow_live_gpu:
        p.error('explicit GPU permission required')
    vision = Vision(client)
    rows = run(scenes, vision)
    s = summary(rows, vision, 'live')
    out = ROOT / 'LOCAL_ONLY_OUTPUT'
    out.mkdir(exist_ok=True)
    (out / 'EVENTS_DO_NOT_UPLOAD.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    latest = ROOT.parent / '00_PRD_LATEST' / 'by_name'
    latest.mkdir(parents=True, exist_ok=True)
    z = latest / 'PRD33_1127_V108_LIVE_RESULTS.zip'
    tmp = z.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as f:
        f.writestr('SUMMARY.json', json.dumps(s, indent=2))
    os.replace(tmp, z)
    print(json.dumps(s, indent=2))
    print('LATEST:', z)
if __name__ == '__main__':
    main()
