# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V66 supervised part localization pilot, positive-only queries on geometric parent proposals."""
import argparse, collections as C, hashlib, io, json, math, random, statistics, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from gt_recovery import decode
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
S = 160
SEED = 20261124
EPOCHS = 5
IDS = list(range(27, 46))
K = len(IDS)

def need(b, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        b: Second operand or bounding-box input, as used below.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not b:
        raise RuntimeError(m)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of h.hexdigest. See the branches below for exact values."""
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, d):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below.
        d: Input to the operation; see its use in the implementation."""
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def frozen():
    """Load or verify the frozen assets used as the comparison reference.

    Returns:
        `p`. See the branches below for exact values."""
    for n, h in read(R / 'lock.json').items():
        need(sha(R / n) == h, 'REFERENCE_DRIFT:' + n)
    p = read(R / 'V65_1_PLAN.json')
    a = p['images']
    need(len(a) == 1204 and len({x['image_sha256'] for x in a}) == 1204 and (len({x['image_id'] for x in a}) == 1204), 'IDENTITY')
    need(all((x['license'] in (0, 6) for x in a)), 'LICENSE')
    need(read(R / 'V65_2_SUMMARY.json')['data_authorization_user_attested'], 'PREVIOUS_ATTESTATION_MISSING')
    return p

def bbox(m):
    """Derive or validate the bounding box using the local coordinate convention.

    Args:
        m: Failure message or metric input, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    y, x = np.where(m > 0)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)] if len(x) else None

def crop_box(m):
    """Implement the crop box operation in this experiment.

    Args:
        m: Failure message or metric input, as used below. Accesses: .shape.

    Returns:
        list. See the branches below for exact values."""
    h, w = m.shape
    x, y, X, Y = bbox(m)
    px = max(4, round(0.12 * (X - x)))
    py = max(4, round(0.12 * (Y - y)))
    return [max(0, x - px), max(0, y - py), min(w, X + px), min(h, Y + py)]

def resize_mask(m, size):
    """Implement the resize mask operation in this experiment.

    Args:
        m: Failure message or metric input, as used below.
        size: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return np.asarray(Image.fromarray((m > 0).astype('uint8') * 255).resize(size, Image.Resampling.NEAREST)) > 0

def tensor_input(im, parent, box):
    """Implement the tensor input operation in this experiment.

    Args:
        im: Image input. Accesses: .crop.
        parent: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.

    Returns:
        result of np.concatenate. See the branches below for exact values."""
    x, y, X, Y = box
    rgb = np.asarray(im.crop(tuple(box)).resize((S, S), Image.Resampling.BILINEAR))
    m = resize_mask(parent[y:Y, x:X], (S, S))
    return np.concatenate([rgb.transpose(2, 0, 1), m[None].astype('uint8') * 255], axis=0)

def query_groups(garments, parts):
    """Implement the query groups operation in this experiment.

    Args:
        garments: Input to the operation; see its use in the implementation. Accesses: .items.
        parts: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    groups = {}
    cnt = C.Counter()
    for aid, c, m in parts:
        parents = [pid for pid, g in garments.items() if np.logical_and(m, g).sum() / m.sum() >= 0.8]
        status = 'unique' if len(parents) == 1 else 'ambiguous' if parents else 'unbound'
        cnt[status] += 1
        if status == 'unique':
            groups.setdefault((parents[0], c), []).append(aid)
    return (groups, cnt)

def input_image(x, z):
    """Implement the input image operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: ['source'], ['image_sha256'], ['size'].
        z: Input to the operation; see its use in the implementation. Accesses: .read.

    Returns:
        `im`. See the branches below for exact values."""
    s = x['source']
    raw = Path(s['path']).read_bytes() if 'path' in s else z.read(s['member'])
    need(hashlib.sha256(raw).hexdigest() == x['image_sha256'], 'IMAGE_HASH')
    im = Image.open(io.BytesIO(raw)).convert('RGB')
    need(im.size == tuple(x['size']), 'IMAGE_SIZE')
    return im

def prepare():
    """Prepare the experiment inputs and output artifacts before the requested phase."""
    p = frozen()
    ap = Path(p['annotation_path'])
    need(sha(ap) == p['annotation_sha256'], 'ANN_HASH')
    d = read(ap)
    anns = {int(a['id']): a for a in d['annotations']}
    ims = {int(a['id']): a for a in d['images']}
    names = {int(a['id']): a['name'] for a in d['categories']}
    need(set(names) == set(range(46)) and names[23] == 'shoe', 'ONTOLOGY')
    cache = O / 'cache'
    cache.mkdir(exist_ok=True)
    need(not (O / 'PLAN.json').exists(), 'PLAN_EXISTS')
    rows = []
    diag = {s: C.Counter() for s in ('train', 'dev')}
    counts = {s: C.Counter() for s in diag}
    with zipfile.ZipFile(p['source_archive']) as z:
        for i, x in enumerate(p['images']):
            need(int(ims[x['image_id']]['license']) == x['license'], 'LICENSE_DRIFT')
            im = input_image(x, z)
            w, h = im.size
            gar = {}
            parts = []
            for aid in x['annotation_ids']:
                a = anns[aid]
                need(int(a['image_id']) == x['image_id'], 'ANNOTATION_BINDING')
                c = int(a['category_id'])
                m = decode(a['segmentation'], w, h) > 0
                need(m.shape == (h, w) and m.any(), 'MASK_INVALID')
                if c <= 12:
                    gar[aid] = m
                elif c in IDS:
                    parts.append((aid, c, m))
            groups, cnt = query_groups(gar, parts)
            diag[x['split']].update(cnt)
            lookup = {aid: m for aid, c, m in parts}
            byparent = C.defaultdict(list)
            for (pid, c), aids in groups.items():
                byparent[pid].append((c, aids))
            for pid, qs in byparent.items():
                box = crop_box(gar[pid])
                a, b, A, B = box
                inp = tensor_input(im, gar[pid], box)
                targets = []
                meta = []
                for c, aids in sorted(qs):
                    mask = np.logical_or.reduce([lookup[k] for k in aids])
                    small = resize_mask(mask[b:B, a:A], (S, S))
                    targets.append(small.astype('uint8'))
                    meta.append({'category': c, 'part_ids': aids, 'pixels': int(mask.sum()), 'bbox': bbox(mask), 'crop_coverage': float(mask[b:B, a:A].sum() / mask.sum()), 'resized_positive': bool(small.any())})
                    counts[x['split']][c] += 1
                dest = cache / f"{x['image_id']}_{pid}.npz"
                np.savez_compressed(dest, x=inp, y=np.stack(targets))
                rows.append({'image_id': x['image_id'], 'image_sha256': x['image_sha256'], 'parent_id': pid, 'split': x['split'], 'box': box, 'queries': meta, 'cache': str(dest.relative_to(O)), 'cache_sha256': sha(dest)})
            if (i + 1) % 100 == 0:
                print('prepare', i + 1, '/', len(p['images']), flush=True)
    need(rows and all((counts[s] for s in counts)), 'NO_CASES')
    need(not {r['image_sha256'] for r in rows if r['split'] == 'train'} & {r['image_sha256'] for r in rows if r['split'] == 'dev'}, 'LEAK')
    plan = {'source_plan_sha256': sha(R / 'V65_1_PLAN.json'), 'annotation_sha256': p['annotation_sha256'], 'names': {str(c): names[c] for c in IDS}, 'cases': rows, 'diagnostic_only': True}
    write(O / 'PLAN.json', plan)
    write(O / 'PREP.json', {'status': 'READY', 'plan_sha256': sha(O / 'PLAN.json'), 'parent_groups': dict(C.Counter((r['split'] for r in rows))), 'query_counts': {s: dict(v) for s, v in counts.items()}, 'association': {s: dict(v) for s, v in diag.items()}, 'tiny_resized_empty': dict(C.Counter((r['split'] for r in rows for q in r['queries'] if not q['resized_positive']))), 'parent_binding': 'geometric candidate, not verified GT', 'negative_queries': 'not evaluated'})
    print(read(O / 'PREP.json'))

def build(torch):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .cat.

    Returns:
        result of Net. See the branches below for exact values."""
    nn = torch.nn

    def block(a, b):
        """Implement the block operation in this experiment.

        Args:
            a: Parsed configuration or first operand, as used below.
            b: Second operand or bounding-box input, as used below.

        Returns:
            result of nn.Sequential. See the branches below for exact values."""
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class Net(nn.Module):
        """Net encapsulates the state and operations for this experiment.

        Public methods: forward.
        Base classes: nn.Module."""

        def __init__(self):
            super().__init__()
            self.a = block(4, 16)
            self.b = block(16, 32)
            self.c = block(32, 64)
            self.d = block(64, 96)
            self.u = block(96 + 64, 64)
            self.v = block(64 + 32, 32)
            self.w = block(32 + 16, 16)
            self.out = nn.Conv2d(16, K, 1)

        def forward(self, x):
            """Compute the model forward pass for the supplied input tensors.

            Args:
                x: Input to the operation; see its use in the implementation.

            Returns:
                result of self.out. See the branches below for exact values."""
            f = nn.functional
            a = self.a(x)
            b = self.b(f.max_pool2d(a, 2))
            c = self.c(f.max_pool2d(b, 2))
            d = self.d(f.max_pool2d(c, 2))
            u = self.u(torch.cat([f.interpolate(d, size=c.shape[-2:], mode='bilinear', align_corners=False), c], 1))
            v = self.v(torch.cat([f.interpolate(u, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1))
            w = self.w(torch.cat([f.interpolate(v, size=a.shape[-2:], mode='bilinear', align_corners=False), a], 1))
            return self.out(w)
    return Net()

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of float. See the branches below for exact values."""
    return float(np.logical_and(a, b).sum() / max(1, np.logical_or(a, b).sum()))

def boxiou(a, b):
    """Compute box intersection-over-union for the supplied coordinates.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        0.0, computed result. See the branches below for exact values."""
    if a is None or b is None:
        return 0.0
    x, y, X, Y = a
    u, v, U, V = b
    inter = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return inter / max(1, (X - x) * (Y - y) + (U - u) * (V - v) - inter)

def paste(m, box, size):
    """Implement the paste operation in this experiment.

    Args:
        m: Failure message or metric input, as used below.
        box: Input to the operation; see its use in the implementation.
        size: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    w, h = size
    x, y, X, Y = box
    out = np.zeros((h, w), bool)
    out[y:Y, x:X] = resize_mask(m, (X - x, Y - y))
    return out

def train(allow, auth):
    """Run the declared training procedure and record its results.

    Args:
        allow: Input to the operation; see its use in the implementation.
        auth: Input to the operation; see its use in the implementation."""
    need(allow and auth, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    p = frozen()
    plan = read(O / 'PLAN.json')
    need(sha(O / 'PLAN.json') == read(O / 'PREP.json')['plan_sha256'] and plan['source_plan_sha256'] == sha(R / 'V65_1_PLAN.json'), 'PLAN_HASH')
    need(not (O / 'checkpoint_v66.pth').exists(), 'CHECKPOINT_EXISTS')
    import torch
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    train_rows = [r for r in plan['cases'] if r['split'] == 'train']
    dev_rows = [r for r in plan['cases'] if r['split'] == 'dev']
    entries = []
    priors = np.zeros((K, S, S), np.float64)
    nums = np.zeros(K, int)
    for r in plan['cases']:
        file = O / r['cache']
        need(sha(file) == r['cache_sha256'], 'CACHE_HASH')
        if r['split'] == 'train':
            with np.load(file, allow_pickle=False) as f:
                for j, q in enumerate(r['queries']):
                    if not q['resized_positive']:
                        continue
                    c = q['category'] - 27
                    entries.append((file, j, c))
                    priors[c] += f['y'][j]
                    nums[c] += 1
    need(entries, 'TRAIN_EMPTY')
    priors = priors / np.maximum(nums[:, None, None], 1) >= 0.5

    class DS(torch.utils.data.Dataset):
        """DS encapsulates the state and operations for this experiment.
        Base classes: torch.utils.data.Dataset."""

        def __len__(self):
            return len(entries)

        def __getitem__(self, i):
            path, j, c = entries[i]
            with np.load(path, allow_pickle=False) as f:
                x = f['x'].copy()
                y = f['y'][j].copy()
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy()
                y = y[:, ::-1].copy()
            return (torch.from_numpy(x), torch.from_numpy(y), c)
    weights = [1 / math.sqrt(nums[c]) for _, _, c in entries]
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(entries), replacement=True, generator=torch.Generator().manual_seed(SEED))
    loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0)
    m = build(torch).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    history = []
    for ep in range(EPOCHS):
        m.train()
        losses = []
        for x, y, c in loader:
            x = x.cuda().float() / 255.0
            y = y.cuda().float()
            c = c.cuda()
            z = m(x)[torch.arange(len(x), device='cuda'), c]
            prob = z.sigmoid()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + (1 - (2 * (prob * y).sum((1, 2)) + 1) / ((prob + y).sum((1, 2)) + 1)).mean()
            need(torch.isfinite(loss).item(), 'NONFINITE')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        history.append({'epoch': ep + 1, 'steps': len(losses), 'mean_loss': statistics.mean(losses), 'losses': losses})
        print('epoch', ep + 1, history[-1]['mean_loss'], flush=True)
    write(O / 'LOSSES.json', history)
    ck = O / 'checkpoint_v66.pth'
    torch.save({'model': m.state_dict(), 'plan_sha256': sha(O / 'PLAN.json'), 'size': S, 'classes': plan['names'], 'train_counts': nums.tolist()}, ck)
    m.eval()
    ap = Path(p['annotation_path'])
    need(sha(ap) == p['annotation_sha256'], 'ANN_DRIFT')
    d = read(ap)
    anns = {int(a['id']): a for a in d['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    records = []
    with zipfile.ZipFile(p['source_archive']) as z, torch.inference_mode():
        for i, r in enumerate(dev_rows):
            x = imgs[r['image_id']]
            im = input_image(x, z)
            w, h = im.size
            parent = decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            need(crop_box(parent) == r['box'], 'PARENT_BOX_DRIFT')
            box = r['box']
            if i == 0:
                t = torch.from_numpy(tensor_input(im, parent, box)).cuda().float()[None] / 255.0
                for _ in range(10):
                    m(t)
                torch.cuda.synchronize()
            for q in r['queries']:
                c = q['category'] - 27
                gt = np.logical_or.reduce([decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
                need(bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
                torch.cuda.synchronize()
                start = time.perf_counter()
                inp = torch.from_numpy(tensor_input(im, parent, box)).cuda().float()[None] / 255.0
                pred = (m(inp)[0, c].sigmoid() >= 0.5).cpu().numpy() if nums[c] else np.zeros((S, S), bool)
                full = paste(pred, box, (w, h))
                pb = bbox(full)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000
                prior = paste(priors[c], box, (w, h))
                bi = boxiou(pb, q['bbox'])
                records.append({'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'supported': bool(nums[c]), 'pred_bbox': pb, 'gt_bbox': q['bbox'], 'bbox_iou': bi, 'mask_iou': iou(full, gt), 'success': bi >= 0.5, 'prior_bbox_iou': boxiou(bbox(prior), q['bbox']), 'prior_mask_iou': iou(prior, gt), 'latency_ms': ms})
            if (i + 1) % 100 == 0:
                print('eval', i + 1, '/', len(dev_rows), flush=True)

    def summ(rr):
        """Implement the summ operation in this experiment.

        Args:
            rr: Evaluation or output records.

        Returns:
            mapping. See the branches below for exact values."""
        return {'n': len(rr), 'correct_bbox50': sum((x['success'] for x in rr)), 'bbox50_accuracy': statistics.mean((x['success'] for x in rr)), 'mask_iou_mean_all': statistics.mean((x['mask_iou'] for x in rr)), 'prior_bbox50': statistics.mean((x['prior_bbox_iou'] >= 0.5 for x in rr)), 'prior_mask_iou': statistics.mean((x['prior_mask_iou'] for x in rr)), 'mean_ms': statistics.mean((x['latency_ms'] for x in rr)), 'p95_ms': sorted((x['latency_ms'] for x in rr))[math.ceil(0.95 * len(rr)) - 1]}
    need(records, 'NO_EVALUATION')
    write(O / 'SUMMARY.json', {'status': 'DIAGNOSTIC_NOT_ACCEPTED', 'authorization_user_attested': True, 'device': torch.cuda.get_device_name(), 'checkpoint': str(ck), 'checkpoint_sha256': sha(ck), 'plan_sha256': sha(O / 'PLAN.json'), 'train_query_count': len(entries), 'train_counts': dict(zip(map(str, IDS), map(int, nums))), 'overall': summ(records), 'per_class': {plan['names'][str(c)]: summ([x for x in records if x['category'] == c]) for c in IDS if any((x['category'] == c for x in records))}, 'records': records, 'limits': ['GT parent mask supplied; geometry parent relation not human verified', 'positive queries only; no absence/negative evaluation', 'same category parts unioned, no left/right disambiguation', 'timing excludes disk, GT parent generation and language parsing', 'no formal PRD acceptance']})
    print('V66_COMPLETE', read(O / 'SUMMARY.json')['overall'])

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    frozen()
    import torch
    torch.set_num_threads(1)
    p = np.zeros((40, 50), bool)
    p[5:35, 5:40] = 1
    q = np.zeros_like(p)
    q[8:15, 12:25] = 1
    g, c = query_groups({1: p}, [(2, 27, q)])
    need(g == {(1, 27): [2]} and c['unique'] == 1, 'ASSOC')
    g, c = query_groups({1: p, 3: p}, [(2, 27, q)])
    need(not g and c['ambiguous'] == 1, 'AMBIG')
    box = crop_box(p)
    x = tensor_input(Image.new('RGB', (50, 40)), p, box)
    need(x.shape == (4, S, S), 'INPUT')
    a, b, A, B = box
    v = paste(resize_mask(q[b:B, a:A], (S, S)), box, (50, 40))
    need(iou(v, q) > 0.8 and boxiou(bbox(v), bbox(q)) > 0.8, 'PASTE')
    m = build(torch)
    z = m(torch.from_numpy(x[None]).float() / 255)
    need(z.shape == (1, K, S, S), 'OUTPUT')
    z.mean().backward()
    print('V66_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(O.glob('*.json')):
            z.write(p, p.relative_to(H))
        z.write(R / 'lock.json', 'reference/lock.json')
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'CRC')
    print(dest)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'prepare', 'train', 'pack'])
    a.add_argument('--allow-live-gpu', action='store_true')
    a.add_argument('--confirm-data-authorization', action='store_true')
    x = a.parse_args()
    try:
        {'selftest': selftest, 'prepare': prepare, 'train': lambda: train(x.allow_live_gpu, x.confirm_data_authorization), 'pack': pack}[x.phase]()
    except Exception as e:
        write(O / 'BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L58: Do not silently remove vanished tiny targets from dev; retain as zero target.
