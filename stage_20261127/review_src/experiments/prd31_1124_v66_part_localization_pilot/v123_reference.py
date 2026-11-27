# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V119: direct class-specific center/box detector pilot; frozen V69 features, DEV only."""
import argparse, hashlib, json, math, pathlib, shutil, statistics, time, traceback, zipfile
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v119'
DEST = H.parent / 'PRD31_1127_V119_DIRECT_PART_DETECTOR_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
SEED = 20261127
EPOCHS = 3
BATCH = 16
GRID = 40
K = 19

def need(x, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(msg)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of hashlib.file_digest(f, 'sha256').hexdigest. See the branches below for exact values."""
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(p, d):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix, .suffix.
        d: Input to the operation; see its use in the implementation."""
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(p)

def fresh():
    """Implement the fresh operation in this experiment."""
    need(not any((p.exists() for p in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')

def build(torch, base):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .no_grad, .cat.
        base: Input to the operation; see its use in the implementation. Accesses: .eval.

    Returns:
        result of Detector. See the branches below for exact values."""
    nn = torch.nn
    F = nn.functional

    class Detector(nn.Module):
        """Detector encapsulates the state and operations for this experiment.

        Public methods: train, forward.
        Base classes: nn.Module."""

        def __init__(self):
            super().__init__()
            self.base = base.eval()
            self.base.requires_grad_(False)
            self.p1 = nn.Conv2d(64, 48, 1)
            self.p2 = nn.Conv2d(128, 48, 1)
            self.p3 = nn.Conv2d(256, 48, 1)
            self.fuse = nn.Sequential(nn.Conv2d(145, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU())
            self.hm = nn.Conv2d(64, K, 1)
            self.reg = nn.Conv2d(64, K * 4, 1)
            nn.init.constant_(self.hm.bias, -2.19)
            nn.init.zeros_(self.reg.bias)

        def train(self, mode=True):
            """Run the declared training procedure and record its results.

            Args:
                mode: Input to the operation; see its use in the implementation.

            Returns:
                `self`. See the branches below for exact values."""
            super().train(mode)
            self.base.eval()
            return self

        def forward(self, x):
            """Compute the model forward pass for the supplied input tensors.

            Args:
                x: Input to the operation; see its use in the implementation. Accesses: .shape.

            Returns:
                2-element tuple. See the branches below for exact values."""
            with torch.no_grad():
                e = self.base.encoder
                s = e.relu(e.bn1(e.conv1((x[:, :3] - self.base.mean) / self.base.std)))
                l = e.layer1(e.maxpool(s))
                m = e.layer2(l)
                h = e.layer3(m)
            q = self.fuse(torch.cat([self.p1(l), F.interpolate(self.p2(m), size=l.shape[-2:], mode='bilinear', align_corners=False), F.interpolate(self.p3(h), size=l.shape[-2:], mode='bilinear', align_corners=False), F.interpolate(x[:, 3:4], size=l.shape[-2:], mode='nearest')], 1))
            return (self.hm(q), self.reg(q).reshape(x.shape[0], K, 4, *q.shape[-2:]))
    return Detector()

def targets(torch, y):
    """Implement the targets operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .exp, .stack, .arange, .minimum, .where.
        y: Input to the operation; see its use in the implementation. Accesses: .any, .ndim, .shape, .device, .flatten.

    Returns:
        4-element tuple. See the branches below for exact values."""
    need(y.ndim == 3 and y.shape[-2:] == (160, 160), 'GT_SHAPE')
    y = y > 0
    need(bool(y.flatten(1).any(1).all()), 'EMPTY_GT')

    def bounds(a):
        """Implement the bounds operation in this experiment.

        Args:
            a: Parsed configuration or first operand, as used below. Accesses: .shape, .device.

        Returns:
            2-element tuple. See the branches below for exact values."""
        n = a.shape[-1]
        i = torch.arange(n, device=a.device)[None, :]
        return (torch.where(a, i, n).amin(-1).float() * GRID / n, (torch.where(a, i, -1).amax(-1).float() + 1) * GRID / n)
    l, r = bounds(y.any(1))
    t, b = bounds(y.any(2))
    cx = (l + r) / 2
    cy = (t + b) / 2
    ix = cx.floor().long().clamp(0, GRID - 1)
    iy = cy.floor().long().clamp(0, GRID - 1)
    w = r - l
    h = b - t
    axis = torch.arange(GRID, device=y.device).float()
    sigma = (torch.minimum(w, h) / 6).clamp(0.75 * GRID / 40, 4 * GRID / 40)
    heat = torch.exp(-((axis[None, None, :] - ix[:, None, None]) ** 2 + (axis[None, :, None] - iy[:, None, None]) ** 2) / (2 * sigma[:, None, None] ** 2))
    reg = torch.stack((cx - ix, cy - iy, (w * 40 / GRID).log(), (h * 40 / GRID).log()), 1)
    return (heat, reg, ix, iy)

def loss_fn(torch, hm, reg, y, c):
    """Compute the training objective defined for this experiment arm.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .arange.
        hm: Input to the operation; see its use in the implementation.
        reg: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation. Accesses: .device.
        c: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    F = torch.nn.functional
    heat, tr, ix, iy = targets(torch, y)
    ar = torch.arange(len(y), device=y.device)
    z = hm[ar, c].float()
    pr = z.sigmoid()
    pos = heat.eq(1)
    neg = ~pos
    focal = (-(1 - pr).square() * F.logsigmoid(z) * pos - pr.square() * F.logsigmoid(-z) * (1 - heat).pow(4) * neg * (40 / GRID) ** 2).sum() / len(y)
    r = reg[ar, c, :, iy, ix].float()
    off = F.smooth_l1_loss(r[:, :2].sigmoid(), tr[:, :2], beta=0.1)
    size = F.smooth_l1_loss(r[:, 2:], tr[:, 2:], beta=0.5)
    return (focal + off + size, {'heat': float(focal.detach()), 'offset': float(off.detach()), 'size': float(size.detach())})

def decode(torch, hm, reg):
    """Decode the input using the experiment’s expected representation.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .stack.
        hm: Input to the operation; see its use in the implementation. Accesses: .shape, .sigmoid.
        reg: Input to the operation; see its use in the implementation. Accesses: .flatten.

    Returns:
        2-element tuple. See the branches below for exact values."""
    B, C, G, _ = hm.shape
    need(G == GRID, 'GRID')
    scores, idx = hm.sigmoid().flatten(2).max(-1)
    rr = reg.flatten(3).gather(3, idx[:, :, None, None].expand(B, C, 4, 1)).squeeze(-1)
    x = (idx % G).float() + rr[:, :, 0].sigmoid()
    y = (idx // G).float() + rr[:, :, 1].sigmoid()
    w = rr[:, :, 2].clamp(math.log(0.25 * 40 / G), math.log(40)).exp() * G / 40
    h = rr[:, :, 3].clamp(math.log(0.25 * 40 / G), math.log(40)).exp() * G / 40
    boxes = torch.stack((x - w / 2, y - h / 2, x + w / 2, y + h / 2), -1).clamp(0, G) / G
    return (boxes, scores)

def selftest(base=None):
    """Run the module’s embedded checks; passing is not full GPU regression.

    Args:
        base: Input to the operation; see its use in the implementation. Accesses: .training, .parameters."""
    import torch
    torch.set_num_threads(2)
    y = torch.zeros(3, 160, 160)
    y[0, 32:48, 64:80] = 1
    y[1, 8:12, 8:12] = 1
    y[1, 100:112, 120:136] = 1
    y[2, 159, 159] = 1
    heat, tr, ix, iy = targets(torch, y)
    need(tuple(heat.shape) == (3, 40, 40) and bool((heat.amax((1, 2)) == 1).all()), 'HEAT_PEAK')
    need(torch.allclose(tr[0, 2:].exp(), torch.tensor([4.0, 4.0])), 'SIZE')
    need(tuple(ix.tolist()) == (18, 18, 39) and tuple(iy.tolist()) == (10, 15, 39), 'CENTER')
    z = torch.full((3, K, GRID, GRID), -10.0)
    r = torch.zeros(3, K, 4, GRID, GRID)
    c = torch.tensor([0, 3, 7])
    ar = torch.arange(3)
    z[ar, c, iy, ix] = 10
    r[ar, c, :2, iy, ix] = torch.logit(tr[:, :2].clamp(1e-05, 0.99999))
    r[ar, c, 2:, iy, ix] = tr[:, 2:]
    boxes, sc = decode(torch, z, r)
    want = torch.tensor([[64, 32, 80, 48], [8, 8, 136, 112], [159, 159, 160, 160]]) / 160
    need(torch.allclose(boxes[ar, c], want, atol=1e-05), 'DECODE')
    z.requires_grad_()
    r.requires_grad_()
    loss, _ = loss_fn(torch, z, r, y, c)
    loss.backward()
    need(bool(torch.isfinite(z.grad).all() and torch.isfinite(r.grad).all()), 'GRAD')
    if base is not None:
        model = build(torch, base).train()
        x = torch.rand(3, 4, 160, 160)
        hm, reg = model(x)
        need(hm.shape == (3, K, 40, 40) and reg.shape == (3, K, 4, 40, 40), 'MODEL_SHAPE')
        loss, _ = loss_fn(torch, hm, reg, y, c)
        loss.backward()
        need(all((p.grad is None for p in base.parameters())) and (not base.training), 'FREEZE')
        need(all((p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad)), 'HEAD_GRAD')
        print('V119_NETWORK_SELFTEST_PASS', flush=True)
    print('V119_SELFTEST_PASS', flush=True)

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        11-element tuple. See the branches below for exact values."""
    import v83
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = v83.sources()
    need(b.S == 160 and b.K == K, 'SHAPE')
    need(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 7 * 2 ** 30, 'GPU_FREE_LT_7GIB: do not stop other services automatically')
    return (torch, b, d, a, v, p, old, entries, nums, state, ref)

def base_model(torch, a, v, state):
    """Implement the base model operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation.
        a: Parsed configuration or first operand, as used below. Accesses: .seed.
        v: Input to the operation; see its use in the implementation. Accesses: .build.
        state: Input to the operation; see its use in the implementation. Accesses: ['model'].

    Returns:
        `base`. See the branches below for exact values."""
    a.seed(torch)
    base = v.build(torch)
    base.load_state_dict(state['model'], strict=True)
    return base

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    fresh()
    torch, b, d, a, v, p, old, entries, nums, state, ref = sources()
    selftest(base_model(torch, a, v, state))
    m = build(torch, base_model(torch, a, v, state)).cuda().train()
    x = torch.rand(BATCH, 4, 160, 160, device='cuda')
    y = torch.zeros(BATCH, 160, 160, device='cuda')
    y[:, 30:50, 60:85] = 1
    hm, r = m(x)
    loss, _ = loss_fn(torch, hm, r, y, torch.arange(BATCH, device='cuda'))
    loss.backward()
    torch.cuda.synchronize()
    need(all((q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in m.parameters() if q.requires_grad)), 'CUDA_GRAD')
    print('V119_PREFLIGHT_PASS', flush=True)

def evaluate(torch, m, b, d, p, old, nums, ref):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .inference_mode, .from_numpy.
        m: Failure message or metric input, as used below. Accesses: .eval.
        b: Second operand or bounding-box input, as used below. Accesses: .input_image, .read, .decode, .crop_box, .boxiou.
        d: Input to the operation; see its use in the implementation. Accesses: .TH, .key.
        p: Local path or input record, as used below. Accesses: ['images'], ['source_archive'], ['annotation_path'].
        old: Input to the operation; see its use in the implementation. Accesses: ['cases'].
        nums: Input to the operation; see its use in the implementation.
        ref: Input to the operation; see its use in the implementation.

    Returns:
        `rows`. See the branches below for exact values."""
    anns = {int(a['id']): a for a in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    idx = d.TH.index(0.4)
    lookup = {d.key(x): x for x in ref}
    rows = []
    dev = [x for x in old['cases'] if x['split'] == 'dev']
    m.eval()
    with zipfile.ZipFile(p['source_archive']) as z, torch.inference_mode():
        for i, r in enumerate(dev):
            src = imgs[r['image_id']]
            need(src['split'] == 'dev' and src['image_sha256'] == r['image_sha256'], 'SOURCE_DRIFT')
            im = b.input_image(src, z)
            w, h = im.size
            parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            need(b.crop_box(parent) == box, 'PARENT_BOX_DRIFT')
            x, y, X, Y = box
            inp = torch.from_numpy(b.tensor_input(im, parent, box)).cuda().float()[None] / 255.0
            hm, reg = m(inp)
            boxes, scores = decode(torch, hm, reg)
            boxes = boxes[0].cpu().tolist()
            scores = scores[0].cpu().tolist()
            for q in r['queries']:
                c = q['category'] - 27
                k = d.key({'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids']})
                orig = lookup[k]
                need(bool(nums[c]) == bool(orig['supported']), 'SUPPORT_DRIFT')
                g = q['bbox']
                l, t, R, B = boxes[c]
                pb = [x + l * (X - x), y + t * (Y - y), x + R * (X - x), y + B * (Y - y)] if nums[c] else None
                bi = float(b.boxiou(pb, g))
                s = orig['sweep'][idx]
                rows.append({'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'area_fraction': orig['area_fraction'], 'area_bin': orig['area_bin'], 'gt_bbox': g, 'direct_bbox': pb, 'center_score': scores[c] if nums[c] else None, 'bbox_iou': bi, 'success': bi >= 0.5, 'v69_success': bool(s['success']), 'v69_bbox_iou': float(s['bbox_iou']), 'v69_mask_iou': float(s['mask_iou'])})
            if (i + 1) % 100 == 0:
                print('eval', i + 1, '/', len(dev), flush=True)
    need(len(rows) == 908 and len({d.key(r) for r in rows}) == 908 and ({d.key(r) for r in rows} == set(lookup)), 'DEV_KEYS')
    return rows

def stats(rows):
    """Compute statistics for the supplied evaluation records.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""

    def calc(rr):
        """Implement the calc operation in this experiment.

        Args:
            rr: Evaluation or output records.

        Returns:
            mapping. See the branches below for exact values."""
        return {'n': len(rr), 'correct': sum((r['success'] for r in rr)), 'v69_correct': sum((r['v69_success'] for r in rr)), 'bbox50_accuracy': statistics.mean((r['success'] for r in rr)), 'bbox_iou_mean': statistics.mean((r['bbox_iou'] for r in rr)), 'fixes': sum((r['success'] and (not r['v69_success']) for r in rr)), 'regressions': sum((r['v69_success'] and (not r['success']) for r in rr))}
    return {'all': calc(rows), 'by_category': {str(c): calc([r for r in rows if r['category'] == c]) for c in sorted({r['category'] for r in rows})}, 'by_area': {c: calc([r for r in rows if r['area_bin'] == c]) for c in sorted({r['area_bin'] for r in rows})}}

def train():
    """Run the declared training procedure and record its results."""
    import numpy as np, v83
    fresh()
    selftest()
    torch, b, d, a, v, p, old, entries, nums, state, ref = sources()
    O.mkdir()
    idx = d.TH.index(0.4)
    base = base_model(torch, a, v, state).cuda().eval()
    keys = {d.key(r) for r in ref}
    replay = a.evaluate(torch, base, old, p, nums, keys)
    look = {d.key(r): r['sweep'][idx] for r in ref}
    mis = sum((r['sweep'][idx]['pred_bbox'] != look[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success'] != look[d.key(r)]['success'] for r in replay))
    need(mis == 0 and sum((r['sweep'][idx]['success'] for r in replay)) == 524, 'V69_REPLAY_FAIL')
    del replay
    m = build(torch, base).cuda().train()
    params = [q for q in m.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0001)
    result = {'status': 'RUNNING', 'source_checkpoint_sha256': v83.CK, 'baseline_replay_mismatches': mis, 'train_queries': len(entries), 'epochs': EPOCHS, 'batch_size': BATCH, 'seed': SEED, 'trainable_parameters': sum((q.numel() for q in params)), 'holdout_image_reads': 0, 'evaluation': 'direct bbox IoU>=0.5 on locked DEV908; original GT parent; no mask change', 'limits': ['Single-arm architecture feasibility diagnostic, not controlled loss ablation; frozen V69 features and newly initialized FPN detection head.', 'Positive-only queries, no absent-part rejection; GT union box, including disconnected targets.', 'Does not produce an improved mask; candidate requires subsequent mask/box consistency, false positive and latency validation.', 'Only final epoch used for candidate decision; no holdout.'], 'epoch_results': {}}
    write(O / 'SUMMARY.json', result)
    for ep in range(1, EPOCHS + 1):
        m.train()
        rng = np.random.default_rng(SEED + ep)
        order = rng.permutation(len(entries))
        flips = rng.random(len(entries)) < 0.5
        losses = []
        start = time.perf_counter()
        steps = 0
        for i in range(0, len(order), BATCH):
            xx = []
            yy = []
            cc = []
            for j in range(i, min(i + BATCH, len(order))):
                f, k, c = entries[int(order[j])]
                with np.load(f, allow_pickle=False) as z:
                    x = z['x'].copy()
                    y = z['y'][k].copy()
                if flips[j]:
                    x = x[:, :, ::-1].copy()
                    y = y[:, ::-1].copy()
                xx.append(x)
                yy.append(y)
                cc.append(c)
            x = torch.from_numpy(np.stack(xx)).cuda().float() / 255.0
            y = torch.from_numpy(np.stack(yy)).cuda()
            c = torch.tensor(cc, device='cuda')
            opt.zero_grad(set_to_none=True)
            hm, reg = m(x)
            loss, parts = loss_fn(torch, hm, reg, y, c)
            need(bool(torch.isfinite(loss).item()), 'NONFINITE')
            loss.backward()
            opt.step()
            losses.append({'total': float(loss.detach()), **parts})
            steps += 1
            if steps % 200 == 0:
                print('V119', ep, steps, '/', math.ceil(len(entries) / BATCH), flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        need(steps == math.ceil(len(entries) / BATCH), 'STEPS')
        ck = O / f'epoch_{ep}.pth'
        torch.save({'head': {k: q.detach().cpu() for k, q in m.state_dict().items() if not k.startswith('base.')}, 'optimizer': opt.state_dict(), 'parent_sha256': v83.CK, 'epoch': ep, 'seed': SEED}, ck)
        write(O / f'epoch_{ep}_LOSSES.json', losses)
        rows = evaluate(torch, m, b, d, p, old, nums, ref)
        write(O / f'epoch_{ep}_RECORDS.json', rows)
        result['epoch_results'][str(ep)] = {'metrics': stats(rows), 'checkpoint_sha256': sha(ck), 'steps': steps, 'mean_loss': {k: statistics.mean((r[k] for r in losses)) for k in losses[0]}, 'train_wall_seconds': elapsed}
        write(O / 'SUMMARY.json', result)
        print('V119', ep, result['epoch_results'][str(ep)]['metrics']['all'], flush=True)
    result['status'] = 'DIAGNOSTIC_ONLY'
    write(O / 'SUMMARY.json', result)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    need(O.is_dir() and (not DEST.exists()) and (not LATEST.exists()), 'PACK_PATH_EXISTS_OR_NO_OUTPUT')
    with zipfile.ZipFile(DEST, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.name)
    with zipfile.ZipFile(DEST) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('rb') as src, LATEST.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    print('UPLOAD:', LATEST, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'train', 'pack'])
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    args = p.parse_args()
    if args.phase == 'selftest':
        selftest()
    elif args.phase == 'pack':
        pack()
    else:
        need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
        if args.phase == 'preflight':
            preflight()
        else:
            try:
                train()
            except Exception as e:
                if O.is_dir() and (not DEST.exists()) and (not LATEST.exists()):
                    write(O / 'BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
                    pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
