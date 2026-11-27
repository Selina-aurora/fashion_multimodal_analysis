# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Matched V69 continuation: focal+dice vs focal+dice + soft box GIoU. DEV only."""
import argparse, hashlib, json, pathlib, shutil, statistics, time, traceback, zipfile
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v118'
DEST = H.parent / 'PRD31_1127_V118_BBOX_SUPERVISION_AB_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
DRAW_SHA = '55f65da9923254ded17b2ff0912d0922a814cd698ad5e5a259f3c5ba7e5c8e2d'
DRAWS = 4096
MICRO = 4
ACCUM = 4
WEIGHT = 0.2
TEMP = 0.5
THRESHOLD = 0.4

def need(ok, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        ok: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of hashlib.file_digest(f, 'sha256').hexdigest. See the branches below for exact values."""
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text())

def write(p, obj):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix, .suffix.
        obj: Input to the operation; see its use in the implementation."""
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.item()))
    tmp.replace(p)

def fresh():
    """Implement the fresh operation in this experiment."""
    need(not any((p.exists() for p in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')

def extent(torch, axis):
    """Implement the extent operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .arange, .cat, .softmax, .zeros_like.
        axis: Input to the operation; see its use in the implementation. Accesses: .float.

    Returns:
        2-element tuple. See the branches below for exact values."""
    f = torch.nn.functional
    z = (axis.float() - __import__('math').log(THRESHOLD / (1 - THRESHOLD))) / TEMP
    logp = f.logsigmoid(z)
    logq = f.logsigmoid(-z)
    coord = torch.arange(z.shape[-1], device=z.device, dtype=z.dtype) / z.shape[-1]

    def first(lp, lq):
        """Implement the first operation in this experiment.

        Args:
            lp: Input to the operation; see its use in the implementation.
            lq: Input to the operation; see its use in the implementation. Accesses: .cumsum.

        Returns:
            result of torch.softmax. See the branches below for exact values."""
        exclusive = torch.cat([torch.zeros_like(lq[:, :1]), lq.cumsum(-1)[:, :-1]], -1)
        return torch.softmax(lp + exclusive, -1)
    left = (first(logp, logq) * coord).sum(-1)
    right = (first(logp.flip(-1), logq.flip(-1)).flip(-1) * (coord + 1 / z.shape[-1])).sum(-1)
    return (left, right)

def box_loss(torch, z, y):
    """Implement the box loss operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .arange, .minimum, .maximum, .where.
        z: Input to the operation; see its use in the implementation. Accesses: .float, .shape, .amax.
        y: Input to the operation; see its use in the implementation. Accesses: .float.

    Returns:
        result of (1 - giou.clamp(-1, 1)).mean. See the branches below for exact values."""
    z = z.float()
    y = y.float()
    h, w = z.shape[-2:]
    xl, xr = extent(torch, z.amax(1))
    yt, yb = extent(torch, z.amax(2))

    def gt(a):
        """Implement the gt operation in this experiment.

        Args:
            a: Parsed configuration or first operand, as used below. Accesses: .shape, .device.

        Returns:
            2-element tuple. See the branches below for exact values."""
        n = a.shape[-1]
        ix = torch.arange(n, device=a.device)[None, :]
        return (torch.where(a, ix, n).amin(-1) / n, (torch.where(a, ix, -1).amax(-1) + 1) / n)
    gx0, gx1 = gt((y > 0).any(1))
    gy0, gy1 = gt((y > 0).any(2))
    inter = (torch.minimum(xr, gx1) - torch.maximum(xl, gx0)).clamp_min(0) * (torch.minimum(yb, gy1) - torch.maximum(yt, gy0)).clamp_min(0)
    area = (xr - xl).clamp_min(0) * (yb - yt).clamp_min(0)
    ga = (gx1 - gx0) * (gy1 - gy0)
    union = area + ga - inter
    enclosure = (torch.maximum(xr, gx1) - torch.minimum(xl, gx0)).clamp_min(0) * (torch.maximum(yb, gy1) - torch.minimum(yt, gy0)).clamp_min(0)
    giou = inter / union.clamp_min(1e-07) - (enclosure - union) / enclosure.clamp_min(1e-07)
    return (1 - giou.clamp(-1, 1)).mean()

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    torch.set_num_threads(2)
    y = torch.zeros(3, 160, 160)
    y[0, 30:45, 45:60] = 1
    y[1, 15:22, 10:17] = 1
    y[1, 95:102, 125:132] = 1
    y[2, 80, 80] = 1
    ideal = (y * 40 - 20).requires_grad_()
    bad = (y.roll(25, 2) * 12 - 6).requires_grad_()
    blank = torch.full_like(y, -20, requires_grad=True)
    rand = torch.randn_like(y, requires_grad=True)
    q = box_loss(torch, ideal, y)
    r = box_loss(torch, bad, y)
    need(float(q.detach()) < 0.0001 and float(r.detach()) > 0.1, 'BOX_ORDER')
    for z in (ideal, bad, blank, rand):
        l = box_loss(torch, z, y)
        need(bool(torch.isfinite(l)), 'LOSS_FINITE')
        l.backward()
        need(z.grad is not None and bool(torch.isfinite(z.grad).all()), 'GRAD_FINITE')
    need(float(bad.grad.abs().sum()) > 0 and float(rand.grad.abs().sum()) > 0, 'GRAD_NONZERO')
    need(DRAWS % (MICRO * ACCUM) == 0, 'STEPS')
    print('V118_SELFTEST_PASS', flush=True)

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        13-element tuple. See the branches below for exact values."""
    import v83
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = v83.sources()
    need(b.S == 160, 'BASE_SIZE')
    need(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 7 * 2 ** 30, 'GPU_FREE_LT_7GIB: do not stop other services automatically')
    f = H / 'output_v107' / 'DRAW_PLAN.json'
    need(sha(f) == DRAW_SHA, 'DRAW_PLAN_DRIFT')
    q = read(f)
    draw = q['indices']
    flips = q['horizontal_flip']
    need(len(draw) == len(flips) == DRAWS and all((type(i) == int and 0 <= i < len(entries) for i in draw)) and all((type(x) == bool for x in flips)), 'DRAW_PLAN')
    return (torch, b, d, a, v, p, old, entries, nums, state, ref, draw, flips)

def make(a, v, state):
    """Implement the make operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .seed.
        v: Input to the operation; see its use in the implementation. Accesses: .build.
        state: Input to the operation; see its use in the implementation. Accesses: ['model'].

    Returns:
        result of m.cuda. See the branches below for exact values."""
    import torch
    a.seed(torch)
    m = v.build(torch)
    m.load_state_dict(state['model'], strict=True)
    return m.cuda()

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    fresh()
    selftest()
    torch, b, d, a, v, p, old, entries, nums, state, ref, draw, flips = sources()
    m = make(a, v, state).train()
    x = torch.rand(MICRO, 4, 160, 160, device='cuda')
    y = torch.zeros(MICRO, 160, 160, device='cuda')
    y[:, 40:60, 40:60] = 1
    z = m(x)
    need(tuple(z.shape) == (MICRO, b.K, 160, 160), 'SHAPE')
    loss = a.loss_fn(torch, z[:, 0], y, 'focal_dice') + WEIGHT * box_loss(torch, z[:, 0], y)
    need(bool(torch.isfinite(loss).item()), 'LOSS')
    loss.backward()
    need(all((q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in m.parameters() if q.requires_grad)), 'GPU_GRAD')
    print('V118_PREFLIGHT_PASS', flush=True)

def train():
    """Run the declared training procedure and record its results."""
    import numpy as np
    import v83
    fresh()
    selftest()
    torch, b, d, a, v, p, old, entries, nums, state, ref, draw, flips = sources()
    O.mkdir()
    idx = d.TH.index(THRESHOLD)
    keys = {d.key(r) for r in ref}
    need(len(keys) == 908, 'REF_KEYS')
    m = make(a, v, state).eval()
    rows = a.evaluate(torch, m, old, p, nums, keys)
    look = {d.key(r): r['sweep'][idx] for r in ref}
    mis = sum((r['sweep'][idx]['pred_bbox'] != look[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success'] != look[d.key(r)]['success'] for r in rows))
    need(mis == 0 and sum((r['sweep'][idx]['success'] for r in rows)) == 524, 'V69_REPLAY_FAIL')
    del m
    torch.cuda.empty_cache()
    result = {'status': 'RUNNING', 'source_checkpoint_sha256': v83.CK, 'draw_plan_sha256': DRAW_SHA, 'resolution': 160, 'draws_per_arm': DRAWS, 'optimizer_steps_per_arm': 256, 'baseline_mismatches': mis, 'threshold': THRESHOLD, 'box_weight': WEIGHT, 'box_temperature': TEMP, 'holdout_image_reads': 0, 'arms': {}, 'limits': ['Soft box is a differentiable approximation to thresholded mask bounding box, not exact hard bbox IoU.', 'Single seed short continuation, positive-only DEV with GT parent; no deploy latency or independent acceptance.', 'No changes to original annotation, training cache or evaluation threshold.']}
    write(O / 'SUMMARY.json', result)
    for arm in ('A', 'B'):
        m = make(a, v, state).train()
        opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 5e-05}, {'params': [q for k, q in m.named_parameters() if not k.startswith('encoder.')], 'lr': 0.0005}], weight_decay=0.0001)
        opt.zero_grad(set_to_none=True)
        losses = []
        start = time.perf_counter()
        for step in range(0, DRAWS, MICRO):
            xx = []
            yy = []
            cc = []
            for pos in range(step, step + MICRO):
                f, j, c = entries[draw[pos]]
                with np.load(f, allow_pickle=False) as z:
                    x = z['x'].copy()
                    y = z['y'][j].copy()
                if flips[pos]:
                    x = x[:, :, ::-1].copy()
                    y = y[:, ::-1].copy()
                xx.append(x)
                yy.append(y)
                cc.append(c)
            x = torch.from_numpy(np.stack(xx)).cuda().float() / 255.0
            y = torch.from_numpy(np.stack(yy)).cuda().float()
            c = torch.tensor(cc, device='cuda')
            need(bool((y.flatten(1).sum(1) > 0).all()), 'EMPTY_GT')
            z = m(x)[torch.arange(MICRO, device='cuda'), c]
            mask = a.loss_fn(torch, z, y, 'focal_dice')
            box = box_loss(torch, z, y)
            loss = mask + (WEIGHT * box if arm == 'B' else 0)
            need(bool(torch.isfinite(loss).item()) and bool(torch.isfinite(box).item()), 'NONFINITE')
            (loss / ACCUM).backward()
            losses.append({'mask': float(mask.detach().cpu()), 'box': float(box.detach().cpu()), 'total': float(loss.detach().cpu())})
            if (step // MICRO + 1) % ACCUM == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (step // MICRO + 1) % 128 == 0:
                print('V118', arm, (step + MICRO) // (MICRO * ACCUM), '/256', flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        write(O / f'{arm}_LOSSES.json', losses)
        ck = O / f'{arm}.pth'
        torch.save({**state, 'model': m.state_dict(), 'v118_arm': arm, 'v118_parent_sha256': v83.CK, 'v118_draw_plan_sha256': DRAW_SHA, 'v118_steps': 256}, ck)
        m.eval()
        rr = a.evaluate(torch, m, old, p, nums, keys)
        write(O / f'{arm}_RECORDS.json', rr)
        s = a.summarize(rr, old)
        result['arms'][arm] = {'fixed_0.4': s['overall']['sweep'][idx], 'per_class': {k: z['sweep'][idx] for k, z in s['per_class'].items()}, 'vs_v69': v83.metrics(ref, rr, d.key, idx), 'checkpoint_sha256': sha(ck), 'mean_losses': {k: statistics.mean((r[k] for r in losses)) for k in ('mask', 'box', 'total')}, 'train_wall_seconds': elapsed}
        write(O / 'SUMMARY.json', result)
        print('V118', arm, result['arms'][arm]['fixed_0.4'], flush=True)
        del m, opt, x, y, z, mask, box, loss
        torch.cuda.empty_cache()
    result['B_vs_A'] = v83.metrics(read(O / 'A_RECORDS.json'), read(O / 'B_RECORDS.json'), d.key, idx)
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
# Original L17: Expected first/last occupied positions, conditional on any occupancy.
# Original L18: Stable log-domain survival distribution; no hard threshold in gradient path.
