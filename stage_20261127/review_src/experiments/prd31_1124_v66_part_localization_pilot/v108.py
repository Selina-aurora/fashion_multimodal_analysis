# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen V69 + bounded residual head, ordinary vs dilated context; DEV only."""
import argparse, hashlib, json, pathlib, shutil, statistics, time, traceback, zipfile
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v108'
DEST = H.parent / 'PRD31_1127_V108_PART_RESIDUAL_MULTISCALE_AB_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
DRAW_SHA = '55f65da9923254ded17b2ff0912d0922a814cd698ad5e5a259f3c5ba7e5c8e2d'
DRAWS = 4096
MICRO = 4
ACCUM = 4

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

def build(torch, base, k, dilations):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .no_grad, .cat, .tanh.
        base: Input to the operation; see its use in the implementation. Accesses: .eval.
        k: Input to the operation; see its use in the implementation.
        dilations: Input to the operation; see its use in the implementation.

    Returns:
        result of Net. See the branches below for exact values."""
    nn = torch.nn

    class Net(nn.Module):
        """Net encapsulates the state and operations for this experiment.

        Public methods: train, forward.
        Base classes: nn.Module."""

        def __init__(self):
            super().__init__()
            self.base = base.eval().requires_grad_(False)
            self.stem = nn.Sequential(nn.Conv2d(4 + k, 16, 3, padding=1), nn.ReLU())
            self.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(16, 8, 3, padding=d, dilation=d), nn.ReLU()) for d in dilations])
            self.out = nn.Conv2d(24, k, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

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
                x: Input to the operation; see its use in the implementation.

            Returns:
                computed result. See the branches below for exact values."""
            with torch.no_grad():
                z = self.base(x)
            f = self.stem(torch.cat((x, z.detach().clamp(-10, 10) / 10), 1))
            return z + 2 * torch.tanh(self.out(torch.cat([g(f) for g in self.branches], 1)))
    return Net()

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    torch.set_num_threads(2)
    for ds in ((1, 1, 1), (1, 2, 4)):
        base = torch.nn.Sequential(torch.nn.Conv2d(4, 19, 1), torch.nn.BatchNorm2d(19))
        m = build(torch, base, 19, ds).train()
        x = torch.randn(2, 4, 32, 32)
        ref = base(x)
        out = m(x)
        need(torch.equal(ref, out), 'ZERO_INIT_EQUIVALENCE')
        need(not base.training, 'FROZEN_BN')
        out.square().mean().backward()
        need(all((p.grad is None for p in base.parameters())) and m.out.weight.grad is not None, 'FROZEN_GRAD')
    need(DRAWS // (MICRO * ACCUM) == 256, 'STEPS')
    print('V108_SELFTEST_PASS', flush=True)

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        13-element tuple. See the branches below for exact values."""
    import v83
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = v83.sources()
    need(b.S == 160, 'BASE_SIZE')
    need(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 7 * 2 ** 30, 'GPU_FREE_LT_7GIB')
    f = H / 'output_v107' / 'DRAW_PLAN.json'
    need(sha(f) == DRAW_SHA, 'DRAW_PLAN_DRIFT')
    q = read(f)
    draw = q['indices']
    flips = q['horizontal_flip']
    need(len(draw) == len(flips) == DRAWS and all((type(i) == int and 0 <= i < len(entries) for i in draw)) and all((type(x) == bool for x in flips)), 'DRAW_PLAN')
    return (torch, b, d, a, v, p, old, entries, nums, state, ref, draw, flips)

def make(torch, a, v, state, k, ds):
    """Implement the make operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation.
        a: Parsed configuration or first operand, as used below. Accesses: .seed.
        v: Input to the operation; see its use in the implementation. Accesses: .build.
        state: Input to the operation; see its use in the implementation. Accesses: ['model'].
        k: Input to the operation; see its use in the implementation.
        ds: Input to the operation; see its use in the implementation.

    Returns:
        result of build(torch, base, k, ds).cuda. See the branches below for exact values."""
    a.seed(torch)
    base = v.build(torch)
    base.load_state_dict(state['model'], strict=True)
    return build(torch, base, k, ds).cuda()

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    fresh()
    selftest()
    torch, b, d, a, v, p, old, entries, nums, state, ref, draw, flips = sources()
    m = make(torch, a, v, state, b.K, (1, 2, 4)).train()
    x = torch.zeros(MICRO, 4, 160, 160, device='cuda')
    y = torch.zeros(MICRO, 160, 160, device='cuda')
    y[:, 40:60, 40:60] = 1
    z = m(x)
    need(tuple(z.shape) == (MICRO, b.K, 160, 160), 'SHAPE')
    need(torch.equal(z, m.base(x)), 'GPU_ZERO_INIT')
    loss = a.loss_fn(torch, z[:, 0], y, 'focal_dice')
    need(bool(torch.isfinite(loss).item()), 'LOSS')
    loss.backward()
    need(all((q.grad is None for q in m.base.parameters())), 'BASE_GRAD')
    print('V108_PREFLIGHT_PASS', flush=True)

def train():
    """Run the declared training procedure and record its results."""
    import numpy as np
    import v83
    fresh()
    selftest()
    torch, b, d, a, v, p, old, entries, nums, state, ref, draw, flips = sources()
    O.mkdir()
    idx = d.TH.index(0.4)
    keys = {d.key(r) for r in ref}
    need(len(keys) == 908, 'REF_KEYS')
    m = make(torch, a, v, state, b.K, (1, 1, 1)).eval()
    rows = a.evaluate(torch, m, old, p, nums, keys)
    look = {d.key(r): r['sweep'][idx] for r in ref}
    mis = sum((r['sweep'][idx]['pred_bbox'] != look[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success'] != look[d.key(r)]['success'] for r in rows))
    need(mis == 0, 'V69_REPLAY_FAIL')
    del m
    torch.cuda.empty_cache()
    result = {'status': 'RUNNING', 'source_checkpoint_sha256': v83.CK, 'draw_plan_sha256': DRAW_SHA, 'resolution': 160, 'draws_per_arm': DRAWS, 'optimizer_steps_per_arm': 256, 'baseline_mismatches': mis, 'holdout_image_reads': 0, 'arms': {}, 'limits': ['Single seed short continuation, base weights and batchnorm frozen; residual logits bounded to +/-2.', 'Development positive queries with geometric GT parent; no production latency or promotion.', 'Dilated branch operates at native 160 ROI, not true high-resolution input.']}
    write(O / 'SUMMARY.json', result)
    for arm, ds in [('A', (1, 1, 1)), ('B', (1, 2, 4))]:
        m = make(torch, a, v, state, b.K, ds).train()
        opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=0.0005, weight_decay=0.0001)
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
            loss = a.loss_fn(torch, m(x)[torch.arange(MICRO, device='cuda'), c], y, 'focal_dice')
            need(bool(torch.isfinite(loss).item()), 'NONFINITE')
            (loss / ACCUM).backward()
            losses.append(float(loss.detach().cpu()))
            if (step // MICRO + 1) % ACCUM == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (step // MICRO + 1) % 128 == 0:
                print('V108', arm, (step + MICRO) // (MICRO * ACCUM), '/256', flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        need(all((torch.equal(q.detach().cpu(), state['model'][n]) for n, q in m.base.state_dict().items())), 'BASE_CHANGED')
        write(O / f'{arm}_LOSSES.json', losses)
        ck = O / f'{arm}.pth'
        torch.save({'model': m.state_dict(), 'architecture': 'frozen_v69_bounded_residual', 'dilations': ds, 'parent_sha256': v83.CK, 'draw_plan_sha256': DRAW_SHA, 'size': 160}, ck)
        m.eval()
        rr = a.evaluate(torch, m, old, p, nums, keys)
        write(O / f'{arm}_RECORDS.json', rr)
        s = a.summarize(rr, old)
        result['arms'][arm] = {'dilations': ds, 'trainable_parameters': sum((q.numel() for q in m.parameters() if q.requires_grad)), 'fixed_0.4': s['overall']['sweep'][idx], 'per_class': {k: z['sweep'][idx] for k, z in s['per_class'].items()}, 'vs_v69': v83.metrics(ref, rr, d.key, idx), 'checkpoint_sha256': sha(ck), 'mean_loss': statistics.mean(losses), 'train_wall_seconds': elapsed}
        write(O / 'SUMMARY.json', result)
        print('V108', arm, result['arms'][arm]['fixed_0.4'], flush=True)
        del m, opt, x, y, c, loss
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
