# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Controlled stride-4 vs stride-2 FPN part detector pilot. DEV only."""
import argparse, hashlib, json, math, pathlib, shutil, statistics, time, zipfile
import v123_reference as r
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v123'
DEST = H.parent / 'PRD31_1127_V123_HIGH_RES_PART_AB_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
SEED = r.SEED
EPOCHS = r.EPOCHS
BATCH = r.BATCH
GRID = r.GRID
K = r.K
need = r.need
write = r.write
sha = r.sha
loss_fn = r.loss_fn
decode = r.decode

def frozen_layer(layer, x):
    """Implement the frozen layer operation in this experiment.

    Args:
        layer: Input to the operation; see its use in the implementation.
        x: Input to the operation; see its use in the implementation.

    Returns:
        result of layer. See the branches below for exact values."""
    import torch
    with torch.no_grad():
        return layer(x)

def fresh():
    """Implement the fresh operation in this experiment."""
    need(not any((p.exists() for p in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')

def build(torch, base, arm):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .no_grad, .cat.
        base: Input to the operation; see its use in the implementation. Accesses: .eval.
        arm: Declared comparison arm.

    Returns:
        result of Detector. See the branches below for exact values."""
    need(arm in ('A', 'B'), 'ARM')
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
            self.base.encoder.layer3.requires_grad_(True)
            self.grid = 40 if arm == 'A' else 80
            self.p0 = nn.Conv2d(64, 48, 1)
            self.p1 = nn.Conv2d(64, 48, 1)
            self.p2 = nn.Conv2d(128, 48, 1)
            self.p3 = nn.Conv2d(256, 48, 1)
            self.fuse = nn.Sequential(nn.Conv2d(193, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU())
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
            size = (self.grid, self.grid)

            def resize(f):
                """Implement the resize operation in this experiment.

                Args:
                    f: Feature or field input, as used below. Accesses: .shape.

                Returns:
                    `f`, result of F.adaptive_avg_pool2d, result of F.interpolate. See the branches below for exact values."""
                if f.shape[-2:] == size:
                    return f
                if f.shape[-1] > self.grid:
                    return F.adaptive_avg_pool2d(f, size)
                return F.interpolate(f, size=size, mode='bilinear', align_corners=False)
            q = self.fuse(torch.cat([resize(self.p0(s)), resize(self.p1(l)), resize(self.p2(m)), resize(self.p3(h)), F.interpolate(x[:, 3:4], size=size, mode='nearest')], 1))
            return (self.hm(q), self.reg(q).reshape(x.shape[0], K, 4, *q.shape[-2:]))
    return Detector()

def make(torch, a, v, state, arm, device):
    """Implement the make operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation.
        a: Parsed configuration or first operand, as used below.
        v: Input to the operation; see its use in the implementation.
        state: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.
        device: Selected runtime device.

    Returns:
        result of build(torch, r.base_model(torch, a, v, state), arm).to(device).tr. See the branches below for exact values."""
    return build(torch, r.base_model(torch, a, v, state), arm).to(device).train()

def fingerprint(model, head_only=False):
    """Compute the evidence fingerprint used to verify paired initialization.

    Args:
        model: Model object or model identifier used by the current operation. Accesses: .state_dict.
        head_only: Input to the operation; see its use in the implementation.

    Returns:
        result of h.hexdigest. See the branches below for exact values."""
    h = hashlib.sha256()
    for k, q in model.state_dict().items():
        if head_only and k.startswith('base.'):
            continue
        h.update(k.encode())
        h.update(q.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def optimizer(torch, m, arm):
    """Implement the optimizer operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .optim.
        m: Failure message or metric input, as used below. Accesses: .named_parameters, .base.
        arm: Declared comparison arm.

    Returns:
        result of torch.optim.AdamW. See the branches below for exact values."""
    groups = [{'params': [q for k, q in m.named_parameters() if not k.startswith('base.') and q.requires_grad], 'lr': 0.001}]
    groups.append({'params': list(m.base.encoder.layer3.parameters()), 'lr': 5e-05})
    return torch.optim.AdamW(groups, weight_decay=0.0001)

def set_grid(arm):
    """Implement the set grid operation in this experiment.

    Args:
        arm: Declared comparison arm."""
    r.GRID = 40 if arm == 'A' else 80

def check_pair(torch, make_model, device):
    """Check the paired arms for the required comparison invariants.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .manual_seed, .rand, .zeros, .tensor, .arange.
        make_model: Input to the operation; see its use in the implementation.
        device: Selected runtime device."""
    torch.manual_seed(SEED)
    A = make_model('A')
    torch.manual_seed(SEED)
    B = make_model('B')
    need(fingerprint(A) == fingerprint(B), 'INIT_MISMATCH')
    need(sum((q.numel() for q in A.parameters())) == sum((q.numel() for q in B.parameters())), 'PARAM_MISMATCH')
    x = torch.rand(2, 4, 160, 160, device=device)
    y = torch.zeros(2, 160, 160, device=device)
    y[:, 40:60, 60:85] = 1
    c = torch.tensor([0, 3], device=device)
    for arm, m in [('A', A), ('B', B)]:
        set_grid(arm)
        G = r.GRID
        hm, reg = m(x)
        need(hm.shape == (2, K, G, G) and reg.shape == (2, K, 4, G, G), 'GRID_SHAPE')
        need(not m.base.training and (not any((q.training for q in m.base.modules() if isinstance(q, torch.nn.modules.batchnorm._BatchNorm)))), 'BN_MODE')
        layer = m.base.encoder.layer3
        old = [q.detach().clone() for q in layer.parameters()]
        bn = [q.running_mean.clone() for q in layer.modules() if isinstance(q, torch.nn.modules.batchnorm._BatchNorm)]
        opt = optimizer(torch, m, arm)
        loss, _ = loss_fn(torch, hm, reg, y, c)
        loss.backward()
        need(all((q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in m.parameters() if q.requires_grad)), 'TRAINABLE_GRAD')
        need(all((q.grad is None for q in m.parameters() if not q.requires_grad)), 'FROZEN_GRAD')
        opt.step()
        need(any((not torch.equal(a, b) for a, b in zip(old, layer.parameters()))), 'LAYER_UPDATE')
        need(all((torch.equal(a, b.running_mean) for a, b in zip(bn, [q for q in layer.modules() if isinstance(q, torch.nn.modules.batchnorm._BatchNorm)]))), 'BN_DRIFT')
        gt = torch.zeros(2, 160, 160, device=device)
        gt[0, 32:48, 64:80] = 1
        gt[1, 159, 159] = 1
        heat, tr, ix, iy = r.targets(torch, gt)
        ar = torch.arange(2, device=device)
        z = torch.full((2, K, G, G), -10.0, device=device)
        rr = torch.zeros(2, K, 4, G, G, device=device)
        z[ar, c, iy, ix] = 10
        rr[ar, c, :2, iy, ix] = torch.logit(tr[:, :2].clamp(1e-05, 0.99999))
        rr[ar, c, 2:, iy, ix] = tr[:, 2:]
        boxes, _ = decode(torch, z, rr)
        want = torch.tensor([[64, 32, 80, 48], [159, 159, 160, 160]], device=device) / 160
        need(torch.allclose(boxes[ar, c], want, atol=1e-05), 'ROUNDTRIP')
        print('V123_ARM_SELFTEST_PASS', arm, G, flush=True)
    set_grid('A')
    print('V123_PAIR_TEST_PASS', flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    set_grid('A')
    r.selftest()
    torch.set_num_threads(2)
    nn = torch.nn

    class Toy(nn.Module):
        """Toy encapsulates the state and operations for this experiment.
        Base classes: nn.Module."""

        def __init__(self):
            super().__init__()
            self.register_buffer('mean', torch.zeros(1, 3, 1, 1))
            self.register_buffer('std', torch.ones(1, 3, 1, 1))
            e = self.encoder = nn.Module()
            e.conv1 = nn.Conv2d(3, 64, 3, 2, 1)
            e.bn1 = nn.BatchNorm2d(64)
            e.relu = nn.ReLU()
            e.maxpool = nn.MaxPool2d(2)
            e.layer1 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
            e.layer2 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU())
            e.layer3 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.ReLU())
    check_pair(torch, lambda arm: build(torch, Toy(), arm).train(), 'cpu')
    print('V123_CPU_SYNTHETIC_SELFTEST_PASS', flush=True)

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        `data`. See the branches below for exact values."""
    data = r.sources()
    torch = data[0]
    need(torch.cuda.mem_get_info()[0] >= 9 * 2 ** 30, 'GPU_FREE_LT_9GIB: do not stop other tasks automatically')
    return data

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    fresh()
    selftest()
    torch, b, d, a, v, p, old, entries, nums, state, ref = sources()
    check_pair(torch, lambda arm: make(torch, a, v, state, arm, 'cuda'), 'cuda')
    torch.cuda.empty_cache()
    for arm in ('A', 'B'):
        set_grid(arm)
        m = make(torch, a, v, state, arm, 'cuda')
        opt = optimizer(torch, m, arm)
        x = torch.rand(BATCH, 4, 160, 160, device='cuda')
        y = torch.zeros(BATCH, 160, 160, device='cuda')
        y[:, 30:50, 60:85] = 1
        hm, reg = m(x)
        loss, _ = loss_fn(torch, hm, reg, y, torch.arange(BATCH, device='cuda'))
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        need(all((q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in m.parameters() if q.requires_grad)), 'CUDA_GRAD')
        del m, opt, x, y, hm, reg, loss
        torch.cuda.empty_cache()
    print('V123_PREFLIGHT_PASS', flush=True)

def paired(A, B):
    """Implement the paired operation in this experiment.

    Args:
        A: Input to the operation; see its use in the implementation.
        B: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""

    def key(x):
        """Construct the record identity used for joins or paired comparisons.

        Args:
            x: Input to the operation; see its use in the implementation. Accesses: ['image_sha256'], ['parent_id'], ['category'], ['part_ids'].

        Returns:
            4-element tuple. See the branches below for exact values."""
        return (x['image_sha256'], x['parent_id'], x['category'], tuple(x['part_ids']))
    a = {key(x): x for x in A}
    b = {key(x): x for x in B}
    need(len(a) == len(b) == 908 and a.keys() == b.keys(), 'PAIR_KEYS')

    def calc(keys):
        """Implement the calc operation in this experiment.

        Args:
            keys: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        keys = list(keys)
        n = len(keys)
        ac = sum((a[k]['success'] for k in keys))
        bc = sum((b[k]['success'] for k in keys))
        return {'n': n, 'A_correct': ac, 'B_correct': bc, 'A_accuracy': ac / n, 'B_accuracy': bc / n, 'delta_pp': 100 * (bc - ac) / n, 'fixes': sum((not a[k]['success'] and b[k]['success'] for k in keys)), 'regressions': sum((a[k]['success'] and (not b[k]['success']) for k in keys))}
    return {'overall': calc(a), 'by_part_class': {str(c): calc((k for k in a if a[k]['category'] == c)) for c in sorted({x['category'] for x in A})}, 'by_area': {str(c): calc((k for k in a if a[k]['area_bin'] == c)) for c in sorted({x['area_bin'] for x in A})}}

def train():
    """Run the declared training procedure and record its results."""
    import numpy as np, v83
    fresh()
    selftest()
    torch, b, d, a, v, p, old, entries, nums, state, ref = sources()
    O.mkdir()
    idx = d.TH.index(0.4)
    base = r.base_model(torch, a, v, state).cuda().eval()
    keys = {d.key(q) for q in ref}
    replay = a.evaluate(torch, base, old, p, nums, keys)
    look = {d.key(q): q['sweep'][idx] for q in ref}
    mis = sum((q['sweep'][idx]['pred_bbox'] != look[d.key(q)]['pred_bbox'] or q['sweep'][idx]['success'] != look[d.key(q)]['success'] for q in replay))
    need(mis == 0 and sum((q['sweep'][idx]['success'] for q in replay)) == 524, 'V69_REPLAY_FAIL')
    del replay, base
    torch.cuda.empty_cache()
    result = {'status': 'RUNNING', 'source_checkpoint_sha256': v83.CK, 'reference_source_sha256': sha(H / 'v123_reference.py'), 'training_source_sha256': sha(H / 'v123.py'), 'baseline_replay_mismatches': mis, 'train_queries': len(entries), 'epochs': EPOCHS, 'batch_size': BATCH, 'seed': SEED, 'holdout_image_reads': 0, 'evaluation': 'DEV908 positive-only GT parent, direct bbox IoU>=0.5', 'head_lr': 0.001, 'layer3_lr_both': 5e-05, 'grid_A': 40, 'grid_B': 80, 'stem_features_both': True, 'resolution_normalized_loss': True, 'control_note': 'Both arms add stem features; A is not identical to V121.', 'batchnorm_eval_both': True, 'arms': {}, 'limits': ['Single-seed short A/B; not acceptance.', 'Positive-only, GT parent; no mask, negative requests or deployment latency.', 'Part-category metrics are not garment attribute metrics; shoe/bag/accessory attribute gates apply to separate attribute experiments.']}
    write(O / 'SUMMARY.json', result)
    initial = None
    final = {}
    for arm in ('A', 'B'):
        set_grid(arm)
        m = make(torch, a, v, state, arm, 'cuda')
        fp = fingerprint(m)
        need(initial is None or fp == initial, 'INIT_MISMATCH')
        initial = fp
        opt = optimizer(torch, m, arm)
        rec = {'initial_sha256': fp, 'trainable_parameters': sum((q.numel() for q in m.parameters() if q.requires_grad)), 'grid': r.GRID, 'epochs': {}}
        result['arms'][arm] = rec
        for ep in range(1, EPOCHS + 1):
            torch.cuda.reset_peak_memory_stats()
            m.train()
            rng = np.random.default_rng(SEED + ep)
            order = rng.permutation(len(entries))
            flips = rng.random(len(entries)) < 0.5
            plan = hashlib.sha256(order.tobytes() + flips.tobytes()).hexdigest()
            losses = []
            start = time.perf_counter()
            steps = 0
            if arm == 'B':
                need(plan == result['arms']['A']['epochs'][str(ep)]['draw_sha256'], 'DRAW_DRIFT')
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
                    print('V123', arm, ep, steps, '/', math.ceil(len(entries) / BATCH), flush=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            need(steps == math.ceil(len(entries) / BATCH), 'STEPS')
            ck = O / f'{arm}_epoch_{ep}.pth'
            torch.save({'model': {k: q.detach().cpu() for k, q in m.state_dict().items()}, 'parent_sha256': v83.CK, 'arm': arm, 'epoch': ep, 'seed': SEED, 'grid': r.GRID}, ck)
            write(O / f'{arm}_epoch_{ep}_LOSSES.json', losses)
            rows = r.evaluate(torch, m, b, d, p, old, nums, ref)
            write(O / f'{arm}_epoch_{ep}_RECORDS.json', rows)
            rec['epochs'][str(ep)] = {'metrics': r.stats(rows), 'checkpoint_sha256': sha(ck), 'draw_sha256': plan, 'steps': steps, 'mean_loss': {k: statistics.mean((q[k] for q in losses)) for k in losses[0]}, 'train_wall_seconds': elapsed, 'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
            write(O / 'SUMMARY.json', result)
            print('V123', arm, ep, rec['epochs'][str(ep)]['metrics']['all'], flush=True)
        final[arm] = rows
        del m, opt, x, y, hm, reg, loss
        torch.cuda.empty_cache()
    result['B_vs_A_final'] = paired(final['A'], final['B'])
    q = result['B_vs_A_final']['overall']
    result['candidate_screen'] = {'A_correct': q['A_correct'], 'B_correct': q['B_correct'], 'B_beats_A_by_19': q['B_correct'] - q['A_correct'] >= 19, 'B_beats_V69_by_19': q['B_correct'] >= 543, 'requires_manual_stratified_review': True, 'acceptance_pass': False}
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
                    write(O / 'BLOCKER.json', {'error_type': type(e).__name__})
                    pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L72: Analytic GT box encode/decode, including a single-pixel target at the border.
