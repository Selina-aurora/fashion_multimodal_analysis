# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Matched pretrained ResNet18/34 full-network part-localization pilot. DEV only."""
import argparse, collections, hashlib, json, math, pathlib, shutil, statistics, time, traceback, zipfile, tempfile
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v111'
DEST = H.parent / 'PRD31_1127_V111_PART_BACKBONE_AB_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
EPOCHS = 3
MICRO = 4
ACCUM = 4
DRAWS = 12432
SEED = 20261127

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
    q = p.with_suffix(p.suffix + '.tmp')
    q.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()))
    q.replace(p)

def fresh():
    """Implement the fresh operation in this experiment."""
    need(not any((p.exists() for p in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')

def build(torch, k, depth, weights=None):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .manual_seed, .random, .tensor, .cat.
        k: Input to the operation; see its use in the implementation.
        depth: Input to the operation; see its use in the implementation.
        weights: Input to the operation; see its use in the implementation.

    Returns:
        result of Net. See the branches below for exact values."""
    from torchvision.models import resnet18, resnet34
    nn = torch.nn
    f = nn.functional

    def block(c, o):
        """Implement the block operation in this experiment.

        Args:
            c: Input to the operation; see its use in the implementation.
            o: Input to the operation; see its use in the implementation.

        Returns:
            result of nn.Sequential. See the branches below for exact values."""
        return nn.Sequential(nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Net(nn.Module):
        """Net encapsulates the state and operations for this experiment.

        Public methods: forward.
        Base classes: nn.Module."""

        def __init__(self):
            super().__init__()
            self.encoder = {18: resnet18, 34: resnet34}[depth](weights=None)
            if weights is not None:
                self.encoder.load_state_dict(weights, strict=True)
            del self.encoder.layer4, self.encoder.fc, self.encoder.avgpool
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                self.raw = block(4, 16)
                self.up2 = block(384, 96)
                self.up1 = block(160, 64)
                self.up0 = block(128, 32)
                self.full = block(48, 24)
                self.out = nn.Conv2d(24, k, 1)
            self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
            self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

        def forward(self, x):
            """Compute the model forward pass for the supplied input tensors.

            Args:
                x: Input to the operation; see its use in the implementation.

            Returns:
                result of self.out. See the branches below for exact values."""
            e = self.encoder
            raw = self.raw(x)
            s = e.relu(e.bn1(e.conv1((x[:, :3] - self.mean) / self.std)))
            l = e.layer1(e.maxpool(s))
            m = e.layer2(l)
            h = e.layer3(m)

            def merge(v, skip, block):
                """Implement the merge operation in this experiment.

                Args:
                    v: Input to the operation; see its use in the implementation.
                    skip: Input to the operation; see its use in the implementation. Accesses: .shape.
                    block: Input to the operation; see its use in the implementation.

                Returns:
                    result of block. See the branches below for exact values."""
                return block(torch.cat((f.interpolate(v, size=skip.shape[-2:], mode='bilinear', align_corners=False), skip), dim=1))
            return self.out(merge(merge(merge(merge(h, m, self.up2), l, self.up1), s, self.up0), raw, self.full))
    return Net()

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    torch.set_num_threads(2)
    m = build(torch, 19, 18)
    n = build(torch, 19, 34)
    need(all((torch.equal(t, n.state_dict()[k]) for k, t in m.state_dict().items() if not k.startswith('encoder.'))), 'DECODER_INIT')
    for a in (m, n):
        x = torch.rand(2, 4, 160, 160)
        y = a(x)
        need(tuple(y.shape) == (2, 19, 160, 160), 'SHAPE')
        y.square().mean().backward()
        need(all((p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in a.parameters())), 'GRAD')
    need(DRAWS % (MICRO * ACCUM) == 0, 'STEPS')
    print('V111_SELFTEST_PASS', flush=True)

def get_weights(torch, depth, args):
    """Implement the get weights operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .load, .hub.
        depth: Input to the operation; see its use in the implementation.
        args: Input to the operation; see its use in the implementation. Accesses: .allow_weight_download.

    Returns:
        2-element tuple. See the branches below for exact values."""
    from torchvision.models import ResNet18_Weights, ResNet34_Weights
    w = {18: ResNet18_Weights.IMAGENET1K_V1, 34: ResNet34_Weights.IMAGENET1K_V1}[depth]
    name = w.url.rsplit('/', 1)[-1]
    prefix = name.rsplit('-', 1)[-1].split('.')[0]
    explicit = getattr(args, f'weights{depth}')
    p = pathlib.Path(explicit).expanduser() if explicit else pathlib.Path(torch.hub.get_dir()) / 'checkpoints' / name
    if not p.is_file():
        need(not explicit and args.allow_weight_download, f'WEIGHTS_MISSING_{depth}: {p}; use --allow-weight-download or --weights{depth} PATH')
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
            q = pathlib.Path(tmp) / name
            torch.hub.download_url_to_file(w.url, str(q), hash_prefix=prefix, progress=True)
            need(sha(q).startswith(prefix), 'WEIGHT_HASH')
            need(not p.exists(), 'WEIGHT_PATH_EXISTS')
            q.rename(p)
    h = sha(p)
    need(h.startswith(prefix), 'WEIGHT_HASH_' + str(depth))
    return (torch.load(p, map_location='cpu', weights_only=True), {'name': name, 'sha256': h, 'source': w.url})

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        12-element tuple. See the branches below for exact values."""
    import v83
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = v83.sources()
    need(b.S == 160, 'BASE_SIZE')
    need(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 7 * 2 ** 30, 'GPU_FREE_LT_7GIB')
    need(len(entries) == 12425, 'TRAIN_COUNT')
    return (torch, u, b, d, a, v, p, old, entries, nums, state, ref)

def plan(torch, u, entries, nums):
    """Implement the plan operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .tensor, .double, .Generator, .multinomial, .rand.
        u: Input to the operation; see its use in the implementation. Accesses: .factor.
        entries: Input to the operation; see its use in the implementation.
        nums: Input to the operation; see its use in the implementation.

    Returns:
        list. See the branches below for exact values."""
    import numpy as np
    groups = collections.defaultdict(list)
    for i, (f, j, c) in enumerate(entries):
        groups[f].append((i, j))
    areas = np.zeros(len(entries))
    for f, ii in groups.items():
        with np.load(f, allow_pickle=False) as z:
            for i, j in ii:
                areas[i] = np.count_nonzero(z['y'][j]) / z['y'][j].size
    need(np.all(areas > 0), 'EMPTY_TRAIN_MASK')
    w = torch.tensor([u.factor(areas[i]) / math.sqrt(nums[c]) for i, (_, _, c) in enumerate(entries)], dtype=torch.double)
    g = torch.Generator().manual_seed(SEED)
    return [{'indices': torch.multinomial(w, DRAWS, replacement=True, generator=g).tolist(), 'horizontal_flip': (torch.rand(DRAWS, generator=g) < 0.5).tolist()} for _ in range(EPOCHS)]

def preflight(args):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        args: Input to the operation; see its use in the implementation."""
    fresh()
    selftest()
    torch, u, b, d, a, v, p, old, entries, nums, state, ref = sources()
    for depth in (18, 34):
        w, meta = get_weights(torch, depth, args)
        m = build(torch, b.K, depth, w).cuda().train()
        x = torch.rand(MICRO, 4, 160, 160, device='cuda')
        y = torch.zeros(MICRO, 160, 160, device='cuda')
        y[:, 40:60, 40:60] = 1
        z = m(x)
        loss = a.loss_fn(torch, z[:, 0], y, 'focal_dice')
        need(bool(torch.isfinite(loss).item()), 'LOSS')
        loss.backward()
        torch.cuda.synchronize()
        del m, w, x, y, z, loss
        torch.cuda.empty_cache()
        print('V111_WEIGHTS', depth, meta, flush=True)
    print('V111_PREFLIGHT_PASS', flush=True)

def train(args):
    """Run the declared training procedure and record its results.

    Args:
        args: Input to the operation; see its use in the implementation."""
    import numpy as np
    import v83
    fresh()
    selftest()
    torch, u, b, d, a, v, p, old, entries, nums, state, ref = sources()
    weights = {dep: get_weights(torch, dep, args) for dep in (18, 34)}
    plans = plan(torch, u, entries, nums)
    O.mkdir()
    write(O / 'DRAW_PLAN.json', plans)
    ph = sha(O / 'DRAW_PLAN.json')
    idx = d.TH.index(0.4)
    keys = {d.key(r) for r in ref}
    a.seed(torch)
    base = v.build(torch)
    base.load_state_dict(state['model'], strict=True)
    base = base.cuda().eval()
    rows = a.evaluate(torch, base, old, p, nums, keys)
    lookup = {d.key(r): r['sweep'][idx] for r in ref}
    mis = sum((r['sweep'][idx]['pred_bbox'] != lookup[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success'] != lookup[d.key(r)]['success'] for r in rows))
    need(len(rows) == 908 and {d.key(r) for r in rows} == keys and (mis == 0), 'V69_REPLAY_FAIL')
    del base
    torch.cuda.empty_cache()
    result = {'status': 'RUNNING', 'baseline_correct': 524, 'baseline_mismatches': mis, 'draw_plan_sha256': ph, 'weights': {str(k): z[1] for k, z in weights.items()}, 'epochs': EPOCHS, 'draws_per_epoch': DRAWS, 'optimizer_steps_per_epoch': DRAWS // (MICRO * ACCUM), 'holdout_image_reads': 0, 'arms': {}, 'limits': ['Both arms fresh ImageNet initializations, not warm-start V69; historical V69 was trained longer.', 'Single seed; different backbone sizes and compute; fixed positive queries with geometric GT parents.', 'No latency measurement or production promotion.']}
    write(O / 'SUMMARY.json', result)
    for arm, dep in [('A', 18), ('B', 34)]:
        a.seed(torch)
        m = build(torch, b.K, dep, weights[dep][0]).cuda()
        opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 0.0001}, {'params': [q for n, q in m.named_parameters() if not n.startswith('encoder.')], 'lr': 0.001}], weight_decay=0.0001)
        hist = []
        start = time.perf_counter()
        for ep, q in enumerate(plans, 1):
            m.train()
            losses = []
            opt.zero_grad(set_to_none=True)
            for step in range(0, DRAWS, MICRO):
                xx = []
                yy = []
                cc = []
                for j in range(step, step + MICRO):
                    f, i, c = entries[q['indices'][j]]
                    with np.load(f, allow_pickle=False) as z:
                        x = z['x'].copy()
                        y = z['y'][i].copy()
                    if q['horizontal_flip'][j]:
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
                if (step // MICRO + 1) % 800 == 0:
                    print('V111', arm, ep, (step + MICRO) // (MICRO * ACCUM), '/', DRAWS // (MICRO * ACCUM), flush=True)
            hist.append({'epoch': ep, 'mean_loss': statistics.mean(losses), 'losses': losses})
            write(O / f'{arm}_LOSSES.json', hist)
            ck = O / f'{arm}_epoch{ep}.pth'
            torch.save({'model': m.state_dict(), 'architecture': f'resnet{dep}_l1_l3_raw_skip', 'size': 160, 'classes': old['names'], 'draw_plan_sha256': ph, 'epochs': ep}, ck)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        m.eval()
        rr = a.evaluate(torch, m, old, p, nums, keys)
        write(O / f'{arm}_RECORDS.json', rr)
        s = a.summarize(rr, old)
        result['arms'][arm] = {'depth': dep, 'parameters': sum((q.numel() for q in m.parameters())), 'fixed_0.4': s['overall']['sweep'][idx], 'per_class': {k: z['sweep'][idx] for k, z in s['per_class'].items()}, 'vs_v69': v83.metrics(ref, rr, d.key, idx), 'checkpoint_sha256': sha(ck), 'train_wall_seconds': elapsed}
        write(O / 'SUMMARY.json', result)
        print('V111', arm, result['arms'][arm]['fixed_0.4'], flush=True)
        del m, opt, x, y, c, loss
        torch.cuda.empty_cache()
    result['B_vs_A'] = v83.metrics(read(O / 'A_RECORDS.json'), read(O / 'B_RECORDS.json'), d.key, idx)
    result['status'] = 'DIAGNOSTIC_ONLY'
    write(O / 'SUMMARY.json', result)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    need(O.is_dir() and (not DEST.exists()) and (not LATEST.exists()), 'PACK_PATH')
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
    p.add_argument('--allow-weight-download', action='store_true')
    p.add_argument('--weights18')
    p.add_argument('--weights34')
    args = p.parse_args()
    if args.phase == 'selftest':
        selftest()
    elif args.phase == 'pack':
        pack()
    else:
        need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
        if args.phase == 'preflight':
            preflight(args)
        else:
            try:
                train(args)
            except Exception as e:
                if O.is_dir() and (not DEST.exists()) and (not LATEST.exists()):
                    write(O / 'BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
                    pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L25: Equal decoder initialization irrespective of backbone depth; fork restores global RNG.
