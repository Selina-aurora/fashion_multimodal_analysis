# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Matched ResNet18 initialization pilot. Frozen V66 data, independent output."""
import argparse, math, random, statistics, traceback, zipfile
from pathlib import Path
import numpy as np
import v66 as b
import v66_1 as d
import v66_2 as a
import v66_3 as r3
H = b.H
O = H / 'output_v66_4'
O.mkdir(exist_ok=True)
ARMS = ('random_init', 'imagenet_init')
EPOCHS = 5
FIXED = 0.4

def build(torch, pretrained=None):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .tensor, .cat.
        pretrained: Input to the operation; see its use in the implementation.

    Returns:
        result of Net. See the branches below for exact values."""
    from torchvision.models import resnet18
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
            self.encoder = resnet18(weights=None)
            if pretrained is not None:
                self.encoder.load_state_dict(pretrained, strict=True)
            del self.encoder.layer4, self.encoder.fc, self.encoder.avgpool
            self.raw = block(4, 16)
            self.up2 = block(256 + 128, 96)
            self.up1 = block(96 + 64, 64)
            self.up0 = block(64 + 64, 32)
            self.full = block(32 + 16, 24)
            self.out = nn.Conv2d(24, b.K, 1)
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

def get_weights(torch, allow_download, local):
    """Implement the get weights operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .load, .hub.
        allow_download: Input to the operation; see its use in the implementation.
        local: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    from torchvision.models import ResNet18_Weights
    w = ResNet18_Weights.IMAGENET1K_V1
    path = Path(local).expanduser() if local else Path(torch.hub.get_dir()) / 'checkpoints' / 'resnet18-f37072fd.pth'
    if not path.is_file():
        b.need(not local and allow_download, 'PRETRAINED_WEIGHT_MISSING: provide --weights /path/resnet18-f37072fd.pth or --allow-weight-download')
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(w.url, str(path), hash_prefix='f37072fd', progress=True)
    h = b.sha(path)
    b.need(h.startswith('f37072fd'), 'PRETRAINED_WEIGHT_HASH')
    return (torch.load(path, map_location='cpu', weights_only=True), {'file': path.name, 'sha256': h, 'url': w.url, 'weights': 'IMAGENET1K_V1'})

def train(torch, arm, entries, nums, plan, pretrained):
    """Run the declared training procedure and record its results.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .save, .utils, .optim, .from_numpy, .Generator.
        arm: Declared comparison arm.
        entries: Input to the operation; see its use in the implementation.
        nums: Input to the operation; see its use in the implementation. Accesses: .tolist.
        plan: Input to the operation; see its use in the implementation. Accesses: ['names'].
        pretrained: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    a.seed(torch)

    class DS(torch.utils.data.Dataset):
        """DS encapsulates the state and operations for this experiment.
        Base classes: torch.utils.data.Dataset."""

        def __len__(self):
            return len(entries)

        def __getitem__(self, i):
            file, j, c = entries[i]
            with np.load(file, allow_pickle=False) as f:
                x = f['x'].copy()
                y = f['y'][j].copy()
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy()
                y = y[:, ::-1].copy()
            return (torch.from_numpy(x), torch.from_numpy(y), c)
    sampler = torch.utils.data.WeightedRandomSampler([1 / math.sqrt(nums[c]) for _, _, c in entries], num_samples=len(entries), replacement=True, generator=torch.Generator().manual_seed(b.SEED))
    loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0, generator=torch.Generator().manual_seed(b.SEED))
    m = build(torch, pretrained if arm == 'imagenet_init' else None).cuda()
    opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 0.0001}, {'params': [p for n, p in m.named_parameters() if not n.startswith('encoder.')], 'lr': 0.001}], weight_decay=0.0001)
    hist = []
    for ep in range(EPOCHS):
        m.train()
        losses = []
        for x, y, c in loader:
            x = x.cuda().float() / 255.0
            y = y.cuda().float()
            c = c.cuda()
            z = m(x)[torch.arange(len(x), device='cuda'), c]
            loss = a.loss_fn(torch, z, y, 'focal_dice')
            b.need(torch.isfinite(loss).item(), 'NONFINITE')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        hist.append({'epoch': ep + 1, 'steps': len(losses), 'mean_loss': statistics.mean(losses), 'losses': losses})
        print(arm, 'epoch', ep + 1, hist[-1]['mean_loss'], flush=True)
    ck = O / f'{arm}.pth'
    torch.save({'model': m.state_dict(), 'architecture': 'resnet18_l1_l3_raw_skip', 'arm': arm, 'plan_sha256': d.EXPECTED_PLAN, 'size': 160, 'classes': plan['names'], 'train_counts': nums.tolist(), 'epochs': EPOCHS}, ck)
    b.write(O / f'{arm}_LOSSES.json', hist)
    return (m.eval(), ck)

def timing(torch, m, plan, p, nums, anns, imgs, arm, rows):
    """Implement the timing operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.
        plan: Input to the operation; see its use in the implementation.
        p: Local path or input record, as used below.
        nums: Input to the operation; see its use in the implementation.
        anns: Input to the operation; see its use in the implementation.
        imgs: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `result`. See the branches below for exact values."""
    old = r3.O
    try:
        r3.O = O
        result = r3.timed(torch, m, plan, p, nums, 160, anns, imgs)
    finally:
        r3.O = old
    f = O / 'LATENCY_160_RECORDS.json'
    tr = b.read(f)
    f.rename(O / f'{arm}_LATENCY.json')
    ref = {d.key(x): x['sweep'][d.TH.index(FIXED)]['pred_bbox'] for x in rows}
    b.need(set(ref) == {d.key(x) for x in tr}, 'TIMING_KEYS')
    result['prediction_mismatches'] = sum((x['pred_bbox'] != ref[d.key(x)] for x in tr))
    return result

def run(args):
    """Execute the experiment procedure defined by this module.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_weight_download, .weights, .allow_live_gpu, .confirm_data_authorization."""
    b.need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    import torch
    b.need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    b.need(not any(((O / f'{arm}.pth').exists() for arm in ARMS)), 'CHECKPOINT_EXISTS: preserve old outputs')
    b.S = 160
    p = b.frozen()
    pf = b.O / 'PLAN.json'
    plan = b.read(pf)
    old = b.read(b.O / 'SUMMARY.json')
    prev = b.read(a.O / 'SUMMARY.json')
    last = b.read(r3.O / 'SUMMARY.json')
    b.need(b.sha(pf) == d.EXPECTED_PLAN == old['plan_sha256'] == prev['plan_sha256'] == last['plan_sha256'], 'PLAN_HASH')
    b.need(old['authorization_user_attested'] and last['status'] == 'DIAGNOSTIC_ONLY' and (last['latency_replay_status'] == 'PASS'), 'REFERENCE_STATE')
    b.need(b.sha(b.O / 'checkpoint_v66.pth') == d.EXPECTED_CK == old['checkpoint_sha256'], 'ORIGINAL_CHECKPOINT')
    b.need(b.sha(a.O / 'focal_dice.pth') == r3.REF_CK == prev['arms']['focal_dice']['checkpoint_sha256'], 'REFERENCE_CK')
    b.need(prev['comparison']['focal_dice']['fixed_0.4']['correct'] == 314 and last['fixed_0.4']['320']['correct'] == 222, 'REFERENCE_METRICS')
    b.need(plan['source_plan_sha256'] == b.sha(b.R / 'V65_1_PLAN.json'), 'SOURCE_PLAN')
    b.need(b.sha(p['annotation_path']) == p['annotation_sha256'] == plan['annotation_sha256'], 'ANN_HASH')
    b.need(not {x['image_sha256'] for x in plan['cases'] if x['split'] == 'train'} & {x['image_sha256'] for x in plan['cases'] if x['split'] == 'dev'}, 'SPLIT_LEAK')
    keys = {d.key(x) for x in old['records']}
    b.need(len(keys) == 908, 'DEV_KEYS')
    entries = []
    nums = np.zeros(b.K, int)
    for row in plan['cases']:
        f = b.O / row['cache']
        b.need(b.sha(f) == row['cache_sha256'], 'CACHE_HASH')
        if row['split'] == 'train':
            with np.load(f, allow_pickle=False) as z:
                b.need(z['x'].shape == (4, 160, 160) and z['y'].shape == (len(row['queries']), 160, 160), 'CACHE_SHAPE')
                for j, q in enumerate(row['queries']):
                    if q['resized_positive']:
                        c = q['category'] - 27
                        b.need(z['y'][j].any(), 'EMPTY_TARGET')
                        entries.append((f, j, c))
                        nums[c] += 1
    b.need(len(entries) == 2484 and dict(zip(map(str, b.IDS), map(int, nums))) == old['train_counts'], 'TRAIN_COUNTS')
    weights, meta = get_weights(torch, args.allow_weight_download, args.weights)
    anns = {int(x['id']): x for x in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    result = {'status': 'RUNNING', 'device': torch.cuda.get_device_name(), 'plan_sha256': d.EXPECTED_PLAN, 'train_queries': len(entries), 'dev_queries': len(keys), 'size': 160, 'epochs': EPOCHS, 'pretrained': meta, 'encoder_lr': 0.0001, 'decoder_lr': 0.001, 'fixed_threshold': FIXED, 'historical_unet': prev['comparison']['focal_dice'], 'arms': {}, 'limits': ['Random and ImageNet initialization matched within ResNet architecture; comparison to historical U-Net changes architecture and optimizer groups', 'Single seed, short training; fixed Dev positive queries with geometrically inferred GT parent; no holdout or negatives', 'Latency excludes parent generation, disk IO and language parsing; not end-to-end', 'No production promotion']}
    b.write(O / 'SUMMARY.json', result)
    for arm in ARMS:
        m, ck = train(torch, arm, entries, nums, plan, weights)
        rows = a.evaluate(torch, m, plan, p, nums, keys)
        b.write(O / f'{arm}_RECORDS.json', rows)
        ss = a.summarize(rows, plan)
        ss['checkpoint_sha256'] = b.sha(ck)
        ss['fixed_0.4'] = ss['overall']['sweep'][d.TH.index(FIXED)]
        ss['latency'] = timing(torch, m, plan, p, nums, anns, imgs, arm, rows)
        result['arms'][arm] = ss
        b.write(O / 'SUMMARY.json', result)
        del m
        torch.cuda.empty_cache()
    result['status'] = 'DIAGNOSTIC_ONLY'
    result['latency_replay_status'] = 'PASS' if all((s['latency']['prediction_mismatches'] == 0 for s in result['arms'].values())) else 'MISMATCH_REVIEW_REQUIRED'
    b.write(O / 'SUMMARY.json', result)
    print('V66.4_COMPLETE', {k: v['fixed_0.4'] for k, v in result['arms'].items()}, flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    torch.set_num_threads(2)
    a.selftest()
    a.seed(torch)
    m = build(torch)
    x = torch.rand(2, 4, 160, 160)
    y = m(x)
    b.need(y.shape == (2, b.K, 160, 160), 'SHAPE')
    target = torch.zeros((2, 160, 160))
    target[:, 23:28, 32:38] = 1
    loss = a.loss_fn(torch, y[:, 0], target, 'focal_dice')
    loss.backward()
    b.need(torch.isfinite(loss).item() and all((p.grad is None or torch.isfinite(p.grad).all().item() for p in m.parameters())), 'GRAD')
    from torchvision.models import resnet18
    state = resnet18(weights=None).state_dict()
    a.seed(torch)
    n = build(torch, state)
    b.need(torch.equal(n.encoder.conv1.weight, state['conv1.weight']), 'LOAD')
    a.seed(torch)
    q = build(torch)
    b.need(torch.equal(n.out.weight, q.out.weight), 'MATCHED_DECODER_INIT')
    print('V66.4_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_4_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.relative_to(H))
    with zipfile.ZipFile(dest) as z:
        b.need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'train', 'pack'])
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--allow-weight-download', action='store_true')
    p.add_argument('--weights')
    args = p.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
        elif args.phase == 'train':
            run(args)
        else:
            pack()
    except Exception as e:
        b.write(O / 'BLOCKER.json', {'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
