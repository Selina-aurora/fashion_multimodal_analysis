# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V66.6: matched warm-start mask vs joint mask/box supervision."""
import argparse, math, random, statistics, time, traceback, zipfile
import numpy as np
import v66 as b
import v66_1 as d
import v66_2 as a
import v66_4 as v
H = b.H
O = H / 'output_v66_6'
O.mkdir(exist_ok=True)
PRE = H / 'output_v66_5'
REF = '62793d786eeea15a61bfff7274aa368c6541cba3e49650aea2b012a1bf23ec04'
TH = 0.4
EPOCHS = 3

def build(torch, joint=False):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .cat, .no_grad, .minimum, .maximum.
        joint: Input to the operation; see its use in the implementation.

    Returns:
        result of Net. See the branches below for exact values."""
    nn = torch.nn
    f = nn.functional

    class Net(nn.Module):
        """Net encapsulates the state and operations for this experiment.

        Public methods: forward.
        Base classes: nn.Module."""

        def __init__(self):
            super().__init__()
            self.base = v.build(torch)
            self.joint = joint
            if joint:
                self.head = nn.Sequential(nn.AdaptiveAvgPool2d((10, 10)), nn.Flatten(), nn.Linear(2400, 256), nn.ReLU(), nn.Linear(256, b.K * 4))
                with torch.no_grad():
                    self.head[-1].bias.copy_(torch.tensor([-1.0, -1.0, 1.0, 1.0]).repeat(b.K))

        def forward(self, x):
            """Compute the model forward pass for the supplied input tensors.

            Args:
                x: Input to the operation; see its use in the implementation.

            Returns:
                2-element tuple. See the branches below for exact values."""
            m = self.base
            e = m.encoder
            raw = m.raw(x)
            s = e.relu(e.bn1(e.conv1((x[:, :3] - m.mean) / m.std)))
            l = e.layer1(e.maxpool(s))
            mid = e.layer2(l)
            h = e.layer3(mid)

            def merge(t, skip, block):
                """Implement the merge operation in this experiment.

                Args:
                    t: Input to the operation; see its use in the implementation.
                    skip: Input to the operation; see its use in the implementation. Accesses: .shape.
                    block: Input to the operation; see its use in the implementation.

                Returns:
                    result of block. See the branches below for exact values."""
                return block(torch.cat((f.interpolate(t, size=skip.shape[-2:], mode='bilinear', align_corners=False), skip), dim=1))
            feat = merge(merge(merge(merge(h, mid, m.up2), l, m.up1), s, m.up0), raw, m.full)
            mask = m.out(feat)
            if not self.joint:
                return (mask, None)
            q = self.head(feat).reshape(-1, b.K, 4).sigmoid()
            return (mask, torch.cat((torch.minimum(q[..., :2], q[..., 2:]), torch.maximum(q[..., :2], q[..., 2:])), dim=-1))
    return Net()

def target(box, gt):
    """Implement the target operation in this experiment.

    Args:
        box: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation. Accesses: [0], [1], [2], [3].

    Returns:
        `t`. See the branches below for exact values."""
    x, y, X, Y = box
    t = np.array([(gt[0] - x) / (X - x), (gt[1] - y) / (Y - y), (gt[2] - x) / (X - x), (gt[3] - y) / (Y - y)], np.float32).clip(0, 1)
    b.need(t[2] > t[0] and t[3] > t[1], 'INVALID_CLIPPED_GT')
    return t

def paste_box(q, box):
    """Implement the paste box operation in this experiment.

    Args:
        q: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    x, y, X, Y = box
    u, v, U, V = map(float, q)
    p = [max(x, min(X, math.floor(x + u * (X - x)))), max(y, min(Y, math.floor(y + v * (Y - y)))), max(x, min(X, math.ceil(x + U * (X - x)))), max(y, min(Y, math.ceil(y + V * (Y - y))))]
    return p if p[2] > p[0] and p[3] > p[1] else None

def boxloss(torch, p, t):
    """Implement the boxloss operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .minimum, .maximum.
        p: Local path or input record, as used below.
        t: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    f = torch.nn.functional
    area = lambda z: (z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1)
    inter = (torch.minimum(p[..., 2:], t[..., 2:]) - torch.maximum(p[..., :2], t[..., :2])).clamp(min=0).prod(-1)
    union = area(p) + area(t) - inter
    outer = (torch.maximum(p[..., 2:], t[..., 2:]) - torch.minimum(p[..., :2], t[..., :2])).clamp(min=0).prod(-1)
    giou = inter / union.clamp(min=1e-08) - (outer - union) / outer.clamp(min=1e-08)
    return f.smooth_l1_loss(p, t, beta=0.1) + (1 - giou).mean()

def evaluate(torch, m, plan, p, nums, keys):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .inference_mode, .cuda, .from_numpy.
        m: Failure message or metric input, as used below.
        plan: Input to the operation; see its use in the implementation. Accesses: ['cases'].
        p: Local path or input record, as used below. Accesses: ['images'], ['source_archive'], ['annotation_path'].
        nums: Input to the operation; see its use in the implementation.
        keys: Input to the operation; see its use in the implementation.

    Returns:
        `rows`. See the branches below for exact values."""
    anns = {int(q['id']): q for q in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    rows = []
    with zipfile.ZipFile(p['source_archive']) as z, torch.inference_mode():
        for r in plan['cases']:
            if r['split'] != 'dev':
                continue
            im = b.input_image(imgs[r['image_id']], z)
            w, h = im.size
            parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            b.need(b.crop_box(parent) == box, 'PARENT_DRIFT')
            x, y, X, Y = box
            for q in r['queries']:
                c = q['category'] - 27
                supported = bool(nums[c])
                gt = np.logical_or.reduce([b.decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
                b.need(b.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
                torch.cuda.synchronize()
                start = time.perf_counter()
                inp = torch.from_numpy(b.tensor_input(im, parent, box)).cuda().float()[None] / 255.0
                ml, bl = m(inp)
                prob = ml[0, c].sigmoid().cpu().numpy()
                pb = b.bbox(b.paste(prob >= TH if supported else np.zeros_like(prob, dtype=bool), box, (w, h)))
                direct = paste_box(bl[0, c].cpu().numpy(), box) if bl is not None and supported else None
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000
                mask = b.paste(prob >= TH if supported else np.zeros_like(prob, dtype=bool), box, (w, h))
                mi = b.iou(mask, gt)
                area = int(gt[y:Y, x:X].sum()) / ((X - x) * (Y - y))
                rows.append({'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'supported': supported, 'area_bin': d.area_bin(area), 'gt_bbox': q['bbox'], 'mask_bbox': pb, 'mask_bbox_iou': b.boxiou(pb, q['bbox']), 'mask_iou': mi, 'direct_bbox': direct, 'direct_bbox_iou': b.boxiou(direct, q['bbox']), 'crop_upper_bound': b.boxiou([max(x, q['bbox'][0]), max(y, q['bbox'][1]), min(X, q['bbox'][2]), min(Y, q['bbox'][3])], q['bbox']), 'latency_ms': ms})
    b.need(len(rows) == 908 and {d.key(x) for x in rows} == keys, 'DEV_KEYS')
    return rows

def summary(rows, joint):
    """Aggregate the experiment evidence without changing the underlying records.

    Args:
        rows: Input to the operation; see its use in the implementation.
        joint: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""

    def group(rs):
        """Implement the group operation in this experiment.

        Args:
            rs: Input to the operation; see its use in the implementation.

        Returns:
            `out`. See the branches below for exact values."""
        out = {'n': len(rs), 'mask_correct': sum((x['mask_bbox_iou'] >= 0.5 for x in rs)), 'mask_empty': sum((x['mask_bbox'] is None for x in rs)), 'mask_iou_mean': statistics.mean((x['mask_iou'] for x in rs)), 'crop_upper_correct': sum((x['crop_upper_bound'] >= 0.5 for x in rs))}
        if joint:
            out.update(direct_correct=sum((x['direct_bbox_iou'] >= 0.5 for x in rs)), direct_empty=sum((x['direct_bbox'] is None for x in rs)), either_correct=sum((max(x['direct_bbox_iou'], x['mask_bbox_iou']) >= 0.5 for x in rs)))
        return out
    vals = sorted((x['latency_ms'] for x in rows if x['supported']))
    return {'overall': group(rows), 'area_bins': {k: group([x for x in rows if x['area_bin'] == k]) for k in sorted({x['area_bin'] for x in rows})}, 'classes': {str(k): group([x for x in rows if x['category'] == k]) for k in sorted({x['category'] for x in rows})}, 'latency_ms': {'mean': statistics.mean(vals), 'p95': vals[math.ceil(0.95 * len(vals)) - 1], 'n': len(vals)}}

def run(args):
    """Execute the experiment procedure defined by this module.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization."""
    import torch
    b.need(args.allow_live_gpu and args.confirm_data_authorization and torch.cuda.is_available(), 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    b.need(not any(O.glob('*.pth')), 'CHECKPOINT_EXISTS')
    b.S = 160
    p = b.frozen()
    pf = b.O / 'PLAN.json'
    plan = b.read(pf)
    old = b.read(b.O / 'SUMMARY.json')
    prev = b.read(PRE / 'SUMMARY.json')
    ckfile = PRE / 'epoch_7.pth'
    b.need(b.sha(pf) == d.EXPECTED_PLAN == old['plan_sha256'] == prev['plan_sha256'], 'PLAN_HASH')
    b.need(old['authorization_user_attested'] and prev['status'] == 'DIAGNOSTIC_ONLY' and (prev['latency_replay_status'] == 'PASS'), 'REFERENCE_STATE')
    b.need(b.sha(ckfile) == REF == prev['checkpoints']['epoch_7']['checkpoint_sha256'], 'CK_HASH')
    b.need(b.sha(p['annotation_path']) == p['annotation_sha256'] == plan['annotation_sha256'], 'ANN_HASH')
    b.need(plan['source_plan_sha256'] == b.sha(b.R / 'V65_1_PLAN.json'), 'SOURCE_PLAN')
    b.need(not {r['image_sha256'] for r in plan['cases'] if r['split'] == 'train'} & {r['image_sha256'] for r in plan['cases'] if r['split'] == 'dev'}, 'SPLIT_LEAK')
    entries = []
    nums = np.zeros(b.K, int)
    for r in plan['cases']:
        file = b.O / r['cache']
        b.need(b.sha(file) == r['cache_sha256'], 'CACHE_HASH')
        if r['split'] == 'train':
            with np.load(file, allow_pickle=False) as f:
                for j, q in enumerate(r['queries']):
                    if q['resized_positive']:
                        c = q['category'] - 27
                        b.need(f['y'][j].any(), 'EMPTY_TARGET')
                        entries.append((file, j, c, target(r['box'], q['bbox'])))
                        nums[c] += 1
    b.need(len(entries) == 2484 and dict(zip(map(str, b.IDS), map(int, nums))) == old['train_counts'], 'TRAIN_COUNTS')
    keys = {d.key(x) for x in old['records']}
    b.need(len(keys) == 908, 'DEV_KEYS')
    ck = torch.load(ckfile, map_location='cpu', weights_only=True)
    b.need(ck['epochs'] == 7 and ck['plan_sha256'] == d.EXPECTED_PLAN and (ck['train_counts'] == nums.tolist()), 'CK_META')

    def init(joint):
        """Implement the init operation in this experiment.

        Args:
            joint: Input to the operation; see its use in the implementation.

        Returns:
            result of m.cuda. See the branches below for exact values."""
        a.seed(torch)
        m = build(torch, joint)
        m.base.load_state_dict(ck['model'], strict=True)
        return m.cuda()
    m = init(False).eval()
    with torch.inference_mode():
        for _ in range(20):
            m(torch.zeros(1, 4, 160, 160, device='cuda'))
    torch.cuda.synchronize()
    rows = evaluate(torch, m, plan, p, nums, keys)
    refs = {d.key(x): x['sweep'][d.TH.index(TH)]['pred_bbox'] for x in b.read(PRE / 'epoch_7_RECORDS.json')}
    mismatch = sum((x['mask_bbox'] != refs[d.key(x)] for x in rows))
    fixed = sum((x['mask_bbox_iou'] >= 0.5 for x in rows))
    b.write(O / 'REPLAY_CHECK.json', {'status': 'PASS' if mismatch == 0 and fixed == 429 else 'FAIL', 'mismatches': mismatch, 'correct': fixed})
    b.need(mismatch == 0 and fixed == 429, 'REPLAY_MISMATCH')
    del m
    result = {'status': 'RUNNING', 'plan_sha256': d.EXPECTED_PLAN, 'reference_checkpoint_sha256': REF, 'baseline': summary(rows, False), 'arms': {}, 'limits': ['Fixed positive Dev, inferred parents, no independent holdout or negatives', 'New optimizer and one seed', 'Direct box cannot represent disconnected masks; direct output has no absence score', 'Latency excludes upstream parent detection/language parsing; includes both heads for joint arm', 'Either correct is oracle only, not deployable selection']}
    b.write(O / 'SUMMARY.json', result)

    class DS(torch.utils.data.Dataset):
        """DS encapsulates the state and operations for this experiment.
        Base classes: torch.utils.data.Dataset."""

        def __len__(self):
            return len(entries)

        def __getitem__(self, i):
            file, j, c, t = entries[i]
            t = t.copy()
            with np.load(file, allow_pickle=False) as f:
                x = f['x'].copy()
                y = f['y'][j].copy()
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy()
                y = y[:, ::-1].copy()
                t[[0, 2]] = 1 - t[[2, 0]]
            return (torch.from_numpy(x), torch.from_numpy(y), c, torch.from_numpy(t))
    for joint in (False, True):
        tag = 'joint' if joint else 'mask_only'
        m = init(joint)
        seed = b.SEED + 7
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        sampler = torch.utils.data.WeightedRandomSampler([1 / math.sqrt(nums[c]) for _, _, c, _ in entries], num_samples=len(entries), replacement=True, generator=torch.Generator().manual_seed(seed))
        loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0, generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.AdamW([{'params': m.base.encoder.parameters(), 'lr': 0.0001}, {'params': [q for n, q in m.named_parameters() if not n.startswith('base.encoder.')], 'lr': 0.001}], weight_decay=0.0001)
        hist = []
        for ep in range(EPOCHS):
            m.train()
            losses = []
            bloss = []
            for x, y, c, t in loader:
                x = x.cuda().float() / 255.0
                y = y.cuda().float()
                c = c.cuda()
                t = t.cuda()
                idx = torch.arange(len(x), device='cuda')
                ml, bl = m(x)
                lm = a.loss_fn(torch, ml[idx, c], y, 'focal_dice')
                lb = boxloss(torch, bl[idx, c], t) if joint else lm.new_zeros(())
                loss = lm + lb
                b.need(torch.isfinite(loss).item(), 'NONFINITE')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(lm.detach()))
                bloss.append(float(lb.detach()))
            hist.append({'epoch': ep + 8, 'mask_loss': statistics.mean(losses), 'box_loss': statistics.mean(bloss)})
            b.write(O / f'{tag}_LOSSES.json', hist)
            print(tag, hist[-1], flush=True)
        m.eval()
        out = O / f'{tag}.pth'
        torch.save({'model': m.state_dict(), 'joint': joint, 'plan_sha256': d.EXPECTED_PLAN, 'warm_start_sha256': REF, 'epochs': 10}, out)
        with torch.inference_mode():
            for _ in range(20):
                m(torch.zeros(1, 4, 160, 160, device='cuda'))
        torch.cuda.synchronize()
        rows = evaluate(torch, m, plan, p, nums, keys)
        b.write(O / f'{tag}_RECORDS.json', rows)
        result['arms'][tag] = summary(rows, joint)
        result['arms'][tag]['checkpoint_sha256'] = b.sha(out)
        b.write(O / 'SUMMARY.json', result)
        del m
    result['status'] = 'DIAGNOSTIC_ONLY'
    b.write(O / 'SUMMARY.json', result)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    torch.set_num_threads(2)
    a.seed(torch)
    m = build(torch, True).eval()
    x = torch.rand(2, 4, 160, 160)
    ml, bl = m(x)
    b.need(ml.shape == (2, b.K, 160, 160) and bl.shape == (2, b.K, 4), 'SHAPE')
    b.need(torch.equal(ml, m.base(x)), 'MASK_EQUIVALENCE')
    t = torch.tensor([[0.1, 0.2, 0.4, 0.5], [0.3, 0.4, 0.8, 0.9]])
    loss = boxloss(torch, bl[:, 0], t)
    loss.backward()
    b.need(torch.isfinite(loss).item() and m.head[-1].weight.grad.abs().sum().item() > 0, 'BOX_GRAD')
    b.need(abs(boxloss(torch, t, t).item()) < 1e-06, 'IDENTITY_LOSS')
    b.need(paste_box([0.25, 0.25, 0.75, 0.75], [10, 20, 110, 220]) == [35, 70, 85, 170], 'COORD')
    b.need(np.allclose(target([10, 20, 110, 220], [35, 70, 85, 170]), [0.25, 0.25, 0.75, 0.75]), 'TARGET')
    print('V66.6_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_6_RESULTS.zip'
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
