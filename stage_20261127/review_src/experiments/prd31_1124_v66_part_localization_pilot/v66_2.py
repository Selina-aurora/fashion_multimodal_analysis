# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Controlled loss ablation on the frozen V66 dataset; no production promotion."""
import argparse, collections, math, random, statistics, traceback, zipfile
from pathlib import Path
import numpy as np
import v66 as b
import v66_1 as d
H = b.H
O = H / 'output_v66_2'
O.mkdir(exist_ok=True)
ARMS = ('bce_dice', 'focal_dice', 'bce_tversky')
EPOCHS = 5

def loss_fn(torch, z, y, arm):
    """Compute the training objective defined for this experiment arm.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn.
        z: Input to the operation; see its use in the implementation. Accesses: .sigmoid.
        y: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.

    Returns:
        computed result. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    f = torch.nn.functional
    p = z.sigmoid()
    dims = (1, 2)
    bce = f.binary_cross_entropy_with_logits(z, y, reduction='none')
    tp = (p * y).sum(dims)
    fp = (p * (1 - y)).sum(dims)
    fn = ((1 - p) * y).sum(dims)
    dice = (1 - (2 * tp + 1) / ((p + y).sum(dims) + 1)).mean()
    if arm == 'bce_dice':
        return bce.mean() + dice
    if arm == 'focal_dice':
        pt = p * y + (1 - p) * (1 - y)
        alpha = 0.75 * y + 0.25 * (1 - y)
        return (alpha * (1 - pt).square() * bce).mean() + dice
    if arm == 'bce_tversky':
        return bce.mean() + (1 - (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)).mean()
    raise ValueError(arm)

def seed(torch):
    """Implement the seed operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .manual_seed, .cuda, .backends."""
    random.seed(b.SEED)
    np.random.seed(b.SEED)
    torch.manual_seed(b.SEED)
    torch.cuda.manual_seed_all(b.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train_arm(torch, arm, entries, nums, plan):
    """Implement the train arm operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .save, .utils, .optim, .from_numpy, .Generator.
        arm: Declared comparison arm.
        entries: Input to the operation; see its use in the implementation.
        nums: Input to the operation; see its use in the implementation. Accesses: .tolist.
        plan: Input to the operation; see its use in the implementation. Accesses: ['names'].

    Returns:
        2-element tuple. See the branches below for exact values."""
    seed(torch)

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
    sampler = torch.utils.data.WeightedRandomSampler([1 / math.sqrt(nums[c]) for _, _, c in entries], num_samples=len(entries), replacement=True, generator=torch.Generator().manual_seed(b.SEED))
    loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0, generator=torch.Generator().manual_seed(b.SEED))
    m = b.build(torch).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    hist = []
    for ep in range(EPOCHS):
        m.train()
        losses = []
        for x, y, c in loader:
            x = x.cuda().float() / 255.0
            y = y.cuda().float()
            c = c.cuda()
            z = m(x)[torch.arange(len(x), device='cuda'), c]
            loss = loss_fn(torch, z, y, arm)
            b.need(torch.isfinite(loss).item(), 'NONFINITE_LOSS:' + arm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        hist.append({'epoch': ep + 1, 'steps': len(losses), 'mean_loss': statistics.mean(losses), 'losses': losses})
        print(arm, 'epoch', ep + 1, hist[-1]['mean_loss'], flush=True)
    ck = O / f'{arm}.pth'
    torch.save({'model': m.state_dict(), 'plan_sha256': d.EXPECTED_PLAN, 'size': b.S, 'classes': plan['names'], 'train_counts': nums.tolist(), 'arm': arm, 'epochs': EPOCHS}, ck)
    b.write(O / f'{arm}_LOSSES.json', hist)
    return (m.eval(), ck)

def evaluate(torch, m, plan, p, nums, oldkeys):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .inference_mode, .from_numpy.
        m: Failure message or metric input, as used below.
        plan: Input to the operation; see its use in the implementation. Accesses: ['cases'].
        p: Local path or input record, as used below. Accesses: ['images'], ['source_archive'], ['annotation_path'].
        nums: Input to the operation; see its use in the implementation.
        oldkeys: Input to the operation; see its use in the implementation.

    Returns:
        `rows`. See the branches below for exact values."""
    anns = {int(a['id']): a for a in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    rows = []
    dev = [r for r in plan['cases'] if r['split'] == 'dev']
    with zipfile.ZipFile(p['source_archive']) as z, torch.inference_mode():
        for i, r in enumerate(dev):
            src = imgs[r['image_id']]
            b.need(src['split'] == 'dev' and src['image_sha256'] == r['image_sha256'], 'SOURCE_DRIFT')
            im = b.input_image(src, z)
            w, h = im.size
            parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            b.need(b.crop_box(parent) == box, 'PARENT_BOX_DRIFT')
            x, y, X, Y = box
            inp = torch.from_numpy(b.tensor_input(im, parent, box)).cuda().float()[None] / 255.0
            probs = m(inp)[0].sigmoid().cpu().numpy()
            b.need(np.isfinite(probs).all(), 'NONFINITE_PROBS')
            for q in r['queries']:
                c = q['category'] - 27
                supported = bool(nums[c])
                gt = np.logical_or.reduce([b.decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
                b.need(b.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
                pr = probs[c]
                small = b.resize_mask(gt[y:Y, x:X], (b.S, b.S))
                fg = pr[small]
                bg = pr[~small]
                area = int(gt[y:Y, x:X].sum()) / ((X - x) * (Y - y))
                rows.append({'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'supported': supported, 'area_fraction': area, 'area_bin': d.area_bin(area), 'resized_gt_pixels': int(small.sum()), 'prob_max': float(pr.max()) if supported else None, 'fg_mean': float(fg.mean()) if supported and fg.size else None, 'bg_mean': float(bg.mean()) if supported and bg.size else None, 'sweep': d.evaluate(pr, box, gt, q['bbox'], supported)})
            if (i + 1) % 100 == 0:
                print('eval', i + 1, '/', len(dev), flush=True)
    b.need(len(rows) == 908 and len({d.key(r) for r in rows}) == 908 and ({d.key(r) for r in rows} == oldkeys), 'DEV_KEYS')
    return rows

def summarize(rows, plan):
    """Aggregate per-record evidence using this experiment’s grouping rules.

    Args:
        rows: Input to the operation; see its use in the implementation.
        plan: Input to the operation; see its use in the implementation. Accesses: ['names'].

    Returns:
        mapping. See the branches below for exact values."""
    return {'overall': d.stats(rows), 'supported_only': d.stats([r for r in rows if r['supported']]), 'per_class': {plan['names'][str(c)]: d.stats([r for r in rows if r['category'] == c]) for c in b.IDS}, 'per_area_bin': {a: d.stats([r for r in rows if r['area_bin'] == a]) for a in sorted({r['area_bin'] for r in rows})}}

def run(allow, auth):
    """Execute the experiment procedure defined by this module.

    Args:
        allow: Input to the operation; see its use in the implementation.
        auth: Input to the operation; see its use in the implementation."""
    b.need(allow and auth, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    import torch
    b.need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    p = b.frozen()
    pf = b.O / 'PLAN.json'
    plan = b.read(pf)
    prep = b.read(b.O / 'PREP.json')
    original = b.read(b.O / 'SUMMARY.json')
    previous = b.read(d.O / 'SUMMARY.json')
    replay = b.read(d.O / 'REPLAY_CHECK.json')
    b.need(b.sha(pf) == d.EXPECTED_PLAN == prep['plan_sha256'] == original['plan_sha256'] == previous['plan_sha256'], 'PLAN_HASH')
    b.need(b.sha(b.O / 'checkpoint_v66.pth') == d.EXPECTED_CK == original['checkpoint_sha256'] == previous['checkpoint_sha256'], 'ORIGINAL_CHECKPOINT_HASH')
    b.need(replay['status'] == 'PASS' and replay['mismatch_count'] == 0 and (replay['observed_baseline_correct'] == 177), 'REPLAY_REQUIRED')
    b.need(original['authorization_user_attested'], 'PRIOR_AUTH_MISSING')
    b.need(plan['source_plan_sha256'] == b.sha(b.R / 'V65_1_PLAN.json'), 'SOURCE_PLAN_HASH')
    b.need(b.sha(p['annotation_path']) == p['annotation_sha256'] == plan['annotation_sha256'], 'ANN_HASH')
    b.need(previous['overall']['best_dev_threshold']['threshold'] == 0.4 and previous['overall']['best_dev_threshold']['correct'] == 312, 'V66_1_DRIFT')
    oldkeys = {d.key(r) for r in original['records']}
    b.need(len(oldkeys) == 908, 'BASELINE_KEYS')
    b.need(not {r['image_sha256'] for r in plan['cases'] if r['split'] == 'train'} & {r['image_sha256'] for r in plan['cases'] if r['split'] == 'dev'}, 'SPLIT_LEAK')
    entries = []
    nums = np.zeros(b.K, int)
    for r in plan['cases']:
        file = b.O / r['cache']
        b.need(b.sha(file) == r['cache_sha256'], 'CACHE_HASH')
        if r['split'] == 'train':
            with np.load(file, allow_pickle=False) as f:
                b.need(f['x'].shape == (4, b.S, b.S) and f['y'].shape == (len(r['queries']), b.S, b.S), 'CACHE_SHAPE')
                for j, q in enumerate(r['queries']):
                    if q['resized_positive']:
                        c = q['category'] - 27
                        b.need(f['y'][j].any(), 'EMPTY_TRAIN_TARGET')
                        entries.append((file, j, c))
                        nums[c] += 1
    b.need(len(entries) == 2484 and dict(zip(map(str, b.IDS), map(int, nums))) == original['train_counts'], 'TRAIN_COUNTS')
    b.need(not any(((O / f'{a}.pth').exists() for a in ARMS)), 'CHECKPOINT_EXISTS: preserve prior runs; use fresh output_v66_2 directory')
    result = {'status': 'RUNNING', 'plan_sha256': d.EXPECTED_PLAN, 'original_checkpoint_sha256': d.EXPECTED_CK, 'device': torch.cuda.get_device_name(), 'epochs': EPOCHS, 'size': b.S, 'train_queries': len(entries), 'dev_queries': 908, 'thresholds': d.TH, 'arm_configs': {'bce_dice': 'BCE+Dice', 'focal_dice': 'alpha-balanced focal (alpha_fg=.75,gamma=2)+Dice', 'bce_tversky': 'BCE+Tversky (FP=.3,FN=.7)'}, 'v66_1_reference': previous['overall'], 'arms': {}, 'limits': ['Matched reruns use deterministic cuDNN settings and controlled RNG; original checkpoint is historical reference, not exact replay of training', 'All arms train from scratch; identical network, resolution, data, sampler, seed, epochs and optimizer', 'Dev threshold tuning is exploratory; no holdout, no negative queries, GT parent and geometric binding only', 'No latency claim from shared-forward threshold sweep; no PRD acceptance', 'Only one seed; focal and Tversky weight configurations are pilot settings']}
    for arm in ARMS:
        m, ck = train_arm(torch, arm, entries, nums, plan)
        rows = evaluate(torch, m, plan, p, nums, oldkeys)
        b.write(O / f'{arm}_RECORDS.json', rows)
        ss = summarize(rows, plan)
        ss['checkpoint_sha256'] = b.sha(ck)
        result['arms'][arm] = ss
        b.write(O / 'SUMMARY.json', result)
        del m
        torch.cuda.empty_cache()
    result['status'] = 'DIAGNOSTIC_ONLY'
    result['comparison'] = {a: {'fixed_0.4': s['overall']['sweep'][d.TH.index(0.4)], 'fixed_0.5': s['overall']['sweep'][d.TH.index(0.5)], 'best_dev': s['overall']['best_dev_threshold'], 'oracle': s['overall']['oracle_per_query_bbox50']} for a, s in result['arms'].items()}
    b.write(O / 'SUMMARY.json', result)
    print('V66.2_COMPLETE', result['comparison'], flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    d.selftest()
    import torch
    for arm in ARMS:
        z = torch.zeros((2, 16, 16), requires_grad=True)
        y = torch.zeros_like(z)
        y[0, 3, 4] = 1
        y[1, 2:6, 3:7] = 1
        loss = loss_fn(torch, z, y, arm)
        loss.backward()
        b.need(torch.isfinite(loss).item() and torch.isfinite(z.grad).all().item(), 'LOSS_FINITE')
        b.need((z.grad[y.bool()] < 0).all().item() and (z.grad[~y.bool()] > 0).all().item(), 'LOSS_GRADIENT')
        print(arm, float(loss.detach()))
    print('V66.2_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_2_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.relative_to(H))
    with zipfile.ZipFile(dest) as z:
        b.need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'train', 'pack'])
    a.add_argument('--allow-live-gpu', action='store_true')
    a.add_argument('--confirm-data-authorization', action='store_true')
    args = a.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
        elif args.phase == 'train':
            run(args.allow_live_gpu, args.confirm_data_authorization)
        else:
            pack()
    except Exception as e:
        b.write(O / 'BLOCKER.json', {'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
