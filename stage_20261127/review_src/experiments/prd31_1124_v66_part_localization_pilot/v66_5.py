# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V66.5: warm-start diagnostic, frozen V66 data, independent output."""
import argparse, math, random, statistics, traceback, zipfile
import numpy as np
import v66 as b
import v66_1 as d
import v66_2 as a
import v66_4 as v
H = b.H
O = H / 'output_v66_5'
O.mkdir(exist_ok=True)
REF = '01aab7e13dff87fab47573dea8de772e156291f1e84f260a25632081896cdc4c'
FIXED = 0.4
EXTRA = 5
CHECKS = (2, 5)

def run(args):
    """Execute the experiment procedure defined by this module.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization."""
    b.need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    import torch
    b.need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    b.need(not any(O.glob('*.pth')), 'CHECKPOINT_EXISTS: preserve previous outputs')
    b.S = 160
    p = b.frozen()
    pf = b.O / 'PLAN.json'
    plan = b.read(pf)
    old = b.read(b.O / 'SUMMARY.json')
    prev = b.read(v.O / 'SUMMARY.json')
    ckfile = v.O / 'imagenet_init.pth'
    b.need(b.sha(pf) == d.EXPECTED_PLAN == old['plan_sha256'] == prev['plan_sha256'], 'PLAN_HASH')
    b.need(old['authorization_user_attested'] and prev['status'] == 'DIAGNOSTIC_ONLY' and (prev['latency_replay_status'] == 'PASS'), 'REFERENCE_STATE')
    b.need(b.sha(ckfile) == REF == prev['arms']['imagenet_init']['checkpoint_sha256'], 'REFERENCE_CK')
    b.need(prev['arms']['imagenet_init']['fixed_0.4']['correct'] == 386, 'REFERENCE_METRICS')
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
    ck = torch.load(ckfile, map_location='cpu', weights_only=True)
    b.need(ck['architecture'] == 'resnet18_l1_l3_raw_skip' and ck['arm'] == 'imagenet_init' and (ck['plan_sha256'] == d.EXPECTED_PLAN) and (ck['size'] == 160) and (ck['classes'] == plan['names']) and (ck['train_counts'] == nums.tolist()) and (ck['epochs'] == 5), 'CK_METADATA')
    a.seed(torch)
    m = v.build(torch)
    m.load_state_dict(ck['model'], strict=True)
    m = m.cuda().eval()
    rows = a.evaluate(torch, m, plan, p, nums, keys)
    refs = b.read(v.O / 'imagenet_init_RECORDS.json')
    idx = d.TH.index(FIXED)
    bykey = {d.key(x): x['sweep'][idx] for x in refs}
    b.need(len(bykey) == 908 and set(bykey) == keys, 'REPLAY_KEYS')
    mismatches = sum((r['sweep'][idx]['pred_bbox'] != bykey[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success'] != bykey[d.key(r)]['success'] for r in rows))
    replay = a.summarize(rows, plan)
    fixed = replay['overall']['sweep'][idx]
    b.write(O / 'REPLAY_CHECK.json', {'status': 'PASS' if mismatches == 0 and fixed['correct'] == 386 else 'FAIL', 'mismatches': mismatches, 'observed_correct': fixed['correct'], 'expected_correct': 386})
    b.need(mismatches == 0 and fixed['correct'] == 386, 'REPLAY_MISMATCH')
    result = {'status': 'RUNNING', 'plan_sha256': d.EXPECTED_PLAN, 'reference_checkpoint_sha256': REF, 'device': torch.cuda.get_device_name(), 'train_queries': len(entries), 'dev_queries': len(keys), 'size': 160, 'extra_epochs': EXTRA, 'fixed_threshold': FIXED, 'baseline': replay, 'checkpoints': {}, 'limits': ['Warm start with new AdamW state; not exact continuation of optimizer', 'Same fixed Dev positive queries and inferred GT parent; no independent holdout or negatives', 'One seed, Dev comparisons diagnostic only', 'Latency excludes upstream parent generation and language parsing']}
    b.write(O / 'SUMMARY.json', result)
    seed = b.SEED + 5
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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
    sampler = torch.utils.data.WeightedRandomSampler([1 / math.sqrt(nums[c]) for _, _, c in entries], num_samples=len(entries), replacement=True, generator=torch.Generator().manual_seed(seed))
    loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 0.0001}, {'params': [q for n, q in m.named_parameters() if not n.startswith('encoder.')], 'lr': 0.001}], weight_decay=0.0001)
    hist = []
    anns = {int(x['id']): x for x in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    for ep in range(1, EXTRA + 1):
        m.train()
        losses = []
        for x, y, c in loader:
            x = x.cuda().float() / 255.0
            y = y.cuda().float()
            c = c.cuda()
            logits = m(x)[torch.arange(len(x), device='cuda'), c]
            loss = a.loss_fn(torch, logits, y, 'focal_dice')
            b.need(torch.isfinite(loss).item(), 'NONFINITE')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        hist.append({'additional_epoch': ep, 'total_epochs': 5 + ep, 'steps': len(losses), 'mean_loss': statistics.mean(losses), 'losses': losses})
        b.write(O / 'LOSSES.json', hist)
        print('V66.5 additional epoch', ep, 'loss', hist[-1]['mean_loss'], flush=True)
        if ep in CHECKS:
            tag = f'epoch_{5 + ep}'
            m.eval()
            out = O / f'{tag}.pth'
            torch.save({**ck, 'model': m.state_dict(), 'epochs': 5 + ep, 'warm_start_sha256': REF, 'optimizer_reset': True, 'sampler_seed': seed}, out)
            rows = a.evaluate(torch, m, plan, p, nums, keys)
            b.write(O / f'{tag}_RECORDS.json', rows)
            ss = a.summarize(rows, plan)
            ss['fixed_0.4'] = ss['overall']['sweep'][idx]
            ss['checkpoint_sha256'] = b.sha(out)
            original = v.O
            try:
                v.O = O
                ss['latency'] = v.timing(torch, m, plan, p, nums, anns, imgs, tag, rows)
            finally:
                v.O = original
            result['checkpoints'][tag] = ss
            b.write(O / 'SUMMARY.json', result)
            print(tag, ss['fixed_0.4'], flush=True)
    result['status'] = 'DIAGNOSTIC_ONLY'
    result['latency_replay_status'] = 'PASS' if all((x['latency']['prediction_mismatches'] == 0 for x in result['checkpoints'].values())) else 'MISMATCH_REVIEW_REQUIRED'
    b.write(O / 'SUMMARY.json', result)
    print('V66.5_COMPLETE', flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    v.selftest()
    torch.set_num_threads(2)
    a.seed(torch)
    m = v.build(torch)
    n = v.build(torch)
    n.load_state_dict(m.state_dict(), strict=True)
    m.eval()
    n.eval()
    x = torch.rand(2, 4, 160, 160)
    with torch.no_grad():
        b.need(torch.equal(m(x), n(x)), 'WARM_START_REPLAY')
    m.train()
    opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 0.0001}, {'params': [q for k, q in m.named_parameters() if not k.startswith('encoder.')], 'lr': 0.001}], weight_decay=0.0001)
    y = torch.zeros(2, 160, 160)
    y[:, 23:28, 32:38] = 1
    old = m.out.weight.detach().clone()
    loss = a.loss_fn(torch, m(x)[:, 0], y, 'focal_dice')
    opt.zero_grad()
    loss.backward()
    opt.step()
    b.need(torch.isfinite(loss).item() and (not torch.equal(old, m.out.weight)), 'WARM_START_UPDATE')
    print('V66.5_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_5_RESULTS.zip'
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
# Original L53: New deterministic sample stream for warm start; do not repeat original five epochs.
