# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""ResNet34 weight continuation from V112 epoch6; fixed epoch9, DEV only."""
import argparse, pathlib, json, hashlib, shutil, zipfile, statistics, time, traceback
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v113'
DEST = H.parent / 'PRD31_1127_V113_RESNET34_CONTINUATION_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
EPOCHS = 3
MICRO = 4
ACCUM = 4
DRAWS = 12432
SEED = 20261129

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
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()))
    tmp.replace(p)

def fresh():
    """Implement the fresh operation in this experiment."""
    need(not any((p.exists() for p in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        `s`. See the branches below for exact values."""
    for n, h in read(H / 'V113_LOCK.json').items():
        p = H / n
        need(p.is_file(), 'MISSING:' + n)
        need(sha(p) == h, 'LOCK_DRIFT:' + n)
    s = read(H / 'output_v112/SUMMARY.json')
    b = s['arms']['B']
    need(s['status'] == 'DIAGNOSTIC_ONLY' and s['holdout_image_reads'] == 0 and (b['depth'] == 34) and (b['fixed_final_epoch'] == 6) and (b['fixed_0.4']['correct'] == 511), 'V112_STATE')
    return s

def compare(prior, rows, key, idx):
    """Compare the designated arms under this experiment’s fixed comparison rules.

    Args:
        prior: Input to the operation; see its use in the implementation.
        rows: Input to the operation; see its use in the implementation.
        key: Input to the operation; see its use in the implementation.
        idx: Input to the operation; see its use in the implementation.

    Returns:
        result of sum. See the branches below for exact values."""
    p = {key(r): r['sweep'][idx] for r in prior}
    q = {key(r): r['sweep'][idx] for r in rows}
    need(len(p) == len(q) == len(prior) == len(rows) == 908 and p.keys() == q.keys(), 'DEV_KEYS')
    return sum((p[k]['pred_bbox'] != q[k]['pred_bbox'] or p[k]['success'] != q[k]['success'] for k in p))

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    need(DRAWS // (MICRO * ACCUM) == 777 and DRAWS % (MICRO * ACCUM) == 0, 'STEPS')
    rr = [{'id': i, 'sweep': [{'pred_bbox': [0, 0, 1, 1], 'success': True}]} for i in range(908)]
    need(compare(rr, rr, lambda r: r['id'], 0) == 0, 'COMPARE')
    rr2 = [dict(r) for r in rr]
    rr2[0] = {'id': 0, 'sweep': [{'pred_bbox': None, 'success': False}]}
    need(compare(rr, rr2, lambda r: r['id'], 0) == 1, 'COMPARE_DRIFT')
    print('V113_SELFTEST_PASS', flush=True)

def model(torch, v111, b, old, s):
    """Implement the model operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .load.
        v111: Input to the operation; see its use in the implementation. Accesses: .build.
        b: Second operand or bounding-box input, as used below. Accesses: .K.
        old: Input to the operation; see its use in the implementation. Accesses: ['names'].
        s: Input to the operation; see its use in the implementation. Accesses: ['draw_plan_sha256'], ['arms'].

    Returns:
        result of m.cuda. See the branches below for exact values."""
    ck = H / 'output_v112/B_epoch6.pth'
    need(sha(ck) == s['arms']['B']['checkpoint_sha256'], 'CHECKPOINT_HASH')
    st = torch.load(ck, map_location='cpu', weights_only=True)
    need(st['architecture'] == 'resnet34_l1_l3_raw_skip' and st['size'] == 160 and (st['epochs'] == 6) and (st['classes'] == old['names']) and (st['draw_plan_sha256'] == s['draw_plan_sha256']), 'CHECKPOINT_METADATA')
    m = v111.build(torch, b.K, 34)
    m.load_state_dict(st['model'], strict=True)
    return m.cuda()

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    fresh()
    selftest()
    s = verify()
    import v111
    torch, u, b, d, a, v, p, old, entries, nums, state, ref = v111.sources()
    need(shutil.disk_usage(H).free >= 2 * 2 ** 30, 'DISK_FREE_LT_2GIB')
    m = model(torch, v111, b, old, s).train()
    x = torch.rand(MICRO, 4, 160, 160, device='cuda')
    y = torch.zeros(MICRO, 160, 160, device='cuda')
    y[:, 40:60, 40:60] = 1
    loss = a.loss_fn(torch, m(x)[:, 0], y, 'focal_dice')
    need(bool(torch.isfinite(loss).item()), 'LOSS')
    loss.backward()
    torch.cuda.synchronize()
    print('V113_PREFLIGHT_PASS', flush=True)

def train():
    """Run the declared training procedure and record its results."""
    import numpy as np
    import v111, v83
    fresh()
    selftest()
    s = verify()
    torch, u, b, d, a, v, p, old, entries, nums, state, ref = v111.sources()
    need(shutil.disk_usage(H).free >= 2 * 2 ** 30, 'DISK_FREE_LT_2GIB')
    idx = d.TH.index(0.4)
    keys = {d.key(r) for r in ref}
    prior = read(H / 'output_v112/B_epoch6_RECORDS.json')
    oldseed = v111.SEED
    try:
        v111.SEED = SEED
        plans = v111.plan(torch, u, entries, nums)
    finally:
        v111.SEED = oldseed
    need(len(plans) == EPOCHS and all((len(q['indices']) == len(q['horizontal_flip']) == DRAWS and all((0 <= i < len(entries) for i in q['indices'])) for q in plans)), 'DRAW_PLAN')
    O.mkdir()
    write(O / 'DRAW_PLAN.json', plans)
    ph = sha(O / 'DRAW_PLAN.json')
    result = {'status': 'RUNNING', 'source_summary_sha256': sha(H / 'output_v112/SUMMARY.json'), 'draw_plan_sha256': ph, 'epochs_added': 3, 'fixed_final_epoch': 9, 'optimizer_steps_per_epoch': 777, 'optimizer_restart': True, 'lr_encoder': 0.0001, 'lr_decoder': 0.001, 'holdout_image_reads': 0, 'limits': ['Single-arm exploratory continuation selected after DEV results; no fresh matched ResNet18 control.', 'Weight-only continuation at epoch6; AdamW restarted. New optimizer state saved per epoch, but no mid-epoch resume implementation.', 'DEV positive queries with GT parent; no independent holdout or deployment latency.']}
    write(O / 'SUMMARY.json', result)
    a.seed(torch)
    m = model(torch, v111, b, old, s).eval()
    rows = a.evaluate(torch, m, old, p, nums, keys)
    mis = compare(prior, rows, d.key, idx)
    write(O / 'REPLAY.json', {'mismatches': mis, 'n': len(rows), 'correct': sum((r['sweep'][idx]['success'] for r in rows))})
    need(mis == 0, 'V112_REPLAY_FAIL')
    opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 0.0001}, {'params': [q for n, q in m.named_parameters() if not n.startswith('encoder.')], 'lr': 0.001}], weight_decay=0.0001)
    hist = []
    start = time.perf_counter()
    for ep, q in enumerate(plans, 7):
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
                print('V113 B', ep, (step + MICRO) // (MICRO * ACCUM), '/777', flush=True)
        ck = O / f'B_epoch{ep}.pth'
        tmp = ck.with_suffix('.pth.tmp')
        torch.save({'model': m.state_dict(), 'optimizer': opt.state_dict(), 'architecture': 'resnet34_l1_l3_raw_skip', 'size': 160, 'classes': old['names'], 'draw_plan_sha256': ph, 'epochs': ep, 'parent_sha256': s['arms']['B']['checkpoint_sha256'], 'torch_rng_state': torch.get_rng_state(), 'cuda_rng_states': torch.cuda.get_rng_state_all()}, tmp)
        tmp.replace(ck)
        m.eval()
        rr = a.evaluate(torch, m, old, p, nums, keys)
        write(O / f'B_epoch{ep}_RECORDS.json', rr)
        stats = a.summarize(rr, old)['overall']['sweep'][idx]
        hist.append({'epoch': ep, 'mean_loss': statistics.mean(losses), 'losses': losses, 'fixed_0.4': stats, 'vs_v69': v83.metrics(ref, rr, d.key, idx), 'vs_v112': v83.metrics(prior, rr, d.key, idx), 'checkpoint_sha256': sha(ck)})
        write(O / 'B_HISTORY.json', hist)
        print('V113 B', ep, stats, flush=True)
    result.update({'status': 'DIAGNOSTIC_ONLY', 'fixed_0.4': hist[-1]['fixed_0.4'], 'vs_v69': hist[-1]['vs_v69'], 'vs_v112': hist[-1]['vs_v112'], 'checkpoint_sha256': hist[-1]['checkpoint_sha256'], 'wall_seconds_including_dev_eval': time.perf_counter() - start})
    write(O / 'SUMMARY.json', result)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    need(O.is_dir() and (not DEST.exists()) and (not LATEST.exists()), 'PACK_PATH')
    with zipfile.ZipFile(DEST, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(O.glob('*.json')):
            z.write(p, p.name)
    with zipfile.ZipFile(DEST) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('rb') as f, LATEST.open('xb') as g:
        shutil.copyfileobj(f, g)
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
