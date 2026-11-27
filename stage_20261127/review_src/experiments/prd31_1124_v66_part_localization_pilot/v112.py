# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V111 checkpoint continuation, matched A/B, legacy DEV only."""
import argparse, hashlib, json, math, pathlib, shutil, statistics, time, traceback, zipfile
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v112'
DEST = H.parent / 'PRD31_1127_V112_PART_BACKBONE_CONTINUATION_AB_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
EPOCHS = 3
SEED = 20261128
MICRO = 4
ACCUM = 4
DRAWS = 12432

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

def write(p, o):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix, .suffix.
        o: Input to the operation; see its use in the implementation."""
    q = p.with_suffix(p.suffix + '.tmp')
    q.write_text(json.dumps(o, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()))
    q.replace(p)

def fresh():
    """Implement the fresh operation in this experiment."""
    need(not any((p.exists() for p in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')

def verify_sources():
    """Implement the verify sources operation in this experiment.

    Returns:
        `s`. See the branches below for exact values."""
    lock = read(H / 'V112_LOCK.json')
    for n, h in lock.items():
        p = H / n
        need(p.is_file(), 'MISSING:' + n)
        need(sha(p) == h, 'LOCK_DRIFT:' + n)
    s = read(H / 'output_v111/SUMMARY.json')
    need(s['status'] == 'DIAGNOSTIC_ONLY' and s['epochs'] == 3 and (s['baseline_correct'] == 524) and (s['baseline_mismatches'] == 0) and (s['holdout_image_reads'] == 0), 'V111_STATE')
    need(s['arms']['A']['fixed_0.4']['correct'] == 480 and s['arms']['B']['fixed_0.4']['correct'] == 482, 'V111_METRICS')
    return s

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import v111
    need(sha(H / 'v111.py') == read(H / 'V112_LOCK.json')['v111.py'], 'V111_SCRIPT_HASH')
    v111.selftest()
    need(DRAWS // (MICRO * ACCUM) == 777 and DRAWS % (MICRO * ACCUM) == 0, 'STEP_COUNT')
    print('V112_SELFTEST_PASS', flush=True)

def model(torch, v111, b, old, arm, depth, s):
    """Implement the model operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .load.
        v111: Input to the operation; see its use in the implementation. Accesses: .build.
        b: Second operand or bounding-box input, as used below. Accesses: .K.
        old: Input to the operation; see its use in the implementation. Accesses: ['names'].
        arm: Declared comparison arm.
        depth: Input to the operation; see its use in the implementation.
        s: Input to the operation; see its use in the implementation. Accesses: ['draw_plan_sha256'], ['arms'].

    Returns:
        result of m.cuda. See the branches below for exact values."""
    ck = H / 'output_v111' / f'{arm}_epoch3.pth'
    need(sha(ck) == s['arms'][arm]['checkpoint_sha256'], 'CHECKPOINT_HASH')
    state = torch.load(ck, map_location='cpu', weights_only=True)
    need(state['architecture'] == f'resnet{depth}_l1_l3_raw_skip' and state['size'] == 160 and (state['epochs'] == 3) and (state['classes'] == old['names']) and (state['draw_plan_sha256'] == s['draw_plan_sha256']), 'CHECKPOINT_METADATA')
    m = v111.build(torch, b.K, depth)
    m.load_state_dict(state['model'], strict=True)
    return m.cuda()

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    fresh()
    s = verify_sources()
    selftest()
    import v111
    torch, u, b, d, a, v, p, old, entries, nums, state, ref = v111.sources()
    need(len(entries) == 12425, 'TRAIN_COUNT')
    for arm, depth in [('A', 18), ('B', 34)]:
        m = model(torch, v111, b, old, arm, depth, s).train()
        x = torch.rand(MICRO, 4, 160, 160, device='cuda')
        y = torch.zeros(MICRO, 160, 160, device='cuda')
        y[:, 40:60, 40:60] = 1
        loss = a.loss_fn(torch, m(x)[:, 0], y, 'focal_dice')
        need(bool(torch.isfinite(loss).item()), 'LOSS')
        loss.backward()
        torch.cuda.synchronize()
        del m, x, y, loss
        torch.cuda.empty_cache()
    print('V112_PREFLIGHT_PASS', flush=True)

def compare(ref, rows, key, idx):
    """Compare the designated arms under this experiment’s fixed comparison rules.

    Args:
        ref: Input to the operation; see its use in the implementation.
        rows: Input to the operation; see its use in the implementation.
        key: Input to the operation; see its use in the implementation.
        idx: Input to the operation; see its use in the implementation.

    Returns:
        result of sum. See the branches below for exact values."""
    a = {key(r): r['sweep'][idx] for r in ref}
    b = {key(r): r['sweep'][idx] for r in rows}
    need(len(a) == len(b) == 908 and a.keys() == b.keys(), 'DEV_KEYS')
    return sum((a[k]['pred_bbox'] != b[k]['pred_bbox'] or a[k]['success'] != b[k]['success'] for k in a))

def train():
    """Run the declared training procedure and record its results."""
    import numpy as np
    import v111, v83
    fresh()
    s = verify_sources()
    selftest()
    torch, u, b, d, a, v, p, old, entries, nums, state, ref = v111.sources()
    idx = d.TH.index(0.4)
    keys = {d.key(r) for r in ref}
    oldseed = v111.SEED
    try:
        v111.SEED = SEED
        plans = v111.plan(torch, u, entries, nums)
    finally:
        v111.SEED = oldseed
    need(len(plans) == EPOCHS and all((len(q['indices']) == len(q['horizontal_flip']) == DRAWS for q in plans)), 'DRAW_PLAN')
    O.mkdir()
    write(O / 'DRAW_PLAN.json', plans)
    ph = sha(O / 'DRAW_PLAN.json')
    result = {'status': 'RUNNING', 'source_summary_sha256': sha(H / 'output_v111/SUMMARY.json'), 'draw_plan_sha256': ph, 'epochs_added': EPOCHS, 'optimizer_steps_per_epoch': 777, 'holdout_image_reads': 0, 'optimizer_restart': True, 'lr_encoder': 0.0001, 'lr_decoder': 0.001, 'arms': {}, 'limits': ['Weight-only continuation; V111 did not save optimizer state. Both arms restart AdamW with the original learning rates.', 'Fixed final epoch; DEV-only monitoring, no independent holdout and no deployment latency measurement.', 'Single seed; different model sizes and computational cost.']}
    write(O / 'SUMMARY.json', result)
    for arm, dep in [('A', 18), ('B', 34)]:
        a.seed(torch)
        m = model(torch, v111, b, old, arm, dep, s).eval()
        prior = read(H / 'output_v111' / f'{arm}_RECORDS.json')
        rows = a.evaluate(torch, m, old, p, nums, keys)
        mis = compare(prior, rows, d.key, idx)
        write(O / f'{arm}_REPLAY.json', {'mismatches': mis, 'n': len(rows), 'correct': sum((r['sweep'][idx]['success'] for r in rows))})
        need(mis == 0, 'V111_REPLAY_FAIL_' + arm)
        del m
        torch.cuda.empty_cache()
    for arm, dep in [('A', 18), ('B', 34)]:
        a.seed(torch)
        m = model(torch, v111, b, old, arm, dep, s)
        opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 0.0001}, {'params': [q for n, q in m.named_parameters() if not n.startswith('encoder.')], 'lr': 0.001}], weight_decay=0.0001)
        hist = []
        start = time.perf_counter()
        prior = read(H / 'output_v111' / f'{arm}_RECORDS.json')
        for ep, q in enumerate(plans, 4):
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
                    print('V112', arm, ep, (step + MICRO) // (MICRO * ACCUM), '/777', flush=True)
            ck = O / f'{arm}_epoch{ep}.pth'
            torch.save({'model': m.state_dict(), 'architecture': f'resnet{dep}_l1_l3_raw_skip', 'size': 160, 'classes': old['names'], 'draw_plan_sha256': ph, 'epochs': ep, 'parent_sha256': s['arms'][arm]['checkpoint_sha256']}, ck)
            m.eval()
            rr = a.evaluate(torch, m, old, p, nums, keys)
            write(O / f'{arm}_epoch{ep}_RECORDS.json', rr)
            stats = a.summarize(rr, old)['overall']['sweep'][idx]
            hist.append({'epoch': ep, 'mean_loss': statistics.mean(losses), 'losses': losses, 'fixed_0.4': stats, 'vs_v69': v83.metrics(ref, rr, d.key, idx), 'vs_v111': v83.metrics(prior, rr, d.key, idx), 'checkpoint_sha256': sha(ck)})
            write(O / f'{arm}_HISTORY.json', hist)
            print('V112', arm, ep, stats, flush=True)
        torch.cuda.synchronize()
        result['arms'][arm] = {'depth': dep, 'parameters': sum((q.numel() for q in m.parameters())), 'fixed_final_epoch': 6, 'fixed_0.4': hist[-1]['fixed_0.4'], 'vs_v69': hist[-1]['vs_v69'], 'vs_v111': hist[-1]['vs_v111'], 'checkpoint_sha256': hist[-1]['checkpoint_sha256'], 'wall_seconds_including_dev_eval': time.perf_counter() - start}
        write(O / 'SUMMARY.json', result)
        del m, opt, x, y, c, loss
        torch.cuda.empty_cache()
    result['B_vs_A'] = v83.metrics(read(O / 'A_epoch6_RECORDS.json'), read(O / 'B_epoch6_RECORDS.json'), d.key, idx)
    result['status'] = 'DIAGNOSTIC_ONLY'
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
# Original L48: Independent, matched continuation draws; no repeated RNG stream from V111.
# Original L55: Check both parent checkpoints reproduce historical results before training either arm.
