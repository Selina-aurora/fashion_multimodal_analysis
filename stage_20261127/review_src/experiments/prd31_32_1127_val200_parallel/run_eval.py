# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen VAL200 diagnostics. No training or tuning. All per-target artifacts stay local."""
import argparse, collections as C, csv, hashlib, io, json, math, random, statistics, sys, time, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
PAIR = {'E0116': 'E0049', 'E0142': 'E0139'}
LIMIT = 'Historical holdout manifest role confirmed; complete training/product-level provenance remains pending unless independently attested. Not final acceptance.'

def need(x, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(m)

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def dump(p, x):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix.
        x: Input to the operation; see its use in the implementation."""
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    t.replace(p)

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf-8-sig'))

def table(p, rr):
    """Write a CSV table using the current record schema.

    Args:
        p: Local path or input record, as used below. Accesses: .open.
        rr: Evaluation or output records. Accesses: [0]."""
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: [2], [0], [3], [1].
        b: Second operand or bounding-box input, as used below. Accesses: [2], [0], [3], [1].

    Returns:
        computed result. See the branches below for exact values."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / union if union else 0.0

def match(gt, pr):
    """Implement the match operation in this experiment.

    Args:
        gt: Input to the operation; see its use in the implementation.
        pr: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    # Match by geometric overlap first; category correctness is measured separately.
    pairs = sorted(((iou(g['bbox'], p['bbox']), i, j) for i, g in enumerate(gt) for j, p in enumerate(pr)), key=lambda x: (-x[0], x[1], x[2]))
    done = {}
    used = set()
    for score, i, j in pairs:
        # A fixed 0.5 IoU gate prevents low-overlap proposals from counting as matches.
        if score < 0.5:
            break
        if i not in done and j not in used:
            done[i] = (j, score)
            used.add(j)
    return (done, used)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    g = [{'bbox': [0, 0, 10, 10]}, {'bbox': [0, 0, 10, 10]}]
    p = [{'bbox': [0, 0, 10, 10]}]
    m, u = match(g, p)
    need(len(m) == len(u) == 1 and m[0] == (0, 1.0), 'MATCH')
    need(iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0, 'IOU')
    print('SELFTEST_PASS', flush=True)

def setup(a):
    """Assemble the local inputs and dependencies required by this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace.

    Returns:
        4-element tuple. See the branches below for exact values."""
    root = a.workspace / 'PRD32_1127_V142_INDEPENDENT_EVAL'
    gate = a.workspace / 'PRD31_32_1127_VAL200_GT_GATE'
    prep = a.workspace / 'PRD31_32_1127_VAL200_REVIEW_PREP'
    sys.path[:0] = [str(root), str(gate)]
    import v142 as v
    out = root / 'output'
    r = v.verified(argparse.Namespace(out=out))
    refs = v.locked_reference(argparse.Namespace(out=out))
    # Keep the fixed evaluation scope; changing the denominator invalidates comparisons.
    need(len(r) == 200 and len(refs) == 611, 'SCOPE')
    need(sum((1 + sum((x[f + '_reference'].strip().upper() != 'NA' for f in v.F[1:])) for x in refs.values())) == 2345, 'FIELD_SCOPE')
    su = read(gate / 'output/SUMMARY.json')
    need(su['reference_lock_sha256'] == sha((out / 'LOCAL_ONLY_REFERENCE_LOCK.json').read_bytes()), 'LOCK_DRIFT')
    ps = read(prep / 'output/SUMMARY.json')
    need(len(ps['provenance_sources']) == 1 and ps['provenance_sources'][0]['role'] == 'KNOWN_V67_HOLDOUT_LIST_MATCH_NOT_EVIDENCE_OF_TRAINING' and (ps['provenance_sources'][0]['hits'] == 200), 'PROVENANCE_DRIFT')
    return (v, r, refs, root)

def pack(a, out, name, su):
    """Package the designated experiment outputs for local review or transfer.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace.
        out: Input to the operation; see its use in the implementation.
        name: Input to the operation; see its use in the implementation.
        su: Input to the operation; see its use in the implementation."""
    dump(out / 'SUMMARY.json', su)
    dest = a.workspace / '00_PRD_LATEST/by_name' / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    need(not dest.exists(), 'PRESERVE_RESULT:' + str(dest))
    tmp = dest.with_suffix('.tmp')
    need(not tmp.exists(), 'PRESERVE_TMP')
    with zipfile.ZipFile(tmp, 'x', zipfile.ZIP_DEFLATED) as z:
        z.write(out / 'SUMMARY.json', 'SUMMARY.json')
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'CRC')
    tmp.replace(dest)
    print(json.dumps(su, ensure_ascii=False), flush=True)
    print('RESULT', dest, flush=True)

def common(a):
    """Implement the common operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .confirm_holdout_unexposed.

    Returns:
        mapping. See the branches below for exact values."""
    return {'provenance': 'MANUALLY_ATTESTED_NO_KNOWN_EXPOSURE' if a.confirm_holdout_unexposed else 'PENDING_FULL_PROVENANCE_DIAGNOSTIC', 'limitations': [LIMIT, 'Timing measured with current resource contention, not formal latency acceptance.'], 'production_allowed': False}

def seg(a, v, r, refs, root):
    """Implement the seg operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace, .device, .threads.
        v: Input to the operation; see its use in the implementation. Accesses: .checked, .ANN, .CATS, .MAP.
        r: Input to the operation; see its use in the implementation.
        refs: Input to the operation; see its use in the implementation.
        root: Input to the operation; see its use in the implementation."""
    import numpy as np, torch
    from PIL import Image
    import gt_gate as g
    try:
        import pycocotools.mask
        raster = 'COCO'
    except ImportError:
        raster = 'GT_GATE_FALLBACK_DIAGNOSTIC'
    src = a.workspace / 'PRD32_1127_V125_INSTANCE_MASK_AB'
    sys.path.insert(0, str(src))
    import v125 as old
    device = torch.device(a.device)
    need(device.type in ('cpu', 'cuda'), 'DEVICE')
    need(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA_UNAVAILABLE')
    if device.type == 'cuda':
        need(torch.cuda.mem_get_info()[0] >= 4 * 1024 ** 3, 'GPU_FREE_LT_4GIB; use CPU')
    else:
        torch.set_num_threads(a.threads)
    model = old.make_model(device)
    ann = v.checked(a.workspace / 'fashion_data/raw/fashionpedia/annotations/instances_attributes_train2020.json', v.ANN)
    ids = {str(x['image_id']) for x in r}
    index = {(str(x['image_id']), str(x['id'])): x for x in ann['annotations'] if str(x['image_id']) in ids}
    del ann
    out = H / 'seg'
    need(not out.exists(), 'PRESERVE_SEG_OUTPUT')
    out.mkdir()
    (out / 'masks').mkdir()
    ledger = []
    preds = []
    times = []
    n_pred = 0
    n_unmatched = 0
    with zipfile.ZipFile(a.workspace / 'fashion_data/raw/fashionpedia/train2020.zip') as z, torch.inference_mode():
        for n, row in enumerate(r, 1):
            raw = z.read(row['member'])
            need(sha(raw) == row['image_sha256'], 'IMAGE_DRIFT')
            im = Image.open(io.BytesIO(raw)).convert('RGB')
            need(list(im.size) == row['size'], 'SIZE_DRIFT')
            W, HH = im.size
            t = time.perf_counter()
            x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).to(device)
            p = model([x])[0]
            boxes = p['boxes'].detach().cpu().numpy()
            scores = p['scores'].detach().cpu().numpy()
            labels = p['labels'].detach().cpu().numpy()
            masks = p['masks'].detach().cpu().numpy()
            ms = (time.perf_counter() - t) * 1000
            times.append(ms)
            pr = []
            pm = []
            for b, s, l, m in zip(boxes, scores, labels, masks):
                # Use the historical detector confidence threshold without VAL200 tuning.
                if float(s) < 0.4:
                    continue
                need(1 <= int(l) <= len(v.CATS), 'CLASS_MAP')
                pr.append({'bbox': b.tolist(), 'score': float(s), 'category': v.CATS[int(l) - 1]})
                pm.append(m[0] >= 0.5)
            del p, x, masks
            group = row['review_image_id']
            path = out / 'masks' / (group + '.npz')
            packed = np.stack([np.packbits(m.reshape(-1)) for m in pm]) if pm else np.empty((0, (W * HH + 7) // 8), dtype=np.uint8)
            np.savez_compressed(path, packed=packed, size=np.array([W, HH]))
            preds.append({'image_group': group, 'image_sha256': row['image_sha256'], 'predictions': pr, 'mask_file': str(path.relative_to(out)), 'mask_sha256': sha(path.read_bytes()), 'ms': ms})
            gt = row['targets']
            mm, used = match(gt, pr)
            n_pred += len(pr)
            n_unmatched += len(pr) - len(used)
            for i, gtr in enumerate(gt):
                q = index[str(row['image_id']), gtr['annotation_id']]
                need(v.MAP[int(q['category_id'])] == gtr['category'], 'GT_CATEGORY_DRIFT')
                gm = g.decode(q['segmentation'], W, HH)
                j, bi = mm.get(i, (None, 0.0))
                mi = 0.0
                correct = False
                # Unmatched reference instances retain zero overlap and incorrect category.
                if j is not None:
                    union = np.count_nonzero(gm | pm[j])
                    mi = float(np.count_nonzero(gm & pm[j]) / union) if union else 0.0
                    correct = pr[j]['category'] == gtr['category']
                ledger.append({'target': gtr['target_id'], 'image_group': group, 'category': gtr['category'], 'matched': j is not None, 'pred_index': j, 'box_iou': bi, 'mask_iou': mi, 'category_correct': correct, 'iscrowd': bool(q.get('iscrowd', 0))})
            dump(out / 'LOCAL_ONLY_PREDICTIONS.json', preds)
            table(out / 'LOCAL_ONLY_SEG_LEDGER.csv', ledger)
            print('SEG', n, '/200', len(pr), 'matched', len(mm), 'ms', round(ms, 1), flush=True)
    need(len(ledger) == 611, 'LEDGER_SCOPE')

    def stat(rr):
        """Compute per-field accuracy, coverage and target gaps for each evaluation arm.

        Args:
            rr: Evaluation or output records.

        Returns:
            mapping. See the branches below for exact values."""
        n = len(rr)
        m = sum((x['matched'] for x in rr))
        return {'n': n, 'matched_box50': m, 'box50_recall': m / n, 'class_correct': sum((x['category_correct'] for x in rr)), 'end_to_end_category_recall': sum((x['category_correct'] for x in rr)) / n, 'mean_mask_iou_all': statistics.mean((x['mask_iou'] for x in rr)), 'mean_mask_iou_matched': statistics.mean((x['mask_iou'] for x in rr if x['matched'])) if m else None, 'mask_iou_ge_50': sum((x['mask_iou'] >= 0.5 for x in rr)) / n, 'mask_iou_ge_85': sum((x['mask_iou'] >= 0.85 for x in rr)) / n}
    su = {**common(a), 'status': 'SEG_DIAGNOSTIC_COMPLETE', 'images': len(r), 'model': 'V5 epoch15 (historically verified checkpoint)', 'device': str(device), 'rasterizer': raster, 'policy': {'score_min': 0.4, 'mask_threshold': 0.5, 'match': 'class-agnostic greedy box IoU >= .5, 1:1; unmatched GT=0'}, 'overall': stat(ledger), 'by_category': {c: stat([x for x in ledger if x['category'] == c]) for c in sorted({x['category'] for x in ledger})}, 'predictions': n_pred, 'unmatched_predictions': n_unmatched, 'crowd_targets': sum((x['iscrowd'] for x in ledger)), 'mean_ms': statistics.mean(times), 'p95_ms': sorted(times)[math.ceil(0.95 * len(times)) - 1]}
    su['limitations'] += ['Box matching and score threshold are frozen diagnostic settings, not verified PRD metric contract. Unmatched predictions are not automatically false positives because mapped GT may omit classes/instances. V5 is not asserted to be the latest production candidate.']
    pack(a, out, 'PRD31_1127_VAL200_SEG_RESULTS.zip', su)

def tags(a, v, r, refs, root):
    """Implement the tags operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .confirm_local_model, .workspace, .timeout.
        v: Input to the operation; see its use in the implementation. Accesses: .LIMITS, .api, .summarize, .views, .infer.
        r: Input to the operation; see its use in the implementation.
        refs: Input to the operation; see its use in the implementation.
        root: Input to the operation; see its use in the implementation."""
    from PIL import Image
    need(a.confirm_local_model, 'CONFIRM_LOCAL_MODEL_REQUIRED')
    out = H / 'tags'
    need(not out.exists(), 'PRESERVE_TAGS_OUTPUT')
    model = v.api.model_id()
    out.mkdir()
    runs = []
    sc = []
    blind = []
    keys = {}
    rng = random.Random(20261127)
    k = 0
    with zipfile.ZipFile(a.workspace / 'fashion_data/raw/fashionpedia/train2020.zip') as z:
        for row in r:
            raw = z.read(row['member'])
            need(sha(raw) == row['image_sha256'], 'IMAGE_DRIFT')
            im = Image.open(io.BytesIO(raw)).convert('RGB')
            need(list(im.size) == row['size'], 'SIZE_DRIFT')
            for t in row['targets']:
                tid = t['target_id']
                views = v.views(im, t['bbox'])
                x = {'target': tid, 'image_id': row['review_image_id'], 'category': t['category']}
                for arm in 'AB' if k % 2 == 0 else 'BA':
                    x[arm] = v.infer(model, views[arm], a.timeout)
                runs.append(x)
                sc.append(dict(target=tid, image_id=PAIR.get(x['image_id'], x['image_id']), category=t['category'], field='category', **{arm: int((x[arm]['parsed'] or {}).get('category') == t['category']) for arm in 'AB'}))
                order = list('AB')
                rng.shuffle(order)
                keys[tid] = dict(zip('XY', order))
                b = dict(target=tid, image_file=tid + '.jpg', reference_category=t['category'])
                for q, arm in keys[tid].items():
                    p = x[arm]['parsed'] or {}
                    b[q + '_prediction'] = json.dumps({f: p.get(f) for f in v.F}, ensure_ascii=False)
                    b.update({q + '_' + f + '_score': '' for f in v.F[1:]})
                b.update({f + '_reference': refs[tid][f + '_reference'] for f in v.F[1:]})
                b['notes'] = ''
                blind.append(b)
                k += 1
                dump(out / 'LOCAL_ONLY_RUNS.json', runs)
                print('TAGS', k, '/611', [(arm, x[arm]['error']) for arm in 'AB'], flush=True)
    need(k == 611 and v.api.model_id() == model, 'SCOPE_OR_MODEL_DRIFT')
    table(out / 'LOCAL_ONLY_BLIND_REVIEW.csv', blind)
    dump(out / 'LOCAL_ONLY_ARM_KEY.json', keys)
    dump(out / 'LOCAL_ONLY_CATEGORY_ROWS.json', sc)
    su = {**common(a), 'status': 'BLIND_SEMANTIC_REVIEW_REQUIRED', 'model': model, 'targets': k, 'images': len(r), 'model_calls': 2 * k, 'valid_json': {arm: sum((x[arm]['parsed'] is not None for x in runs)) for arm in 'AB'}, 'category_proxy': v.summarize(sc), 'semantic_scores': None, 'timing': {arm: {'mean_http_ms': statistics.mean((x[arm]['http_ms'] for x in runs)), 'p95_http_ms': sorted((x[arm]['http_ms'] for x in runs))[math.ceil(0.95 * k) - 1]} for arm in 'AB'}}
    su['limitations'] += v.LIMITS
    pack(a, out, 'PRD32_1127_VAL200_TAGS_AB_RESULTS.zip', su)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'seg', 'tags'])
    p.add_argument('--workspace', type=Path, default=Path('/workspace'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--timeout', type=float, default=90)
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--confirm-holdout-unexposed', action='store_true')
    a = p.parse_args()
    selftest()
    if a.phase == 'selftest':
        return
    need(a.confirm_data_authorization, 'AUTH_REQUIRED')
    v, r, refs, root = setup(a)
    {'seg': seg, 'tags': tags}[a.phase](a, v, r, refs, root)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L21: class-agnostic, descending box IoU, 1:1. Fixed diagnostic IoU threshold .5.
