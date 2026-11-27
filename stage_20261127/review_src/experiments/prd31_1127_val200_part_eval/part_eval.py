# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""VAL200 positive-part localization diagnostic with reviewed parent assignments."""
from common import *
from frozen_network import build
CK = '6583afe719c301c556930255c02f196c92ee42f46d0935638887baa4146ec4e9'
TH = 0.4

def review(a, ix):
    """Implement the review operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace, .review, .confirm_review.
        ix: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    src = a.workspace / 'PRD31_32_1127_VAL200_REVIEW_PREP/output/LOCAL_ONLY_PART_REVIEW.csv'
    old = unique(rows(src), lambda x: (x['image_group'], x['part_annotation_id']))
    p = a.review or H / 'PART_REVIEW_DRAFT.csv'
    rr = unique(rows(p), lambda x: (x['image_group'], x['part_annotation_id']))
    need(len(old) == len(rr) == 674 and set(old) == set(rr), 'PART_SCOPE')
    need(not a.confirm_review or a.review, 'FINAL_REVIEW_FILE_REQUIRED')
    groups = C.defaultdict(list)
    cnt = C.Counter()
    for k, x in rr.items():
        e = old[k]
        need(all((x.get(f) == s for f, s in e.items() if f not in ('review_status', 'confirmed_target', 'review_note'))), 'IMMUTABLE_PART_DRIFT:' + str(k))
        st = x['review_status'].strip().upper()
        t = x['confirmed_target'].strip()
        cnt[st] += 1
        need(st in ('CONFIRMED', 'EXCLUDED', 'UNCERTAIN', 'UNREVIEWED'), 'INVALID_STATUS')
        if st == 'UNREVIEWED':
            need(not a.confirm_review and (not t) and (e['geometry_status'] == 'GEOMETRY_CANDIDATE'), 'UNREVIEWED_NOT_ALLOWED')
            t = e['candidate_target']
        elif st in ('EXCLUDED', 'UNCERTAIN'):
            need(not t and x['review_note'].strip(), 'EXCLUSION_REASON')
            continue
        need(t in e['allowed_parent_ids'].split(';') and t in ix and (ix[t][0]['review_image_id'] == x['image_group']), 'INVALID_PARENT')
        groups[t, x['part_name']].append((x, st))
    need(groups, 'NO_QUERIES')
    return (groups, cnt, sha(p))

def predict(torch, m, im, parent, device):
    """Obtain a prediction using the supplied inputs and configured model or rules.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .inference_mode, .from_numpy.
        m: Failure message or metric input, as used below.
        im: Image input.
        parent: Input to the operation; see its use in the implementation. Accesses: .any.
        device: Selected runtime device.

    Returns:
        3-element tuple. See the branches below for exact values."""
    if parent is None or not parent.any():
        return (None, None, None)
    box = crop_box(parent)
    t = time.perf_counter()
    x = torch.from_numpy(tensor_input(im, parent, box)).to(device).float()[None] / 255.0
    with torch.inference_mode():
        p = m(x)[0].sigmoid().cpu().numpy()
    need(p.shape == (19, 160, 160) and np.isfinite(p).all(), 'PROB_SHAPE')
    return (p, box, (time.perf_counter() - t) * 1000)

def measure(prob, box, c, gt, supported):
    """Measure the localization result using this module’s evaluation rules.

    Args:
        prob: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.
        c: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation. Accesses: .sum.
        supported: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    gbox = bbox(gt)
    need(gbox is not None, 'EMPTY_GT')
    if prob is None or not supported:
        return {'covered': False, 'bbox_iou': 0.0, 'mask_iou': 0.0, 'correct': False, 'pred_bbox': None}
    x, y, X, Y = box
    m = resize_mask(prob[c] >= TH, (X - x, Y - y))
    b = bbox(m)
    pb = None if b is None else [b[0] + x, b[1] + y, b[2] + x, b[3] + y]
    inter = int(np.count_nonzero(m & gt[y:Y, x:X]))
    union = int(m.sum()) + int(gt.sum()) - inter
    bi = box_iou(pb, gbox)
    return {'covered': pb is not None, 'bbox_iou': bi, 'mask_iou': inter / max(1, union), 'correct': bi >= 0.5, 'pred_bbox': pb}

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    gt = np.zeros((20, 20), bool)
    gt[5:15, 5:15] = True
    p = np.zeros((19, 160, 160), np.float32)
    p[0] = resize_mask(gt, (160, 160))
    q = measure(p, [0, 0, 20, 20], 0, gt, True)
    need(q['correct'] and q['mask_iou'] == 1, 'METRIC_TEST')
    need(not measure(None, None, 0, gt, True)['correct'], 'MISS_TEST')
    print('PART_SELFTEST_PASS')

def run(a):
    """Execute the experiment procedure defined by this module.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .checkpoint, .device, .workspace, .confirm_review."""
    torch = configure(a)
    v, g, r, refs, ix, seg, pred, ledger = setup(a)
    groups, counts, rh = review(a, ix)
    path = a.checkpoint or a.workspace / 'PRD31_1124_V66_PART_LOCALIZATION_PILOT/output_v69/class_area.pth'
    need(path.is_file() and sha(path) == CK, 'V69_CHECKPOINT_MISSING_OR_DRIFT:' + str(path))
    state = torch.load(path, map_location='cpu', weights_only=True)
    need(state['v69_arm'] == 'class_area' and state['architecture'] == 'resnet18_l1_l3_raw_skip' and (len(state['train_counts']) == 19), 'CHECKPOINT_METADATA')
    m = build(torch)
    m.load_state_dict(state['model'], strict=True)
    m = m.to(a.device).eval()
    nums = state['train_counts']
    names = state['classes']
    ann = v.checked(a.workspace / 'fashion_data/raw/fashionpedia/annotations/instances_attributes_train2020.json', v.ANN)
    ids = {str(x['image_id']) for x in r}
    index = {(str(q['image_id']), str(q['id'])): q for q in ann['annotations'] if str(q['image_id']) in ids}
    del ann
    out = H / ('final' if a.confirm_review else 'provisional')
    need(not out.exists(), 'PRESERVE_OUTPUT')
    out.mkdir()
    report = []
    times = {'GT': [], 'PRED': []}
    by = C.defaultdict(list)
    for (tid, name), items in groups.items():
        by[tid].append((name, items))
    with zipfile.ZipFile(a.workspace / 'fashion_data/raw/fashionpedia/train2020.zip') as z:
        for i, row in enumerate(r, 1):
            im = image(z, row)
            w, h = im.size
            pp = predictions(row, pred, seg, ledger)
            iid = str(row['image_id'])
            for target in row['targets']:
                tid = target['target_id']
                qs = by.get(tid, [])
                if not qs:
                    continue
                gtparent = g.decode(index[iid, target['annotation_id']]['segmentation'], w, h)
                predparent = pp[tid][1] if tid in pp else None
                arms = {}
                for arm, parent in [('GT', gtparent), ('PRED', predparent)]:
                    prob, box, ms = predict(torch, m, im, parent, a.device)
                    arms[arm] = (prob, box)
                    if ms is not None:
                        times[arm].append(ms)
                for name, items in qs:
                    aa = [index[iid, x['part_annotation_id']] for x, _ in items]
                    c = int(aa[0]['category_id']) - 27
                    need(0 <= c < 19 and all((int(q['category_id']) == c + 27 for q in aa)) and (names[str(c + 27)] == name), 'PART_CLASS_MAP')
                    gt = np.logical_or.reduce([g.decode(q['segmentation'], w, h) for q in aa])
                    q = {'target': tid, 'image_group': PAIR.get(row['review_image_id'], row['review_image_id']), 'part': name, 'parent_category': target['category'], 'part_count': len(aa), 'all_reviewed': all((s == 'CONFIRMED' for _, s in items)), 'parent_matched': tid in pp, 'parent_category_correct': tid in pp and pp[tid][0]['category'] == target['category']}
                    for arm, (prob, box) in arms.items():
                        q.update({arm + '_' + k: val for k, val in measure(prob, box, c, gt, bool(nums[c])).items()})
                    report.append(q)
            if report:
                table(out / 'LOCAL_ONLY_PART_LEDGER.csv', report)
            print('PART', i, '/200', 'queries', len(report), flush=True)
    need(len(report) == len(groups), 'QUERY_SCOPE')

    def stats(rr):
        """Compute statistics for the supplied evaluation records.

        Args:
            rr: Evaluation or output records.

        Returns:
            `d`. See the branches below for exact values."""
        n = len(rr)
        d = {'n': n, 'target_92pct': math.ceil(0.92 * n), 'matched_parents': sum((x['parent_matched'] for x in rr))}
        for arm in ('GT', 'PRED'):
            k = sum((x[arm + '_correct'] for x in rr))
            d[arm] = {'correct': k, 'accuracy': k / n, 'gap_count': max(0, d['target_92pct'] - k), 'coverage': sum((x[arm + '_covered'] for x in rr)) / n, 'mean_box_iou': statistics.mean((x[arm + '_bbox_iou'] for x in rr)), 'mean_mask_iou': statistics.mean((x[arm + '_mask_iou'] for x in rr))}
        d['PRED_correct_and_parent_category_correct'] = sum((x['PRED_correct'] and x['parent_category_correct'] for x in rr))
        return d
    summary = {'status': 'REVIEW_CONFIRMED_POSITIVE_DIAGNOSTIC' if a.confirm_review else 'PROVISIONAL_GEOMETRIC_POSITIVE_DIAGNOSTIC', 'model': 'V69 class_area', 'checkpoint_sha256': CK, 'review_sha256': rh, 'part_review_counts': dict(counts), 'included_parts': sum((x['part_count'] for x in report)), 'unique_parent_part_queries': len(report), 'overall': stats(report), 'by_part': {c: stats([x for x in report if x['part'] == c]) for c in sorted({x['part'] for x in report})}, 'by_parent_category': {c: stats([x for x in report if x['parent_category'] == c]) for c in sorted({x['parent_category'] for x in report})}, 'reviewed_only_query_subset': stats([x for x in report if x['all_reviewed']]) if any((x['all_reviewed'] for x in report)) else None, 'device': a.device, 'mean_parent_forward_and_prep_ms': {k: statistics.mean(x) if x else None for k, x in times.items()}, 'threshold': TH, 'limits': common_limits() + ['Same-parent same-type parts grouped into union masks; excluded or unconfirmed labels can leave incomplete unions. Only positive queries, no absent-part specificity.', 'Provisional geometry labels are not human-verified. Reviewed-only subset is selected, not representative.', 'V69 threshold 0.4 and original network/preprocessing; CPU numerical parity with historical GPU not established.']}
    pack(a, out, 'PRD31_1127_VAL200_PART_' + ('CONFIRMED' if a.confirm_review else 'PROVISIONAL') + '_RESULTS.zip', summary)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'run'], required=True)
    p.add_argument('--workspace', type=Path, default=Path('/workspace'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--review', type=Path)
    p.add_argument('--confirm-review', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    a = p.parse_args()
    selftest()
    if a.phase == 'run':
        need(a.confirm_data_authorization, 'AUTH_REQUIRED')
        run(a)

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
