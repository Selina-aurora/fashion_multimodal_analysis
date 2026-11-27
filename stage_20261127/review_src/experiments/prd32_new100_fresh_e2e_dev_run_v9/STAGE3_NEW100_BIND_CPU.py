# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Fuse actual V5 proposals and two live language boxes; no GT ever loaded.
This is a PREDECLARED, NEW conservative binder, not the historic V3 runtime.
"""
from __future__ import annotations
import argparse, collections, json
from common_v9 import *
MIN_IOU = 0.6
MIN_MARGIN = 0.15

def lexical_class(text):
    """Fixed, generic phrase lexicon. Never reads reviewed category from a reference file.
     Ambiguous plain 'long skirt / 长裙' does not imply one-piece dress.
     """
    t = ''.join((text or '').lower().split())
    if any((x in t for x in ('半裙', '百褶裙', '伞裙', 'a字裙'))):
        return 'skirt'
    if any((x in t for x in ('连衣裙', '连身裙', '礼服裙', '吊带裙', '背带裙', '裙装'))):
        return 'dress'
    if any((x in t for x in ('短裤', '长裤', '牛仔裤', '七分裤', '九分裤', '西裤', '阔腿裤', '裤装', '休闲裤', '运动裤', '裤子'))):
        return 'pants'
    if any((x in t for x in ('夹克', '外套', '风衣', '大衣', '棉服', '羽绒服', '西装外套', '皮衣'))):
        return 'outerwear'
    if any((x in t for x in ('上衣', '短袖衫', '长袖衫', '衬衫', 't恤', '卫衣', '背心', '针织衫', '毛衣'))):
        return 'top'
    if any((x in t for x in ('运动鞋', '球鞋', '皮鞋', '靴子', '凉鞋', '高跟鞋', '鞋子'))):
        return 'shoe'
    if any((x in t for x in ('手提包', '背包', '肩包', '挎包', '皮包', '包袋'))):
        return 'bag'
    if any((x in t for x in ('项链', '耳环', '帽子', '饰品'))):
        return 'accessory'
    return None

def bind_one(r, rep, seg, lang):
    """Bind a single target from live language boxes and segmentation proposals.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['candidate_id'], ['referring_expression'], ['image_sha256'].
        rep: Input to the operation; see its use in the implementation.
        seg: Input to the operation; see its use in the implementation. Accesses: ['candidates'], ['image_sha256'].
        lang: Input to the operation; see its use in the implementation. Accesses: ['parse_status'], .get, ['image_sha256'].

    Returns:
        `out`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    cid = r['candidate_id']
    out = {'candidate_id': cid, 'repeat': rep, 'description_inferred_category': lexical_class(r['referring_expression']), 'language_parse_status': None, 'language_bbox': None, 'chosen_new_id': None, 'chosen_bbox': None, 'chosen_mask_file': None, 'chosen_mask_sha256': None, 'chosen_v5_category': None, 'decision': 'ABSTAIN', 'reason': 'UPSTREAM_RESULT_MISSING', 'rankings_no_gt': []}
    if not seg or not lang:
        return out
    if seg['image_sha256'] != r['image_sha256'] or lang['image_sha256'] != r['image_sha256']:
        raise RuntimeError('STAGE_INPUT_ID_MISMATCH:' + cid)
    out['language_parse_status'] = lang['parse_status']
    out['language_bbox'] = lang.get('bbox_original_pixel_xyxy')
    if lang['parse_status'] != 'BOX_VALID' or out['language_bbox'] is None:
        out['reason'] = 'LANGUAGE_' + lang['parse_status']
        return out
    cat = out['description_inferred_category']
    if cat is None:
        out['reason'] = 'PHRASE_CLASS_UNMAPPED'
        return out
    options = []
    for c in seg['candidates']:
        score = iou(out['language_bbox'], c['bbox'])
        options.append({'candidate': c['new_candidate_id'], 'category': c['category'], 'iou': round(score, 7), 'confidence': c['score']})
    out['rankings_no_gt'] = sorted(options, key=lambda x: (-x['iou'], -x['confidence'], x['candidate']))
    eligible = sorted((c for c in seg['candidates'] if c['category'] == cat), key=lambda c: (-iou(out['language_bbox'], c['bbox']), -c['score'], c['new_candidate_id']))
    if not eligible:
        out['reason'] = 'NO_V5_CANDIDATE_IN_PHRASE_CLASS'
        return out
    a = eligible[0]
    best = iou(out['language_bbox'], a['bbox'])
    if best < MIN_IOU:
        out['reason'] = 'BBOX_IOU_BELOW_FROZEN_GATE'
        return out
    if len(eligible) > 1 and best - iou(out['language_bbox'], eligible[1]['bbox']) < MIN_MARGIN:
        out['reason'] = 'AMBIGUOUS_SAME_CLASS_MARGIN'
        return out
    out.update({'decision': 'SELECT', 'reason': 'PASS', 'chosen_new_id': a['new_candidate_id'], 'chosen_bbox': a['bbox'], 'chosen_v5_category': a['category'], 'chosen_mask_file': a['mask_file'], 'chosen_mask_sha256': a['mask_sha256']})
    return out

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--selftest', action='store_true')
    g.add_argument('--check', action='store_true')
    g.add_argument('--run', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        assert lexical_class('红色连衣裙') == 'dress'
        assert lexical_class('蓝色长半裙') == 'skirt'
        assert lexical_class('蓝色七分裤') == 'pants'
        assert lexical_class('浅色长裙') is None
        assert lexical_class('黑色羽绒服') == 'outerwear'
        assert abs(iou([0, 0, 10, 10], [5, 5, 15, 15]) - 25 / 175) < 1e-08
        assert len(manifest(check_images=False)) == 100
        print('SELFTEST_PASS: semantic lexicon, IoU, 100 model-only records, no GT')
        return
    rs = manifest(check_images=a.check)
    if a.check:
        print('CHECK_PASS: input manifest SHA and original images; no human GT or bbox read')
        return
    output_init()
    v5 = load_jl(OUT / 'V5_PREDICTIONS100_NO_GT.jsonl')
    lang = load_jl(OUT / 'QWEN_LANGUAGE200_NO_GT.jsonl')
    va = {x['candidate_id']: x for x in v5}
    lb = {(x['candidate_id'], x['repeat']): x for x in lang}
    if len(va) != len(v5) or len(lb) != len(lang):
        raise RuntimeError('UPSTREAM_DUPLICATE_RECORDS')
    dec = []
    pairs = []
    for r in rs:
        cid = r['candidate_id']
        s = va.get(cid)
        both = [bind_one(r, k, s, lb.get((cid, k))) for k in (1, 2)]
        dec.extend(both)
        full = s is not None and (cid, 1) in lb and ((cid, 2) in lb)
        stable = full and all((x['decision'] == 'SELECT' for x in both)) and (both[0]['chosen_new_id'] == both[1]['chosen_new_id'])
        ref = both[0] if stable else None
        reasons = '|'.join((x['reason'] for x in both))
        row = {'candidate_id': cid, 'image_sha256': r['image_sha256'], 'upstream_complete': bool(full), 'stable_selection': bool(stable), 'result_status': 'STABLE_SELECTED' if stable else 'GATE_ABSTAIN' if full else 'INCOMPLETE_UPSTREAM', 'reason_repeat1': both[0]['reason'], 'reason_repeat2': both[1]['reason'], 'phrase_category_no_gt': lexical_class(r['referring_expression']) or '', 'new_candidate_id': ref['chosen_new_id'] if ref else '', 'v5_category': ref['chosen_v5_category'] if ref else '', 'selected_bbox_json': json.dumps(ref['chosen_bbox']) if ref else '', 'language_bbox_first_json': json.dumps(ref['language_bbox']) if ref else '', 'mask_file': ref['chosen_mask_file'] if ref else '', 'mask_sha256': ref['chosen_mask_sha256'] if ref else ''}
        pairs.append(row)
    for row in pairs:
        if row['stable_selection']:
            p = OUT / row['mask_file']
            if not p.is_file() or sha(p) != row['mask_sha256']:
                raise RuntimeError('BIND_SELECTED_MASK_MISSING_OR_TAMPERED:' + row['candidate_id'])
    save_csv(OUT / 'BINDING_STABLE100_NO_GT.csv', pairs, list(pairs[0]))
    with (OUT / 'BINDING_REPEATS200_NO_GT.jsonl').open('w', encoding='utf8') as f:
        for d in dec:
            f.write(json.dumps(d, ensure_ascii=False, allow_nan=False) + '\n')
    cnt = collections.Counter((d['reason'] for d in dec))
    stable = sum((r['stable_selection'] for r in pairs))
    summary = {'schema': 'new100_v9_live_qwen_v2_plus_frozen_v5_new_conservative_binder', 'inputs': 100, 'v5_images_present': len(va), 'language_repeats_present': len(lb), 'both_stages_complete_cases': sum((x['upstream_complete'] for x in pairs)), 'stable_new_selection': stable, 'stable_selection_rate_of_100': round(stable / 100, 4), 'candidate_failure_reasons_per_repeat': dict(cnt), 'class_parser_unmapped': sum((lexical_class(r['referring_expression']) is None for r in rs)), 'min_iou': MIN_IOU, 'min_margin': MIN_MARGIN, 'no_human_label_or_bbox_used': True, 'official_accuracy': None, 'not_the_original_frozen_V3_runtime': True, 'formal_holdout_approved': False}
    save_json(OUT / 'BINDING_SUMMARY.json', summary)
    zip_result()
    print('BIND_DONE: STABLE', stable, '/100; UPSTREAM_COMPLETE', summary['both_stages_complete_cases'], flush=True)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L2: -*- coding: utf-8 -*-
# Original L68: ambiguous without dress vs skirt evidence
