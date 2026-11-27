# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Two predeclared VQA views on stable NEW100 live-language+V5 binding.
Primary: full frame with raw language bbox highlighted (not GT bbox).
Diagnostic: full frame with selected new V5 mask outlined. NO GT files.
"""
from __future__ import annotations
import argparse, inspect, json, os, statistics, time
from pathlib import Path
from common_v9 import *
VIEWS = ('LANGUAGE_BBOX_FULL', 'BOUND_V5_MASK_FULL')
MAX_PIXELS = 401408
MAX_TOKENS = 128
SCHEMA = {'type': 'object', 'properties': {'answer': {'type': 'string', 'enum': ['是', '否', '无法判断']}, 'evidence': {'type': 'string'}}, 'required': ['answer', 'evidence'], 'additionalProperties': False}
SYSTEM = '你是谨慎的服饰视觉问答助手。图中青色框或青色轮廓标记了一件目标服饰。只根据标记的目标衣物及其可见细节回答问题，不得描述其他衣物。如果被问部位清晰可见且没有相关特征，请回答“否”；只有确实不可辨认才回答“无法判断”。只返回严格JSON对象，字段只有answer和evidence；answer只能是“是”“否”“无法判断”。evidence用一句话解释图中看得到的事实。'

def parse(raw):
    """Parse and validate the returned structured data according to the local schema.

    Args:
        raw: Input to the operation; see its use in the implementation. Accesses: .strip.

    Returns:
        3-element tuple. See the branches below for exact values."""
    try:
        x = json.loads(raw.strip())
    except (ValueError, TypeError, AttributeError):
        return ('INVALID_JSON', None, None)
    if not isinstance(x, dict) or set(x) != {'answer', 'evidence'}:
        return ('INVALID_SCHEMA', None, None)
    if x['answer'] not in ('是', '否', '无法判断') or not isinstance(x['evidence'], str) or (not x['evidence'].strip()):
        return ('INVALID_VALUES', None, None)
    return ('VALID', x['answer'], x['evidence'].strip())

def prepare(row, b, view):
    """Prepare the experiment inputs and output artifacts before the requested phase.

    Args:
        row: One experiment record. Accesses: ['image_path'], ['width'], ['height'].
        b: Second operand or bounding-box input, as used below. Accesses: ['language_bbox_first_json'], ['mask_file'], ['mask_sha256'].
        view: Input to the operation; see its use in the implementation.

    Returns:
        `im`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    from PIL import Image, ImageDraw, ImageFilter, ImageChops
    with Image.open(row['image_path']) as im:
        im = im.convert('RGB')
    if im.size != (row['width'], row['height']):
        raise RuntimeError('RAW_IMAGE_DIMENSION_DRIFT')
    if view == VIEWS[0]:
        rect = json.loads(b['language_bbox_first_json'])
        if len(rect) != 4 or not (0 <= rect[0] < rect[2] <= im.width and 0 <= rect[1] < rect[3] <= im.height):
            raise RuntimeError('BAD_RAW_LANGUAGE_BBOX')
        draw = ImageDraw.Draw(im)
        draw.rectangle(rect, outline=(0, 245, 255), width=max(3, min(im.size) // 150))
        return im
    if view == VIEWS[1]:
        p = OUT / b['mask_file']
        if not p.is_file() or sha(p) != b['mask_sha256']:
            raise RuntimeError('MASK_NOT_FOUND_OR_SHA_CHANGED')
        with Image.open(p) as m:
            m = m.convert('L')
        if m.size != im.size or m.getbbox() is None:
            raise RuntimeError('BAD_MASK_DIMENSIONS_OR_EMPTY')
        if sum(m.histogram()[1:255]):
            raise RuntimeError('NOT_BINARY_MASK')
        dil = m.filter(ImageFilter.MaxFilter(5))
        ero = m.filter(ImageFilter.MinFilter(5))
        outline = ImageChops.subtract(dil, ero).point(lambda x: 255 if x > 0 else 0)
        cyan = Image.new('RGB', im.size, (0, 245, 255))
        im.paste(cyan, (0, 0), outline)
        return im
    raise RuntimeError('UNSUPPORTED_VIEW')

def sampling_mode(cls):
    """Implement the sampling mode operation in this experiment.

    Returns:
        'structured_outputs', 'guided_json', 'guided_decoding'. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    par = inspect.signature(cls).parameters
    if 'structured_outputs' in par:
        return 'structured_outputs'
    if 'guided_json' in par:
        return 'guided_json'
    if 'guided_decoding' in par:
        return 'guided_decoding'
    raise RuntimeError('VLLM_VERSION_LACKS_CONSTRAINED_JSON_DECODING')

def sampling_params(cls, mode):
    """Build the sampling parameters for the frozen inference comparison.

    Args:
        mode: Input to the operation; see its use in the implementation.

    Returns:
        result of cls. See the branches below for exact values."""
    p = {'temperature': 0, 'top_p': 1.0, 'top_k': -1, 'min_p': 0.0, 'max_tokens': MAX_TOKENS, 'repetition_penalty': 1.0, 'ignore_eos': False, 'skip_special_tokens': True, 'detokenize': True}
    genfile = QWEN / 'generation_config.json'
    gen = json.loads(genfile.read_text('utf8')) if genfile.is_file() else {}
    eos = gen.get('eos_token_id') or [151645, 151643]
    if isinstance(eos, int):
        eos = [eos]
    p['stop_token_ids'] = [int(x) for x in eos[1:]]
    if mode == 'structured_outputs':
        from vllm.sampling_params import StructuredOutputsParams
        p['structured_outputs'] = StructuredOutputsParams(json=SCHEMA)
    elif mode == 'guided_json':
        p['guided_json'] = SCHEMA
    else:
        try:
            from vllm.sampling_params import GuidedDecodingParams
        except ImportError:
            from vllm.model_executor.guided_decoding import GuidedDecodingParams
        p['guided_decoding'] = GuidedDecodingParams(json=SCHEMA)
    return cls(**p)

def inputs(rows):
    """Implement the inputs operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `chosen`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    bfile = OUT / 'BINDING_STABLE100_NO_GT.csv'
    if not bfile.is_file():
        raise RuntimeError('RUN_STAGE3_BIND_FIRST')
    bs = read_rows(bfile)
    if len(bs) != 100 or len({b['candidate_id'] for b in bs}) != 100:
        raise RuntimeError('BIND_FILE_NOT_100')
    bm = {b['candidate_id']: b for b in bs}
    v5 = {x['candidate_id']: x for x in load_jl(OUT / 'V5_PREDICTIONS100_NO_GT.jsonl')}
    loc = {(x['candidate_id'], x['repeat']): x for x in load_jl(OUT / 'QWEN_LANGUAGE200_NO_GT.jsonl')}
    chosen = []
    for r in rows:
        cid = r['candidate_id']
        b = bm[cid]
        if b['image_sha256'] != r['image_sha256']:
            raise RuntimeError('BIND_IMAGE_SHA_MISMATCH')
        if b['stable_selection'] != 'True':
            continue
        if cid not in v5 or (cid, 1) not in loc or (cid, 2) not in loc:
            raise RuntimeError('SELECT_BUT_UPSTREAM_ABSENT')
        m = OUT / b['mask_file']
        if not m.is_file() or sha(m) != b['mask_sha256']:
            raise RuntimeError('BIND_MASK_CHANGED')
        if loc[cid, 1]['parse_status'] != 'BOX_VALID':
            raise RuntimeError('BIND_LANG_NOT_VALID')
        chosen.append((r, b))
    return chosen

def run(rows, chosen, limit):
    """Execute the experiment procedure defined by this module.

    Args:
        rows: Input to the operation; see its use in the implementation.
        chosen: Input to the operation; see its use in the implementation.
        limit: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_UNAVAILABLE')
    free = torch.cuda.mem_get_info()[0] / 1024 ** 3
    if free < 19:
        raise RuntimeError(f'FREE_GPU_LT_19GiB:{free:.2f}')
    output_init()
    (OUT / 'vqa_previews').mkdir(exist_ok=True)
    mode = sampling_mode(SamplingParams)
    cfg = {'schema': 'new100_v9_language_bbox_vs_bound_v5_mask_vqa', 'manifest_sha256': MAN_SHA, 'qwen_config_sha256': QWEN_CONFIG_SHA, 'system_sha256': __import__('hashlib').sha256(SYSTEM.encode()).hexdigest(), 'views': list(VIEWS), 'primary_view': VIEWS[0], 'max_pixels': MAX_PIXELS, 'max_output_tokens': MAX_TOKENS, 'temperature': 0, 'structured_mode': mode, 'only_stable_binding_selected': True, 'human_labels_or_bbox_read': False, 'development_not_blind_test': True}
    cf = OUT / 'VQA_CONFIG.json'
    if cf.exists() and json.loads(cf.read_text('utf8')) != cfg:
        raise RuntimeError('VQA_RESUME_CONFIG_DRIFT')
    save_json(cf, cfg)
    done = OUT / 'QWEN_VQA_RESULTS100_NO_GT.jsonl'
    entries = load_jl(done)
    seen = {(x['candidate_id'], x['view']): x for x in entries}
    if len(seen) != len(entries):
        raise RuntimeError('VQA_DUPLICATE_RESUME_OUTPUT')
    selected = chosen[:limit]
    requested = {(r['candidate_id'], v) for r, b in selected for v in VIEWS}
    all_allowed = {(r['candidate_id'], v) for r, b in chosen for v in VIEWS}
    for key, z in seen.items():
        if key not in all_allowed or parse(z['raw_response']) != (z['parse_status'], z['answer'], z['evidence']):
            raise RuntimeError('BAD_VQA_RESUME_RECORD')
        rr = next((r for r, b in chosen if r['candidate_id'] == z['candidate_id']))
        bb = next((b for r, b in chosen if r['candidate_id'] == z['candidate_id']))
        if z['image_sha256'] != rr['image_sha256'] or z['mask_sha256'] != bb['mask_sha256']:
            raise RuntimeError('VQA_RESUME_SELECTED_MASK_CHANGED')
    missing = [(r, b, v) for r, b in selected for v in VIEWS if (r['candidate_id'], v) not in seen]
    if missing:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
        proc = AutoProcessor.from_pretrained(str(QWEN), local_files_only=True)
        proc.image_processor.max_pixels = MAX_PIXELS
        sample = sampling_params(SamplingParams, mode)
        print('LOADING_QWEN_VQA', torch.cuda.get_device_name(0), 'FREE_GB', round(free, 2), flush=True)
        llm = LLM(model=str(QWEN), dtype='bfloat16', tensor_parallel_size=1, max_model_len=2048, max_num_seqs=1, gpu_memory_utilization=0.82, limit_mm_per_prompt={'image': 1}, mm_processor_kwargs={'max_pixels': MAX_PIXELS}, enforce_eager=False, trust_remote_code=False, generation_config='vllm')
        for i, (r, b, view) in enumerate(missing, 1):
            im = prepare(r, b, view)
            preview = im.copy()
            preview.thumbnail((800, 800))
            preview.save(OUT / 'vqa_previews' / f"{r['candidate_id']}_{view}.jpg", quality=78)
            msg = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]}, {'role': 'user', 'content': [{'type': 'image', 'image': r['image_path']}, {'type': 'text', 'text': '请仅回答青色目标框／轮廓所标记服饰的问题：' + r['vqa_question']}]}]
            prompt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            ret = llm.generate([{'prompt': prompt, 'multi_modal_data': {'image': im}}], sampling_params=sample, use_tqdm=False)
            torch.cuda.synchronize()
            ms = round((time.perf_counter() - start) * 1000, 2)
            x = ret[0].outputs[0]
            st, ans, ev = parse(x.text)
            record = {'candidate_id': r['candidate_id'], 'view': view, 'image_sha256': r['image_sha256'], 'selected_new_candidate': b['new_candidate_id'], 'mask_sha256': b['mask_sha256'], 'parse_status': st, 'answer': ans, 'evidence': ev, 'raw_response': x.text, 'tokens': len(x.token_ids or []), 'wall_ms': ms, 'human_gt_loaded': False}
            append_jsonl(done, record)
            seen[r['candidate_id'], view] = record
            print(f"{i}/{len(missing)} {r['candidate_id']} {view} {st} {ans} {ms}ms", flush=True)
    rowsout = list(seen.values())
    pairs = []
    for r, b in chosen:
        cid = r['candidate_id']
        if (cid, VIEWS[0]) in seen and (cid, VIEWS[1]) in seen:
            pairs.append((seen[cid, VIEWS[0]], seen[cid, VIEWS[1]]))
    times = [x['wall_ms'] for x in rowsout]
    summary = {'schema': 'new100_v9_bounded_primary_language_mask_diagnostic', 'stable_binding_eligible_targets': len(chosen), 'completed_generations': len(rowsout), 'expected_generations_on_current_binding': len(chosen) * 2, 'completed_two_view_pairs': len(pairs), 'valid_json_count': sum((x['parse_status'] == 'VALID' for x in rowsout)), 'abstention_count': sum((x['answer'] == '无法判断' for x in rowsout)), 'two_view_answer_agreement': sum((a['answer'] == b['answer'] for a, b in pairs)), 'vqa_p50_ms': pct(times, 0.5), 'vqa_p95_ms': pct(times, 0.95), 'reference_accuracy': None, 'source_holdout_approved': False, 'model_input_contains_gt': False}
    save_json(OUT / 'VQA_SUMMARY.json', summary)
    zip_result()
    print('VQA_DONE:', len(rowsout), 'VALID_JSON:', summary['valid_json_count'], flush=True)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for m in ['selftest', 'check', 'run']:
        g.add_argument('--' + m, action='store_true')
    ap.add_argument('--limit', type=int, default=100)
    a = ap.parse_args()
    if a.selftest:
        assert len(manifest(check_images=False)) == 100
        assert parse('{"answer":"否","evidence":"清晰可见但没有"}')[0] == 'VALID'
        assert parse('否')[0] == 'INVALID_JSON'
        assert set(VIEWS) == {'LANGUAGE_BBOX_FULL', 'BOUND_V5_MASK_FULL'}
        print('SELFTEST_PASS: answer parser + two frozen view names; no GPU')
        return
    rows = manifest(check_images=True)
    check_qwen()
    chosen = inputs(rows)
    print('CHECK_PASS: originals/model + chosen binding masks. ELIGIBLE:', len(chosen), flush=True)
    if a.run:
        if a.limit < 1:
            raise RuntimeError('LIMIT_MUST_BE_POSITIVE')
        if not chosen:
            raise RuntimeError('NO_STABLE_BOUND_INSTANCES_TO_ASK_VQA')
        run(rows, chosen, a.limit)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L2: -*- coding: utf-8 -*-
