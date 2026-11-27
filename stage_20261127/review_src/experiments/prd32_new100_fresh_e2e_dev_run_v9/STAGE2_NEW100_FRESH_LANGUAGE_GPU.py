# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen V2 pixel localization prompt/parser on genuinely new NEW100 images.
Two live Qwen passes; no old language boxes, V5 candidates, GT or answers used.
Separate GPU process from V5 inference. Development only / NOT blind-accepted.
"""
from __future__ import annotations
import argparse, importlib.util, json, os, statistics, time
from common_v9 import *
MAX_PIXELS = 401408
MAX_TOKENS = 192

def frozen():
    """Load or verify the frozen assets used as the comparison reference.

    Returns:
        `mod`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if sha(V2_FROZEN) != V2_FROZEN_SHA:
        raise RuntimeError('LANGUAGE_FROZEN_CODE_CHANGED')
    spec = importlib.util.spec_from_file_location('frozen_v2_pixel', str(V2_FROZEN))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.EXPECTED_MODEL_CONFIG_SHA != QWEN_CONFIG_SHA or mod.MAX_PIXELS != MAX_PIXELS or mod.MAX_OUTPUT_TOKENS != MAX_TOKENS:
        raise RuntimeError('LANGUAGE_FROZEN_CONTRACT_DRIFT')
    return mod

def sampling_params(cls):
    """Build the sampling parameters for the frozen inference comparison.

    Returns:
        result of cls. See the branches below for exact values."""
    generation = QWEN / 'generation_config.json'
    val = json.loads(generation.read_text('utf8')) if generation.is_file() else {}
    eos = val.get('eos_token_id') or [151645, 151643]
    if isinstance(eos, int):
        eos = [eos]
    eos = list(map(int, eos))
    return cls(temperature=0, top_p=1.0, top_k=-1, min_p=0.0, max_tokens=MAX_TOKENS, repetition_penalty=1.0, ignore_eos=False, stop_token_ids=eos[1:], skip_special_tokens=True, detokenize=True)

def run(rows, mod, limit):
    """Execute the experiment procedure defined by this module.

    Args:
        rows: Input to the operation; see its use in the implementation.
        mod: Input to the operation; see its use in the implementation. Accesses: .parse_box, .SYSTEM_PROMPT.
        limit: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    import torch
    from PIL import Image
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_REQUIRED_FOR_REAL_QWEN')
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    if free < 19:
        raise RuntimeError(f'FREE_VRAM_LT_19GiB:{free:.2f}')
    output_init()
    cfg = {'schema': 'new100_live_two_repeat_frozen_language_v2_v9', 'manifest_sha256': MAN_SHA, 'frozen_prompt_sha256': __import__('hashlib').sha256(mod.SYSTEM_PROMPT.encode()).hexdigest(), 'frozen_source_sha256': V2_FROZEN_SHA, 'qwen_config_sha256': QWEN_CONFIG_SHA, 'repeats': 2, 'max_pixels': MAX_PIXELS, 'max_tokens': MAX_TOKENS, 'engine': 'vllm', 'sampling': 'greedy_temp_0', 'live_original_image': True, 'reference_read': False}
    f = OUT / 'LANGUAGE_CONFIG.json'
    if f.exists() and json.loads(f.read_text('utf8')) != cfg:
        raise RuntimeError('LANGUAGE_RESUME_CONFIG_MISMATCH')
    save_json(f, cfg)
    dest = OUT / 'QWEN_LANGUAGE200_NO_GT.jsonl'
    done = load_jl(dest)
    seen = {(x['candidate_id'], x['repeat']): x for x in done}
    if len(seen) != len(done):
        raise RuntimeError('DUPLICATE_LANGUAGE_RECORD')
    allowed = {(r['candidate_id'], rep): r for r in rows for rep in (1, 2)}
    for k, x in seen.items():
        if k not in allowed or x['image_sha256'] != allowed[k]['image_sha256']:
            raise RuntimeError('LANGUAGE_RESUME_WRONG_IMAGE')
        if x['parse_status'] not in ('BOX_VALID', 'ABSTAIN', 'UNPARSEABLE', 'INVALID_SCHEMA', 'INVALID_BBOX', 'OUT_OF_IMAGE_BOUNDS'):
            raise RuntimeError('LANGUAGE_RESUME_WRONG_STATUS')
    subset = rows[:limit]
    work = [(r, rep) for r in subset for rep in (1, 2) if (r['candidate_id'], rep) not in seen]
    if work:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
        proc = AutoProcessor.from_pretrained(str(QWEN), local_files_only=True)
        proc.image_processor.max_pixels = MAX_PIXELS
        print('LOADING_FROZEN_LANGUAGE_QWEN_GPU', torch.cuda.get_device_name(0), 'FREE_GB', round(free, 2), flush=True)
        llm = LLM(model=str(QWEN), dtype='bfloat16', tensor_parallel_size=1, max_model_len=2048, max_num_seqs=1, gpu_memory_utilization=0.82, limit_mm_per_prompt={'image': 1}, mm_processor_kwargs={'max_pixels': MAX_PIXELS}, enforce_eager=False, trust_remote_code=False, generation_config='vllm')
        sample = sampling_params(SamplingParams)
        for i, (r, rep) in enumerate(work, 1):
            from PIL import Image
            with Image.open(r['image_path']) as im:
                im = im.convert('RGB')
            w, h = im.size
            message = [{'role': 'system', 'content': [{'type': 'text', 'text': mod.SYSTEM_PROMPT}]}, {'role': 'user', 'content': [{'type': 'image', 'image': r['image_path']}, {'type': 'text', 'text': f"原图尺寸：宽={w}像素，高={h}像素。请用原图像素坐标定位：{r['referring_expression']}"}]}]
            prompt = proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = llm.generate([{'prompt': prompt, 'multi_modal_data': {'image': im}}], sampling_params=sample, use_tqdm=False)
            torch.cuda.synchronize()
            ms = round((time.perf_counter() - start) * 1000, 3)
            response = result[0].outputs[0]
            status, b = mod.parse_box(response.text, w, h)
            row = {'candidate_id': r['candidate_id'], 'repeat': rep, 'image_sha256': r['image_sha256'], 'parse_status': status, 'bbox_original_pixel_xyxy': b, 'raw_response': response.text, 'wall_ms': ms, 'output_tokens': len(response.token_ids or []), 'contains_gt': False}
            append_jsonl(dest, row)
            seen[r['candidate_id'], rep] = row
            print(f"{i}/{len(work)} {r['candidate_id']} rep={rep} {status} {ms:.1f}ms", flush=True)
    allrows = list(seen.values())
    times = [z['wall_ms'] for z in allrows]
    save_json(OUT / 'LANGUAGE_SUMMARY.json', {'completed_generations': len(allrows), 'expected_generations': 200, 'fully_covered_images': sum((all(((r['candidate_id'], rep) in seen for rep in (1, 2))) for r in rows)), 'valid_boxes': sum((z['parse_status'] == 'BOX_VALID' for z in allrows)), 'refusals': sum((z['parse_status'] == 'ABSTAIN' for z in allrows)), 'p50_qwen_language_ms': pct(times, 0.5), 'p95_qwen_language_ms': pct(times, 0.95), 'has_original_gt': False, 'development_not_formal_holdout': True})
    zip_result()
    print('LANGUAGE_DONE:', len(allrows), '/200', flush=True)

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
    mod = frozen()
    if a.selftest:
        assert len(manifest(check_images=False)) == 100
        assert mod.parse_box('{"bbox":[1,2,10,20]}', 20, 30)[0] == 'BOX_VALID'
        assert mod.parse_box('{"bbox":null}', 20, 30)[0] == 'ABSTAIN'
        print('SELFTEST_PASS: 100 no-GT inputs; pinned V2 parser and source; no GPU')
        return
    rows = manifest(check_images=True)
    check_qwen()
    print('CHECK_PASS: 100 originals SHA; pinned V2 source and Qwen model; no GT', flush=True)
    if a.run:
        if not 1 <= a.limit <= 100:
            raise RuntimeError('LIMIT_1_TO_100')
        run(rows, mod, a.limit)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L2: -*- coding: utf-8 -*-
