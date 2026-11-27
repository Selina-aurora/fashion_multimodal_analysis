# 实验目录及源码说明

每个条目取自原始模块 docstring；无说明时标记为归档脚本或基于模块功能补充。共享文件保留原目录布局，避免破坏局部 import。

## prd31_1124_v64_4_fresh_data_ab

- `gt_recovery.py` — Restore masks from frozen annotation references, never from predictions or rectangular boxes. Original polygon rasterization: build_prd31_core_stress_review_pool_v1.py, GitHub commit bb1ab00f465d79024b87f1cbf9902a1f162b70ec. COCO RLE fallback uses the COCO mask API run-length encoding convention (column-major).
- `v64.py` — V64 one-epoch supervised pilot. New DF2 + only historical FP replay, no Core training.
- `v64_1.py` — V64.1 balanced replay and mask-only refinement; fixed dev, no Core400 tuning.
- `v64_2.py` — Frozen V64.1 balanced weights; resolution-only A/B, development diagnostic.
- `v64_3.py` — Matched training control versus higher mask ROI resolution. Development only.
- `v64_4.py` — Equal-budget fresh-data vs old-data training. Development only; no new FP val training.

## prd31_1124_v66_part_localization_pilot

- `gt_recovery.py` — Restore masks from frozen annotation references, never from predictions or rectangular boxes. Original polygon rasterization: build_prd31_core_stress_review_pool_v1.py, GitHub commit bb1ab00f465d79024b87f1cbf9902a1f162b70ec. COCO RLE fallback uses the COCO mask API run-length encoding convention (column-major).
- `v106.py` — Resolution-only pilot on frozen V69; native source pixels, no retraining.
- `v107.py` — Matched native 160/320 continuation pilot. Existing V66 directory; no holdout reads.
- `v108.py` — Frozen V69 + bounded residual head, ordinary vs dilated context; DEV only.
- `v110.py` — Frozen V69 intermediate feature adaptation, decoder-only versus top-down FPN; DEV only.
- `v111.py` — Matched pretrained ResNet18/34 full-network part-localization pilot. DEV only.
- `v112.py` — V111 checkpoint continuation, matched A/B, legacy DEV only.
- `v113.py` — ResNet34 weight continuation from V112 epoch6; fixed epoch9, DEV only.
- `v115.py` — CPU-only audit of frozen development geometry; never trains or reads RGB/holdout images.
- `v116.py` — Train-only manual label audit, CPU. Never decode DEV or holdout images.
- `v117.py` — CPU-only supervision audit. No image reads, model training, label edits or holdout decoding.
- `v118.py` — Matched V69 continuation: focal+dice vs focal+dice + soft box GIoU. DEV only.
- `v119.py` — V119: direct class-specific center/box detector pilot; frozen V69 features, DEV only.
- `v121.py` — Controlled V119 direct-detector feature unfreeze pilot. DEV only.
- `v121_reference.py` — V119: direct class-specific center/box detector pilot; frozen V69 features, DEV only.
- `v123.py` — Controlled stride-4 vs stride-2 FPN part detector pilot. DEV only.
- `v123_reference.py` — V119: direct class-specific center/box detector pilot; frozen V69 features, DEV only.
- `v124.py` — Train-only parent geometry / low-resolution visual box regression; locked DEV908.
- `v66.py` — V66 supervised part localization pilot, positive-only queries on geometric parent proposals.
- `v66_1.py` — Read-only V66 checkpoint replay and threshold diagnostic on frozen Dev.
- `v66_2.py` — Controlled loss ablation on the frozen V66 dataset; no production promotion.
- `v66_3.py` — V66.3 controlled 160->320 resolution diagnostic; original files remain read-only.
- `v66_4.py` — Matched ResNet18 initialization pilot. Frozen V66 data, independent output.
- `v66_5.py` — V66.5: warm-start diagnostic, frozen V66 data, independent output.
- `v66_6.py` — V66.6: matched warm-start mask vs joint mask/box supervision.
- `v66_7.py` — Read-only V66.7 component and parent-boundary diagnostic on frozen positive Dev.
- `v66_gt_audit.py` — Read-only, model-blind GT audit of 48 frozen Dev queries.
- `v68.py` — Authorized expanded positive-only localization training; sealed holdout not decoded.
- `v69.py` — Equal-step continuation pilot; only sampling weights differ, no holdout access.
- `v83.py` — Matched one-epoch sampling pilot; legacy DEV only; no model-service changes.
- `v83_resume.py` — Matched one-epoch sampling pilot; legacy DEV only; no model-service changes.

## prd31_1125_v71_seg_expansion_gate

- `gt_recovery.py` — Restore masks from frozen annotation references, never from predictions or rectangular boxes. Original polygon rasterization: build_prd31_core_stress_review_pool_v1.py, GitHub commit bb1ab00f465d79024b87f1cbf9902a1f162b70ec. COCO RLE fallback uses the COCO mask API run-length encoding convention (column-major).
- `v64.py` — V64 one-epoch supervised pilot. New DF2 + only historical FP replay, no Core training.
- `v64_1.py` — V64.1 balanced replay and mask-only refinement; fixed dev, no Core400 tuning.
- `v64_2.py` — Frozen V64.1 balanced weights; resolution-only A/B, development diagnostic.
- `v64_3.py` — Matched training control versus higher mask ROI resolution. Development only.
- `v64_4.py` — Equal-budget fresh-data vs old-data training. Development only; no new FP val training.
- `v65.py` — Fashionpedia official train intake. Read-only sources, no model training or network calls.
- `v65_1.py` — License metadata screening only; no training authorization, no image export.
- `v65_2.py` — Frozen license-screened segmentation pilot; preparation is read-only on source data. GPU stage requires explicit rights/company authorization; never publish automatically.
- `v71.py` — Segmentation-specific read-only gate; output local training manifest, not images.
- `v72.py` — V72: one complete pass over the V71 gated eight-class training corpus.
- `v73.py` — V73: matched-step source mixture comparison on the V71 gated corpus.

## prd31_1126_v79_request_aware_binding_abc

- `v74.py` — Frozen development A/B, not promotion or acceptance; no holdout access.
- `v75.py` — Class-adaptive confidence filtering, development-only; no training or promotion.
- `v76.py` — Class-adaptive confidence filtering, development-only; no training or promotion.
- `v77.py` — Cross-class box and mask duplicate screening, development-only; no training or promotion.
- `v78.py` — Frozen language DEV47, fresh segmentation and binding only; no promotion.
- `v79.py` — Frozen language DEV47, fresh segmentation and binding only; no promotion.

## prd31_1126_v95_pattern_confidence_routing

- `clip_helpers.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v47_clip_regression.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v61_shadow.py` — Frozen pattern candidate, DEV60 regression only; no deployment.
- `v65.py` — Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.
- `v67.py` — Live ROI shadow regression, no production promotion or training.
- `v69_color.py` — V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.
- `v70_color.py` — V70: fixed small-sample color heads; diagnostic only; no holdout image reads.
- `v73_1_data.py` — V71 category-specific dataset gate. No reads from the sealed holdout.
- `v73_category.py` — V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.
- `v74.py` — V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.
- `v85.py` — DEV60 color-only multi-view diagnostic; fixed CLIP and heads, no training.
- `v86.py` — DEV60 pattern-only multi-view diagnostic; fixed CLIP and heads, no training.
- `v89.py` — Pattern balanced ridge reweighting using image-grouped OOF errors, DEV only.
- `v92.py` — Pattern texture fusion vs frozen and refit CLIP-only controls, DEV only.
- `v94.py` — Frozen-prediction conflict routing; no GPU, no confidence scores, no holdout.
- `v95.py` — Frozen V92 head confidence routing; group cross-fit on internal validation, no train or holdout encoding.

## prd31_1126_v98_pattern_clean_label_abc

- `clip_helpers.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v47_clip_regression.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v61_shadow.py` — Frozen pattern candidate, DEV60 regression only; no deployment.
- `v65.py` — Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.
- `v67.py` — Live ROI shadow regression, no production promotion or training.
- `v69_color.py` — V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.
- `v70_color.py` — V70: fixed small-sample color heads; diagnostic only; no holdout image reads.
- `v73_1_data.py` — V71 category-specific dataset gate. No reads from the sealed holdout.
- `v73_category.py` — V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.
- `v74.py` — V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.
- `v85.py` — DEV60 color-only multi-view diagnostic; fixed CLIP and heads, no training.
- `v86.py` — DEV60 pattern-only multi-view diagnostic; fixed CLIP and heads, no training.
- `v89.py` — Pattern balanced ridge reweighting using image-grouped OOF errors, DEV only.
- `v92.py` — Pattern texture fusion vs frozen and refit CLIP-only controls, DEV only.
- `v98.py` — prd31_1126_v98_pattern_clean_label_abc: archived experiment script v98.py.

## prd31_1127_v102_color_expanded_train_abcd

- `clip_helpers.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v102.py` — V102 controlled color training expansion and descriptor fusion; no holdout image access.
- `v47_clip_regression.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v61_shadow.py` — Frozen pattern candidate, DEV60 regression only; no deployment.
- `v65.py` — Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.
- `v67.py` — Live ROI shadow regression, no production promotion or training.
- `v69_color.py` — V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.
- `v70_color.py` — V70: fixed small-sample color heads; diagnostic only; no holdout image reads.
- `v73_1_data.py` — V71 category-specific dataset gate. No reads from the sealed holdout.
- `v73_category.py` — V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.
- `v74.py` — V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.
- `v85.py` — DEV60 color-only multi-view diagnostic; fixed CLIP and heads, no training.
- `v88.py` — Train-only out-of-fold hard-example weighting for frozen CLIP color heads.
- `v91.py` — V91: training-only HSV/Lab descriptor + frozen CLIP, fixed color guard.

## prd31_1127_val200_attr_eval

- `attr_eval.py` — VAL200 four-arm attribute evaluation: GT/predicted ROI crossed with baseline/candidate heads.
- `attr_eval_compat.py` — VAL200 four-arm attribute diagnostic with explicit runtime-drift allowance.
- `common.py` — Shared VAL200 I/O, identity joins, prediction lookup and geometry helpers.
- `frozen_algorithms.py` — Frozen color and pattern classification, feature fusion and guard functions.

## prd31_1127_val200_part_eval

- `common.py` — Shared VAL200 I/O, identity joins, prediction lookup and geometry helpers.
- `frozen_network.py` — Frozen part-localization network construction.
- `part_eval.py` — VAL200 positive-part localization diagnostic with reviewed parent assignments.

## prd31_32_1127_shared_val200

- `shared_val.py` — Shared VAL200 annotation inventory and cluster-aware V142 wrapper. No model calls in audit.

## prd31_32_1127_val200_gt_gate

- `gt_gate.py` — Read-only shared VAL200 GT and provenance diagnostics. No model calls.

## prd31_32_1127_val200_parallel

- `run_eval.py` — Frozen VAL200 diagnostics. No training or tuning. All per-target artifacts stay local.

## prd31_32_1127_val200_review_prep

- `review_prep.py` — Prepare parent-binding review, inspect exact-hit manifest role. Never certify provenance automatically.

## prd31_32_1127_val200_stage2

- `stage2.py` — VAL200 stage 2: freeze new tasks, validate part review, score existing paired Tags. Local data only.

## prd32_1125_v78_binding_ab

- `clip_helpers.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v47_clip_regression.py` — DEV60 expansion, 139 remaining instances. No production release.
- `v61_shadow.py` — Frozen pattern candidate, DEV60 regression only; no deployment.
- `v65.py` — Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.
- `v67.py` — Live ROI shadow regression, no production promotion or training.
- `v69_color.py` — V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.
- `v70_color.py` — V70: fixed small-sample color heads; diagnostic only; no holdout image reads.
- `v73_1_data.py` — V71 category-specific dataset gate. No reads from the sealed holdout.
- `v73_category.py` — V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.
- `v74.py` — V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.
- `v75.py` — V75: fresh segmentation then shared CLIP on anchored and newly matched boxes. Separate GPU environments, sequential stages; not a deployed service.
- `v75_seg/v72_category.py` — Live frozen V64.1A matching to historical ROI; offline CLIP scores, no publish.
- `v77.py` — Geometry-based assignment and candidate clustering for the binding diagnostic.
- `v78.py` — Frozen V76 detections, geometry-only V77 assignment, live CLIP A/B; DEV diagnostic.

## prd32_1125_v89_1_coord_diag

- `v89_1.py` — Coordinate deviation diagnostic; compare actual recorded coordinate conditions.

## prd32_1126_v102_typed_evidence_review_ab

- `v102.py` — DEV40 only, same existing local FP16 endpoint. No reference answers in inference payloads.
- `v103.py` — V103: remove design verification only. Run next to original v102.py.
- `v104.py` — V104: single-pass craft evidence boundary. Run next to original v102.py and v103.py.
- `v105.py` — V105: single-pass concise outfit responses. Run next to original v102.py and v103.py.
- `v106.py` — V106: single-pass coverage-preserving concise outfit responses. Run next to original v102.py and v103.py.
- `v95.py` — DEV40 only, same existing local FP16 endpoint. No reference answers in inference payloads.

## prd32_1126_v95_typed_visual_verify_ab

- `v95.py` — DEV40 only, same existing local FP16 endpoint. No reference answers in inference payloads.

## prd32_1126_v96_tags_copy_ab

- `v96.py` — Matched DEV subset, local FP16 only. No GT in model payload. Not acceptance.

## prd32_1127_v124_structured_design

- `frozen_loader.py` — V111: same marked image, same model, single-pass category-conditioned evidence prompt.
- `frozen_v96.py` — Matched DEV subset, local FP16 only. No GT in model payload. Not acceptance.
- `v124.py` — Structured visible design, historical replay DEV only. No reference labels in request or fusion.

## prd32_1127_v140_recovered_roi_ab

- `v140.py` — 32 recovered ROI targets only; fixed paired full/crop inference; DEV diagnostic.

## prd32_1127_v142_independent_eval

- `frozen_api.py` — Frozen local JSON API contract for the paired visual evaluation.
- `v142.py` — Independent candidate-pool audit and frozen full/ROI paired probe. Local only.

## prd32_new100_fresh_e2e_dev_run_v9

- `FROZEN_V2_PIXEL_SOURCE_DO_NOT_EDIT.py` — PRD 3.2 language-only target localization V2: original image + referring phrase -> ORIGINAL-IMAGE PIXEL bbox.  The inference process NEVER reads previous instance IDs, marked images, masks, boxes, labels, or GT. Results are DEV60 non-blind research only. Evaluation must be performed in a separate process.
- `STAGE1_NEW100_V5_GPU.py` — Run genuine frozen V5 on 100 raw images; this step never reads GT or target boxes. Run with py312 / GPU. Partial results are resumable by SHA256.
- `STAGE2_NEW100_FRESH_LANGUAGE_GPU.py` — Frozen V2 pixel localization prompt/parser on genuinely new NEW100 images. Two live Qwen passes; no old language boxes, V5 candidates, GT or answers used. Separate GPU process from V5 inference. Development only / NOT blind-accepted.
- `STAGE3_NEW100_BIND_CPU.py` — Fuse actual V5 proposals and two live language boxes; no GT ever loaded. This is a PREDECLARED, NEW conservative binder, not the historic V3 runtime.
- `STAGE4_NEW100_QWEN_VQA_GPU.py` — Two predeclared VQA views on stable NEW100 live-language+V5 binding. Primary: full frame with raw language bbox highlighted (not GT bbox). Diagnostic: full frame with selected new V5 mask outlined. NO GT files.
- `common_v9.py` — Common strict-I/O utilities. No labels, target boxes or GT exist in GPU package. PRD3.2 NEW100 V9: Development-only integrated run, NOT an approved blind test.

## prd33_1126_v78_combined_pipeline_regression

- `v78.py` — V60 full visual HTTP pipeline: A default PNG, B PNG level 1, all else frozen.

## prd33_1127_v108_prd31_prediction_bridge

- `frozen_v99/make_v99_cases.py` — Prepare cases for the V99 routing evaluation.
- `frozen_v99/run_v99.py` — Execute and check the frozen V99 routing cases.
- `frozen_v99/v97.py` — Guarded text router and local mock dispatcher; no external actions.
- `frozen_v99/v98.py` — CPU-only candidate. Frozen V97 classifier; target/operation guards; mock interface.
- `frozen_v99/v99.py` — Context-gated fallback and synchronous injectable tool adapter. No production endpoints.
- `integration.py` — V100 transport wrapper; the V99 routing and model are unchanged.
- `prepare_coco.py` — Explicit standard COCO bbox inputs only. Run locally; never upload manifest.
- `v104.py` — Frozen Agent -> loopback OpenAI-compatible VLM, synthetic color-only smoke. No company data, no network other than explicitly enabled local service.
- `v108.py` — V108: use existing local PRD31 predicted boxes; no live detector or oracle fallback.

## prd33_1127_v92_kb_retrieval_gate

- `v92.py` — CPU-only knowledge intake and retrieval evaluation. No network, model, or automatic file discovery.

