# 实验入口索引 / CLI reference

由实际 AST 中的 `add_argument` 提取。动态生成的选项可能未完整列出；实际脚本为准。不是运行授权。请在原始 GPU 目录运行，并先检查输入、环境及输出目录。

## `src/experiments/prd31_1124_v64_4_fresh_data_ab/v64.py`

V64 one-epoch supervised pilot. New DF2 + only historical FP replay, no Core training.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1124_v64_4_fresh_data_ab/v64_1.py`

V64.1 balanced replay and mask-only refinement; fixed dev, no Core400 tuning.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1124_v64_4_fresh_data_ab/v64_2.py`

Frozen V64.1 balanced weights; resolution-only A/B, development diagnostic.

- `--phase choices=['selftest', 'gpu', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1124_v64_4_fresh_data_ab/v64_3.py`

Matched training control versus higher mask ROI resolution. Development only.

- `--phase choices=['selftest', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1124_v64_4_fresh_data_ab/v64_4.py`

Equal-budget fresh-data vs old-data training. Development only; no new FP val training.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v106.py`

Resolution-only pilot on frozen V69; native source pixels, no retraining.

- `--phase choices=['selftest', 'preflight', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v107.py`

Matched native 160/320 continuation pilot. Existing V66 directory; no holdout reads.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v108.py`

Frozen V69 + bounded residual head, ordinary vs dilated context; DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v110.py`

Frozen V69 intermediate feature adaptation, decoder-only versus top-down FPN; DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v111.py`

Matched pretrained ResNet18/34 full-network part-localization pilot. DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--allow-weight-download`
- `--weights18`
- `--weights34`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v112.py`

V111 checkpoint continuation, matched A/B, legacy DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v113.py`

ResNet34 weight continuation from V112 epoch6; fixed epoch9, DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v115.py`

CPU-only audit of frozen development geometry; never trains or reads RGB/holdout images.

- `--phase choices=['selftest', 'audit']`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v116.py`

Train-only manual label audit, CPU. Never decode DEV or holdout images.

- `--phase choices=['selftest', 'audit']`
- `--confirm-data-authorization`
- `--confirm-review-export`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v117.py`

CPU-only supervision audit. No image reads, model training, label edits or holdout decoding.

- `--phase choices=['selftest', 'audit']`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v118.py`

Matched V69 continuation: focal+dice vs focal+dice + soft box GIoU. DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v119.py`

V119: direct class-specific center/box detector pilot; frozen V69 features, DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v121.py`

Controlled V119 direct-detector feature unfreeze pilot. DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v121_reference.py`

V119: direct class-specific center/box detector pilot; frozen V69 features, DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v123.py`

Controlled stride-4 vs stride-2 FPN part detector pilot. DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v123_reference.py`

V119: direct class-specific center/box detector pilot; frozen V69 features, DEV only.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v124.py`

Train-only parent geometry / low-resolution visual box regression; locked DEV908.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66.py`

V66 supervised part localization pilot, positive-only queries on geometric parent proposals.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_1.py`

Read-only V66 checkpoint replay and threshold diagnostic on frozen Dev.

- `--phase choices=['selftest', 'eval', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_2.py`

Controlled loss ablation on the frozen V66 dataset; no production promotion.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_3.py`

V66.3 controlled 160->320 resolution diagnostic; original files remain read-only.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_4.py`

Matched ResNet18 initialization pilot. Frozen V66 data, independent output.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--allow-weight-download`
- `--weights`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_5.py`

V66.5: warm-start diagnostic, frozen V66 data, independent output.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_6.py`

V66.6: matched warm-start mask vs joint mask/box supervision.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_7.py`

Read-only V66.7 component and parent-boundary diagnostic on frozen positive Dev.

- `--phase choices=['selftest', 'eval', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v66_gt_audit.py`

Read-only, model-blind GT audit of 48 frozen Dev queries.

- `--phase choices=['selftest', 'prepare', 'pack']`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v68.py`

Authorized expanded positive-only localization training; sealed holdout not decoded.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--confirm-data-authorization`
- `--allow-live-gpu`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v69.py`

Equal-step continuation pilot; only sampling weights differ, no holdout access.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v83.py`

Matched one-epoch sampling pilot; legacy DEV only; no model-service changes.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1124_v66_part_localization_pilot/v83_resume.py`

Matched one-epoch sampling pilot; legacy DEV only; no model-service changes.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v64.py`

V64 one-epoch supervised pilot. New DF2 + only historical FP replay, no Core training.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v64_1.py`

V64.1 balanced replay and mask-only refinement; fixed dev, no Core400 tuning.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v64_2.py`

Frozen V64.1 balanced weights; resolution-only A/B, development diagnostic.

- `--phase choices=['selftest', 'gpu', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v64_3.py`

Matched training control versus higher mask ROI resolution. Development only.

- `--phase choices=['selftest', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v64_4.py`

Equal-budget fresh-data vs old-data training. Development only; no new FP val training.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v65.py`

Fashionpedia official train intake. Read-only sources, no model training or network calls.

- `--phase choices=['selftest', 'audit', 'pack']`
- `--workspace`
- `--annotation`
- `--image-root`
- `--image-zip`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v65_1.py`

License metadata screening only; no training authorization, no image export.

- `--phase choices=['selftest', 'audit', 'pack']`
- `--workspace`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v65_2.py`

Frozen license-screened segmentation pilot; preparation is read-only on source data.
GPU stage requires explicit rights/company authorization; never publish automatically.

- `--phase choices=['selftest', 'prepare', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v71.py`

Segmentation-specific read-only gate; output local training manifest, not images.

- `--phase choices=['selftest', 'audit', 'pack']`
- `--workspace`
- `--confirm-data-authorization`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v72.py`

V72: one complete pass over the V71 gated eight-class training corpus.

- `--phase choices=['selftest', 'train', 'pack']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1125_v71_seg_expansion_gate/v73.py`

V73: matched-step source mixture comparison on the V71 gated corpus.

- `--phase choices=['selftest', 'train', 'pack']`
- `--arm choices=['A', 'B']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v79_request_aware_binding_abc/v74.py`

Frozen development A/B, not promotion or acceptance; no holdout access.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v79_request_aware_binding_abc/v75.py`

Class-adaptive confidence filtering, development-only; no training or promotion.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v79_request_aware_binding_abc/v76.py`

Class-adaptive confidence filtering, development-only; no training or promotion.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v79_request_aware_binding_abc/v77.py`

Cross-class box and mask duplicate screening, development-only; no training or promotion.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v79_request_aware_binding_abc/v78.py`

Frozen language DEV47, fresh segmentation and binding only; no promotion.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v79_request_aware_binding_abc/v79.py`

Frozen language DEV47, fresh segmentation and binding only; no promotion.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--workspace`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v47_clip_regression.py`

DEV60 expansion, 139 remaining instances. No production release.

- `--phase choices=['selftest', 'preflight', 'gpu', 'score', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v61_shadow.py`

Frozen pattern candidate, DEV60 regression only; no deployment.

- `--phase choices=['selftest', 'gpu', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v65.py`

Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v67.py`

Live ROI shadow regression, no production promotion or training.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v69_color.py`

V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.

- `--phase choices=['selftest', 'audit', 'pack']`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v70_color.py`

V70: fixed small-sample color heads; diagnostic only; no holdout image reads.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v73_category.py`

V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v74.py`

V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v85.py`

DEV60 color-only multi-view diagnostic; fixed CLIP and heads, no training.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v86.py`

DEV60 pattern-only multi-view diagnostic; fixed CLIP and heads, no training.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v89.py`

Pattern balanced ridge reweighting using image-grouped OOF errors, DEV only.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v92.py`

Pattern texture fusion vs frozen and refit CLIP-only controls, DEV only.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v94.py`

Frozen-prediction conflict routing; no GPU, no confidence scores, no holdout.

- `--phase choices=['selftest', 'preflight', 'replay']`
- `--plan`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v95_pattern_confidence_routing/v95.py`

Frozen V92 head confidence routing; group cross-fit on internal validation, no train or holdout encoding.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v47_clip_regression.py`

DEV60 expansion, 139 remaining instances. No production release.

- `--phase choices=['selftest', 'preflight', 'gpu', 'score', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v61_shadow.py`

Frozen pattern candidate, DEV60 regression only; no deployment.

- `--phase choices=['selftest', 'gpu', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v65.py`

Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v67.py`

Live ROI shadow regression, no production promotion or training.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v69_color.py`

V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.

- `--phase choices=['selftest', 'audit', 'pack']`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v70_color.py`

V70: fixed small-sample color heads; diagnostic only; no holdout image reads.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v73_category.py`

V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v74.py`

V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v85.py`

DEV60 color-only multi-view diagnostic; fixed CLIP and heads, no training.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v86.py`

DEV60 pattern-only multi-view diagnostic; fixed CLIP and heads, no training.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v89.py`

Pattern balanced ridge reweighting using image-grouped OOF errors, DEV only.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v92.py`

Pattern texture fusion vs frozen and refit CLIP-only controls, DEV only.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1126_v98_pattern_clean_label_abc/v98.py`

prd31_1126_v98_pattern_clean_label_abc: archived experiment script v98.py.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v102.py`

V102 controlled color training expansion and descriptor fusion; no holdout image access.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--source-root`
- `--clip-model`
- `--confirm-data-authorization`
- `--allow-live-gpu`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v47_clip_regression.py`

DEV60 expansion, 139 remaining instances. No production release.

- `--phase choices=['selftest', 'preflight', 'gpu', 'score', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v61_shadow.py`

Frozen pattern candidate, DEV60 regression only; no deployment.

- `--phase choices=['selftest', 'gpu', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v65.py`

Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v67.py`

Live ROI shadow regression, no production promotion or training.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v69_color.py`

V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.

- `--phase choices=['selftest', 'audit', 'pack']`
- `--confirm-data-authorization`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v70_color.py`

V70: fixed small-sample color heads; diagnostic only; no holdout image reads.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v73_category.py`

V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v74.py`

V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v85.py`

DEV60 color-only multi-view diagnostic; fixed CLIP and heads, no training.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--clip-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v88.py`

Train-only out-of-fold hard-example weighting for frozen CLIP color heads.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--source-root`
- `--clip-model`
- `--confirm-data-authorization`
- `--allow-live-gpu`

## `src/experiments/prd31_1127_v102_color_expanded_train_abcd/v91.py`

V91: training-only HSV/Lab descriptor + frozen CLIP, fixed color guard.

- `--phase choices=['selftest', 'preflight', 'train']`
- `--source-root`
- `--clip-model`
- `--confirm-data-authorization`
- `--allow-live-gpu`

## `src/experiments/prd31_1127_val200_attr_eval/attr_eval.py`

VAL200 four-arm attribute evaluation: GT/predicted ROI crossed with baseline/candidate heads.

- `--phase choices=['selftest', 'run', 'score']`
- `--workspace`
- `--device choices=['cpu', 'cuda']`
- `--threads`
- `--clip-model`
- `--review`
- `--confirm-review`
- `--confirm-data-authorization`

## `src/experiments/prd31_1127_val200_attr_eval/attr_eval_compat.py`

VAL200 four-arm attribute diagnostic with explicit runtime-drift allowance.

- `--phase choices=['selftest', 'run', 'score']`
- `--workspace`
- `--device choices=['cpu', 'cuda']`
- `--threads`
- `--clip-model`
- `--review`
- `--confirm-review`
- `--confirm-data-authorization`
- `--allow-env-drift-diagnostic`

## `src/experiments/prd31_1127_val200_part_eval/part_eval.py`

VAL200 positive-part localization diagnostic with reviewed parent assignments.

- `--phase choices=['selftest', 'run']`
- `--workspace`
- `--device choices=['cpu', 'cuda']`
- `--threads`
- `--checkpoint`
- `--review`
- `--confirm-review`
- `--confirm-data-authorization`

## `src/experiments/prd31_32_1127_shared_val200/shared_val.py`

Shared VAL200 annotation inventory and cluster-aware V142 wrapper. No model calls in audit.

- `--phase choices=['selftest', 'audit', 'lock-reference', 'live', 'score']`
- `--v142-root`
- `--annotations`
- `--result-dir`
- `--review`
- `--confirm-data-authorization`
- `--confirm-blind-review`
- `--confirm-holdout-unexposed`
- `--confirm-local-model`

## `src/experiments/prd31_32_1127_val200_gt_gate/gt_gate.py`

Read-only shared VAL200 GT and provenance diagnostics. No model calls.

- `--phase choices=['selftest', 'audit']`
- `--workspace`
- `--v142-root`
- `--annotations`
- `--result-dir`
- `--confirm-data-authorization`

## `src/experiments/prd31_32_1127_val200_parallel/run_eval.py`

Frozen VAL200 diagnostics. No training or tuning. All per-target artifacts stay local.

- `--phase choices=['selftest', 'seg', 'tags']`
- `--workspace`
- `--device`
- `--threads`
- `--timeout`
- `--confirm-data-authorization`
- `--confirm-local-model`
- `--confirm-holdout-unexposed`

## `src/experiments/prd31_32_1127_val200_review_prep/review_prep.py`

Prepare parent-binding review, inspect exact-hit manifest role. Never certify provenance automatically.

- `--phase choices=['selftest', 'prepare']`
- `--workspace`
- `--confirm-data-authorization`

## `src/experiments/prd31_32_1127_val200_stage2/stage2.py`

VAL200 stage 2: freeze new tasks, validate part review, score existing paired Tags. Local data only.

- `--phase choices=['selftest', 'prepare', 'lock-parts', 'score-tags', 'live-vqa', 'live-copy', 'score-vqa', 'score-copy']`
- `--workspace`
- `--review`
- `--confirm-data-authorization`
- `--confirm-review`
- `--confirm-local-model`
- `--timeout`

## `src/experiments/prd32_1125_v78_binding_ab/v47_clip_regression.py`

DEV60 expansion, 139 remaining instances. No production release.

- `--phase choices=['selftest', 'preflight', 'gpu', 'score', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd32_1125_v78_binding_ab/v61_shadow.py`

Frozen pattern candidate, DEV60 regression only; no deployment.

- `--phase choices=['selftest', 'gpu', 'pack']`
- `--clip-model`
- `--allow-live-gpu`

## `src/experiments/prd32_1125_v78_binding_ab/v65.py`

Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd32_1125_v78_binding_ab/v67.py`

Live ROI shadow regression, no production promotion or training.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd32_1125_v78_binding_ab/v69_color.py`

V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels.

- `--phase choices=['selftest', 'audit', 'pack']`
- `--confirm-data-authorization`

## `src/experiments/prd32_1125_v78_binding_ab/v70_color.py`

V70: fixed small-sample color heads; diagnostic only; no holdout image reads.

- `--phase choices=['selftest', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--confirm-review`
- `--clip-model`

## `src/experiments/prd32_1125_v78_binding_ab/v73_category.py`

V73 frozen CLIP category head; historical ROI diagnostic, not acceptance.

- `--phase choices=['selftest', 'preflight', 'train', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd32_1125_v78_binding_ab/v74.py`

V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd32_1125_v78_binding_ab/v75.py`

V75: fresh segmentation then shared CLIP on anchored and newly matched boxes.
Separate GPU environments, sequential stages; not a deployed service.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd32_1125_v78_binding_ab/v75_seg/v72_category.py`

Live frozen V64.1A matching to historical ROI; offline CLIP scores, no publish.

- `--phase choices=['selftest', 'preflight', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`

## `src/experiments/prd32_1125_v78_binding_ab/v78.py`

Frozen V76 detections, geometry-only V77 assignment, live CLIP A/B; DEV diagnostic.

- `--phase choices=['selftest', 'live', 'pack']`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--clip-model`

## `src/experiments/prd32_1125_v89_1_coord_diag/v89_1.py`

Coordinate deviation diagnostic; compare actual recorded coordinate conditions.

- `--phase choices=['selftest', 'diagnose']`
- `--workspace`

## `src/experiments/prd32_1126_v102_typed_evidence_review_ab/v102.py`

DEV40 only, same existing local FP16 endpoint. No reference answers in inference payloads.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--timeout`

## `src/experiments/prd32_1126_v102_typed_evidence_review_ab/v103.py`

V103: remove design verification only. Run next to original v102.py.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--timeout`

## `src/experiments/prd32_1126_v102_typed_evidence_review_ab/v104.py`

V104: single-pass craft evidence boundary. Run next to original v102.py and v103.py.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--timeout`

## `src/experiments/prd32_1126_v102_typed_evidence_review_ab/v105.py`

V105: single-pass concise outfit responses. Run next to original v102.py and v103.py.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--timeout`

## `src/experiments/prd32_1126_v102_typed_evidence_review_ab/v106.py`

V106: single-pass coverage-preserving concise outfit responses. Run next to original v102.py and v103.py.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--timeout`

## `src/experiments/prd32_1126_v102_typed_evidence_review_ab/v95.py`

DEV40 only, same existing local FP16 endpoint. No reference answers in inference payloads.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--timeout`

## `src/experiments/prd32_1126_v95_typed_visual_verify_ab/v95.py`

DEV40 only, same existing local FP16 endpoint. No reference answers in inference payloads.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--timeout`

## `src/experiments/prd32_1126_v96_tags_copy_ab/v96.py`

Matched DEV subset, local FP16 only. No GT in model payload. Not acceptance.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--timeout`

## `src/experiments/prd32_1127_v124_structured_design/frozen_loader.py`

V111: same marked image, same model, single-pass category-conditioned evidence prompt.

- `--phase choices=['selftest', 'preflight', 'live', 'score']`
- `--source`
- `--scores`
- `--out`
- `--review`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--timeout`

## `src/experiments/prd32_1127_v124_structured_design/frozen_v96.py`

Matched DEV subset, local FP16 only. No GT in model payload. Not acceptance.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--timeout`

## `src/experiments/prd32_1127_v124_structured_design/v124.py`

Structured visible design, historical replay DEV only. No reference labels in request or fusion.

- `--phase choices=['selftest', 'preflight', 'live', 'score']`
- `--source`
- `--out`
- `--result-dir`
- `--review`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--confirm-data-authorization`
- `--timeout`

## `src/experiments/prd32_1127_v140_recovered_roi_ab/v140.py`

32 recovered ROI targets only; fixed paired full/crop inference; DEV diagnostic.

- `--phase choices=['selftest', 'preflight', 'live', 'score']`
- `--v139-dir`
- `--v134-dir`
- `--v125-dir`
- `--out`
- `--result-dir`
- `--review`
- `--confirm-data-authorization`
- `--confirm-local-model`
- `--timeout`

## `src/experiments/prd32_1127_v142_independent_eval/v142.py`

Independent candidate-pool audit and frozen full/ROI paired probe. Local only.

- `--phase choices=['selftest', 'audit', 'prepare', 'lock-reference', 'live', 'score']`
- `--review`
- `--timeout`

## `src/experiments/prd32_new100_fresh_e2e_dev_run_v9/FROZEN_V2_PIXEL_SOURCE_DO_NOT_EDIT.py`

PRD 3.2 language-only target localization V2: original image + referring phrase -> ORIGINAL-IMAGE PIXEL bbox.

The inference process NEVER reads previous instance IDs, marked images, masks, boxes, labels, or GT.
Results are DEV60 non-blind research only. Evaluation must be performed in a separate process.

- `--self-test`
- `--check`
- `--smoke`
- `--run`
- `--model-dir`
- `--output-dir`
- `--repeats`
- `--seed`
- `--gpu-memory-utilization`
- `--max-model-len`

## `src/experiments/prd32_new100_fresh_e2e_dev_run_v9/STAGE1_NEW100_V5_GPU.py`

Run genuine frozen V5 on 100 raw images; this step never reads GT or target boxes.
Run with py312 / GPU. Partial results are resumable by SHA256.

- `--limit`

## `src/experiments/prd32_new100_fresh_e2e_dev_run_v9/STAGE2_NEW100_FRESH_LANGUAGE_GPU.py`

Frozen V2 pixel localization prompt/parser on genuinely new NEW100 images.
Two live Qwen passes; no old language boxes, V5 candidates, GT or answers used.
Separate GPU process from V5 inference. Development only / NOT blind-accepted.

- `--limit`

## `src/experiments/prd32_new100_fresh_e2e_dev_run_v9/STAGE3_NEW100_BIND_CPU.py`

Fuse actual V5 proposals and two live language boxes; no GT ever loaded.
This is a PREDECLARED, NEW conservative binder, not the historic V3 runtime.

- `--selftest`
- `--check`
- `--run`

## `src/experiments/prd32_new100_fresh_e2e_dev_run_v9/STAGE4_NEW100_QWEN_VQA_GPU.py`

Two predeclared VQA views on stable NEW100 live-language+V5 binding.
Primary: full frame with raw language bbox highlighted (not GT bbox).
Diagnostic: full frame with selected new V5 mask outlined. NO GT files.

- `--limit`

## `src/experiments/prd33_1126_v78_combined_pipeline_regression/v78.py`

V60 full visual HTTP pipeline: A default PNG, B PNG level 1, all else frozen.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--workspace`
- `--model`
- `--timeout`

## `src/experiments/prd33_1127_v108_prd31_prediction_bridge/frozen_v99/v97.py`

Guarded text router and local mock dispatcher; no external actions.

- `--output`

## `src/experiments/prd33_1127_v108_prd31_prediction_bridge/prepare_coco.py`

Explicit standard COCO bbox inputs only. Run locally; never upload manifest.

- `--annotations`
- `--predictions`
- `--image-root`
- `--out`
- `--score`
- `--max-cases`

## `src/experiments/prd33_1127_v108_prd31_prediction_bridge/v104.py`

Frozen Agent -> loopback OpenAI-compatible VLM, synthetic color-only smoke.
No company data, no network other than explicitly enabled local service.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--timeout`

## `src/experiments/prd33_1127_v108_prd31_prediction_bridge/v108.py`

V108: use existing local PRD31 predicted boxes; no live detector or oracle fallback.

- `--phase choices=['selftest', 'preflight', 'live']`
- `--manifest`
- `--confirm-local-model`
- `--allow-live-gpu`
- `--timeout`

## `src/experiments/prd33_1127_v92_kb_retrieval_gate/v92.py`

CPU-only knowledge intake and retrieval evaluation. No network, model, or automatic file discovery.

- `--phase choices=['demo', 'approved', 'selftest']`
- `--corpus`
- `--queries`
- `--confirm-source-authorization`
- `--confirm-query-authorization`
- `--output-dir`

