# VitaSense model selection (research, 2026-11-16; updated 2026-11-17)

> **Status 2026-11-17.** The Qwen3-VL verifier and MLX were removed entirely. Sections 1 and 5 (VLM benchmark, Qwen3.5/Gemma/FastVLM research, mlx-vlm speed tricks, VLM harness) are **historical** and kept only for the record; no VLM is loaded by the pipeline. Alerts are verified by `scenarios/verifier.py` (persistence, evidence crops, specialist agreement, zero-shot OpenCLIP margin vs hard negatives, optional probe). Current stack: YOLO11s + ByteTrack, OpenCLIP ViT-B-32 (openai), specialists, EfficientAT audio, YuNet/SFace faces. Section 7 (round 2) is the current CLIP/YOLO benchmark and keeps `ViT-B-32`/`openai` and `yolo11s`; sections 2-4 are research notes that still apply (tracker, detector, system latency).

Target: M1, 8 GB unified memory, UI + models < ~6 GB. Stack when this was written: YOLO11s (+ specialists) @5 fps, ByteTrack, CLIP ViT-B-32, MLX Qwen3-VL-4B-Instruct-4bit (~8 s/verdict, ~3.1 GB; since removed).

Evidence caveat: the web search tool returned summaries; numbers marked (vendor) are self-reported, (3rd) are blogs/community. Nothing in sections 1-6 was run locally; section 7 was. Items marked UNVERIFIED must be checked before relying on them.

## 1. VLM (verifier) - HISTORICAL, VLM removed

| Model | MLX repo (mlx-community) | 4-bit size | Video | Grounding | Reported scores | Fit on 8 GB |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B-Instruct (current) | Qwen3-VL-4B-Instruct-4bit | ~3 GB | yes | yes | model card gave no readable scores (https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | yes (3.1 GB measured) |
| **Qwen3.5-4B** (Feb 2026, natively multimodal, Gated DeltaNet hybrid, Apache) | `Qwen3.5-4B-MLX-4bit` (2.9 GB, 5.3 bpw) https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit | 2.9 GB | yes (2 fps default) | RefCOCO 88.1 | VideoMME 76.9 (83.5 w/ subs), MMMU 77.6, OCRBench 85.0, HallusionBench 65.0 (vendor, https://huggingface.co/Qwen/Qwen3.5-4B) | yes. Thinking ON by default: must disable (`enable_thinking=False`) or latency explodes |
| **Qwen3.5-2B** | `Qwen3.5-2B-MLX-4bit` (1.6 GB) https://huggingface.co/mlx-community/Qwen3.5-2B-MLX-4bit | 1.6 GB | yes | RefCOCO 84.3 | VideoMME 69.0, MMMU 64.2, OCRBench 85.4, Hallusion 51.3 (non-thinking; https://huggingface.co/Qwen/Qwen3.5-2B). Card says use for prototyping/fine-tuning; thinking loops | yes, ~2x faster candidate; likely a cheap first-stage filter |
| Qwen3.5-9B | `Qwen3.5-9B-MLX-4bit` | ~5-6.5 GB (3rd) | yes | yes | strongest of family | NO (blows budget) |
| Qwen3.6 (Apr 2026) | only 35B-A3B and 27B found | huge | yes | | https://officechai.com/ai/qwen3-6-35b-a3b-benchmarks/ | NO; no sub-10B Qwen3.6 VL found (a "3.6 7B" listing is unverified) |
| **Gemma 4 E4B-it** (4.5B effective / 8B w/ embeddings, Apache) | `gemma-4-e4b-it-4bit` https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit (mlx-vlm >= 0.4.3) | ~5+ GB on disk (8B params w/ PLE) | frames only, <=60 s @1 fps; also audio | not documented | MMMU-Pro 52.6, OmniDocBench edit dist 0.181 (https://huggingface.co/google/gemma-4-E4B-it). Community: 9-13 tok/s and ~8 GB peak on 16 GB M1 (3rd, https://omlx.ai/benchmarks/kmukgv23) | NO for E4B (~8 GB peak). Too heavy |
| Gemma 4 E2B-it | `gemma-4-e2b-it-4bit` (name UNVERIFIED) | | frames | | M1 8 GB: ~21.8 tok/s, 4.4 GB peak at 4k ctx (3rd, omlx.ai) | marginal: 4.4 GB peak leaves little room |
| FastVLM 0.5B/1.5B (Apple, CVPR25) | Apple publishes MLX + CoreML checkpoints (https://machinelearning.apple.com/research/fastvlm-efficient-vision-encoding) | 0.4-1 GB | image only | no | 85x faster TTFT than LLaVA-OV at 1152px, benchmarked on M1 (vendor). No VideoMME/surveillance numbers found | yes; best TTFT for hi-res small objects, weaker reasoning |
| LFM2.5-VL 450M / 1.6B (Liquid) | MLX builds exist (3rd) | 0.3-1 GB | image | partial | MMMU 32.7 (450M), 40.6 (1.6B); 450M ~240 ms/image on MLX (3rd, unverified) (https://huggingface.co/LiquidAI/LFM2.5-VL-450M) | yes; too weak for reasoning, possible pre-filter |
| InternVL3.5-2B | not confirmed | ~1.5 GB | video | yes | MMMU 51.8 (https://arxiv.org/html/2511.23404v1, via LFM2 report) | fits; MLX support UNVERIFIED |
| SmolVLM2-2.2B | exists | ~1.5 GB | video | no | MMMU 41.6 | fits; weaker than Qwen3.5-2B on every number found |
| MiniCPM-V 4.x, Moondream, Florence-2, PaliGemma, Ovis | not researched in depth (no usable numbers returned) | | | | | not recommended without evidence |

Key finding: Qwen3.5-4B beats the numbers one expects of Qwen3-VL-4B on documented benchmarks and is the same size class (4B, 2.9 GB). It also is the native video model with RefCOCO grounding. Whether it beats Qwen3-VL-4B on YOUR night/IR small-object clips is unknown; scores are vendor-reported.

### Speed techniques for mlx-vlm (ordered by expected payoff)
1. Cut visual tokens: set `min_pixels`/`max_pixels` on the processor (Qwen family uses 28x28 px per token after merge; 3 frames at ~448x448 ~ 250 tokens each). Crop to the track bbox + margin (you already store crops) instead of full frames: fewer tokens AND better small-object detail. Biggest, free win.
2. Cap `max_tokens` (~48-64) and demand compact JSON (`{"v":"yes|no","c":0-1,"r":"<12 words"}`); decode is ~10-20 tok/s on M1, so every output token costs ~60-100 ms.
3. Disable thinking for Qwen3.5 (`enable_thinking=False` in chat template kwargs).
4. Static-prefix KV cache: put the long system/scenario prompt first, image last. vllm-mlx (built on mlx-vlm) documents multimodal prefix caching with vision-embedding reuse and text prefix cache 5.8x on shared prefixes, M4 Max, self-reported (https://arxiv.org/html/2601.19139). Plain mlx-vlm: reuse `prompt_cache` for the shared text prefix (verify API in the installed version). Cached image hits only help if the same image is re-asked (e.g. several scenarios on one contact sheet: ask once with a multi-question prompt instead).
5. Batch the scenario questions per contact sheet into one call (vision encoder + prefill paid once).
6. Quantisation: 4-bit is the sane default; 8-bit of the 2B (~2.5 GB) may beat 4-bit of the 4B on speed at equal memory; test mixed (vision tower 8-bit, LLM 4-bit) only if accuracy drops.
7. Speculative decoding: found no evidence for mlx-vlm VLM support; skip.
8. Structured output: no constrained-decoding support found for mlx-vlm; use a strict prompt + `json` parse with retry, or `outlines` only if proven on MLX (UNVERIFIED).
9. Two-stage cascade: Qwen3.5-2B (or FastVLM) first, escalate only uncertain (confidence 0.3-0.8) or high-severity alerts (fire, weapon) to 4B.
10. llama.cpp/Metal: sources say MLX is faster on decode but has weaker prefill than llama.cpp (3rd, https://yage.ai/share/mlx-apple-silicon-en-20260331.html); stay on MLX unless prefill dominates.

### Ranked VLM benchmark picks
1. Qwen3.5-4B-MLX-4bit, non-thinking (same memory, best documented scores, video+grounding).
2. Qwen3.5-2B-MLX-4bit (speed: expect roughly 1.5-2x faster; test accuracy loss; also as cascade stage 1).
3. FastVLM-1.5B (MLX) as speed/small-object-resolution wildcard; or Gemma 4 E2B if you want a different model family for ensemble disagreement. Skip Gemma 4 E4B and Qwen3.5-9B (memory).

## 2. Tracker

| Tracker | MOT17 HOTA | DanceTrack HOTA | Notes / availability |
|---|---|---|---|
| ByteTrack | 60.1-63.1 | 47.7-53.3 | Ultralytics built-in, cheapest, no ReID/CMC |
| BoT-SORT | 63.7-65.0 | n/a | Ultralytics built-in; `gmc_method: none` for static cams; `with_reid` optional |
| OC-SORT | 61.9-63.2 | 54.6-55.1 | Ultralytics built-in (`ocsort.yaml`); observation-centric re-update, good for occlusion |
| Deep OC-SORT | | | Ultralytics built-in (`deepocsort.yaml`), needs ReID |
| Hybrid-SORT | 63.6 | 62.2 (65.7 w/ ReID) | boxmot |
| BoostTrack++ | 66.6 (MOT20 66.4) | not reported | boxmot / motcpp (C++) |
| StrongSORT, McByte, SAM2 track | | | heavy (ReID or segmentation), not for 8 GB shared w/ VLM |

Sources: Ultralytics track docs https://docs.ultralytics.com/modes/track/ (lists botsort, bytetrack, ocsort, deepocsort, FastTracker, TrackTrack; TrackTrack is now the default when none given); numbers from https://arxiv.org/pdf/2308.00783 (Hybrid-SORT), https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/multi-object-tracking-deepsort-bytetrack-ocsort. Numbers vary by detector and split, so treat as indicative only. No CPU/MPS FPS data found; association cost is milliseconds vs the detector, so ReID is the real cost.

Recommendation: an upgrade is cheap and low-risk because Ultralytics ships the alternatives behind a YAML switch, no new dependency. Benchmark (a) `ocsort.yaml` (best occlusion-recovery for the price, no ReID) and (b) `botsort.yaml` with `gmc_method: none`, `with_reid: false` then `true` with `model: auto` (cost minimal per docs). Optionally `tracktrack.yaml` since it is the new Ultralytics default (no independent numbers found). Metric: ID switches / fragmentation on the demo forklift-person and loitering clips, since MOT HOTA is pedestrian-centric. Fixed cameras mean camera-motion compensation is pointless.

## 3. Detector, open-vocab, text search

| Model | COCO AP50:95 | T4 TRT FP16 ms | Notes |
|---|---|---|---|
| YOLO11s (current) | ~47 (UNVERIFIED here) | | baseline |
| YOLO26s | 48.6 (47.8 e2e) | 2.5; CPU ONNX 87 ms | Jan 2026; NMS-free option, STAL small-target label assignment, CoreML export (https://docs.ultralytics.com/models/yolo26/) |
| YOLO26m | 53.1 | 4.7 | |
| RF-DETR S / M | 53.0 / 54.7 | 3.5 / 4.4 | Roboflow numbers (https://github.com/roboflow/rf-detr/blob/develop/docs/learn/benchmarks.md); community says slower than D-FINE-L (https://github.com/roboflow/rf-detr/issues/1043); no AP-small reported; transformer on MPS/CoreML is riskier |
| D-FINE S / M | 50.6 / 55.0 | 3.5 / 5.4 | same caveat |

CoreML: Ultralytics documents `model.export(format="coreml", quantize=8)`; YOLO26n on iPhone 17 Pro 3.8 ms ANE vs 9.1 ms CPU (https://docs.ultralytics.com/integrations/coreml). No M1 YOLO26s numbers found, measure locally.

**Superseded by section 7.3:** the local benchmark kept yolo11s (yolo26s is 14% slower for +1.3/+1.6 pts recall). Original desk-research verdict follows. Verdict: switch candidate = YOLO26s (CoreML, FP16/int8) vs YOLO11s. Same ecosystem, tracker integration unchanged, NMS-free simplifies export, STAL targets exactly your small-object problem. Do not move to DETR families on an 8 GB Mac: no evidence of M1 advantage, riskier export. Check licence: Ultralytics is AGPL-3.0 (same as today).

Open-vocabulary: YOLOE-26 (needs ultralytics >= 8.4.0; text, visual-prompt and prompt-free modes; YOLOE-26x LVIS 40.6 text / 38.5 visual; uses MobileCLIP2 text encoder) https://docs.ultralytics.com/models/yoloe. YOLO-World-L 32.5 LVIS AP at ~52 FPS vs Grounding-DINO-T 27.4 AP at 1.5 FPS, 172M params (3rd). Use YOLOE-26 (s/m) with text prompts for package, smoke, door, helmet/vest gaps as a candidate generator; Grounding-DINO/OWLv2 too slow/large for 8 GB continuous use (OWLv2 numbers not found). Expect weak small-object/IR performance; validate per class on your clips and prefer fine-tuned specialists where you have data.

CLIP alternatives: MobileCLIP2 (Apple): S2 77.2% IN-1k zero-shot, 3.6+3.3 ms image+text (device unnamed) https://machinelearning.apple.com/research/mobileclip2 ; B 10.4 ms. **Superseded by section 7.1-7.2:** MobileCLIP2 is not faster on MPS and ViT-B-32 openai was kept. Candidate replacement for ViT-B-32 (available in open_clip via `timm/MobileCLIP2-B-OpenCLIP`); licence apple-amlr, check. SigLIP2-B/32 for accuracy. No M1 latency comparison found; benchmark retrieval recall@k on your own captions. Re-embedding the index is required on any switch.

## 4. System-level latency
- Motion gating: skip detection when frame diff is below threshold on fixed cameras; run detector on ROI/at 1-2 fps in idle and 5 fps when motion; biggest wall-clock win.
- Decode: use VideoToolbox (`ffmpeg -hwaccel videotoolbox` / PyAV hwaccel) and seek/skip frames at decode (`-vf fps=5`), not post-decode. (From general knowledge, not verified by search.)
- CoreML (ANE) for the detector remains an option; ANE+GPU concurrency is the practical parallelism on M1. Batch detector frames from multiple clips rather than one at a time.
- (Historical) VLM-related advice, such as running the VLM only after rule hits, no longer applies: the lightweight verifier runs on cached embeddings.

## 5. Local benchmark plan (VLM harness part is historical)
Data: `demo_lancedb/candidates.json` (351 groups) and `demo_lancedb/verdicts.json` (304 cached Qwen3-VL-4B verdicts: keys `video|scenario|hash`; fields verdict, confidence, reason, evidence_paths, sheet_path). Reuse the same sheets/evidence frames so only the model changes. Do not touch the live lake; read-only copy.

VLM harness (one script, loop over model ids, each in a fresh process):
1. Per model: load time, per-call latency p50/p95 (excluding warmup), tokens generated, `mx.get_peak_memory()` and `mx.get_active_memory()`, RSS (`psutil`), swap delta (`vm_stat`).
2. Agreement with cached verdicts: accuracy, Cohen kappa, confusion matrix per scenario, with an extra human-labelled subset (50-100 groups, stratified by scenario incl. negatives) as ground truth, since the cached Qwen3-VL verdicts are not truth. Report where each model disagrees and who is right.
3. Variants for the winner: image resolution (max_pixels sweep), crop vs sheet, thinking off, max_tokens 48/96, prompt-prefix caching, batched multi-scenario prompt. Pick the latency/accuracy knee.
4. Pass criteria: peak < 4.5 GB with UI running; p50 < 4 s; agreement/accuracy not worse than current by > 2 points; JSON parse failure < 1%.
Tracker: run ByteTrack/OC-SORT/BoT-SORT(+ReID) on the same clips with the same detector; count ID switches, track fragments, per-frame ms; manual review of forklift/loitering clips.
Detector: YOLO11s vs YOLO26s (PyTorch MPS vs CoreML int8/FP16): ms/frame, recall at small box sizes (< 32 px) on labelled frames, peak memory, alert agreement downstream.
Search: CLIP B-32 vs MobileCLIP2-S2/B vs SigLIP2-B/32 recall@5 on 30-50 text queries over indexed keyframes; encoder ms.

## 6. Risks (VLM-specific items are historical)
- Vendor-reported scores may not transfer to dark/IR small-object CCTV; benchmark locally.
- mlx-vlm Qwen3.5 support needed a fix branch for conversions (model card note); pin versions (>= current mlx-vlm release) and test.
- Qwen3.5 thinking mode and 2B thinking loops can blow latency.
- Ultralytics (AGPL), YOLOE/YOLO-World licence implications for any distribution.
- A CLIP model swap invalidates the lake embeddings and the verifier cache (and the calibrated thresholds in `verifier_cal.json`).

## 7. Round 2: VLM removed, CLIP/YOLO benchmark (2026-11-17) - CURRENT

Outcome: keep OpenCLIP `ViT-B-32` / `openai` (env `VITASENSE_CLIP_MODEL`, `VITASENSE_CLIP_PRETRAINED`) and `yolo11s.pt`. See the decision paragraphs in 7.2 and 7.3.

Machine: M1, 8 GB, MPS, fp32, torch 2.15, open_clip 4.2.1, ultralytics 8.4.208 (YOLO26 is available in the project venv, no upgrade needed). Scripts: `scripts/bench_clip.py`, `scripts/bench_yolo.py` (+ `scripts/bench_track.py` helpers). Raw JSON: `bench_work/clip/res_*.json`, `bench_work/yolo_results.json`, `bench_work/yolo_detect.log`. Models ran one at a time under the heavy lock. Streamlit was running in the background, so absolute timings carry a few % noise.

### 7.1 Image-text models (open_clip, MPS)

Speed = image-embed throughput on a pre-processed batch of 64 crops; e2e = from JPEG incl. PIL decode + preprocess (one thread, what ingest actually sees). MPS mem = `driver_allocated_memory` after the batch-64 run.

| model (pretrained) | dim | params | img crops/s (b64) | e2e crops/s | text ms (4 prompts) | MPS MB | licence |
|---|---|---|---|---|---|---|---|
| ViT-B-32 (openai) current | 512 | 151 M | 158 | 117 | 25.6 | 1613 | MIT |
| ViT-B-32 (laion2b_s34b_b79k) | 512 | 151 M | 151 | 124 | 25.2 | 1613 | MIT (open_clip) / weights MIT |
| ViT-B-16-SigLIP (webli) | 768 | 203 M | 38 | 36 | 38.6 | 2572 | Apache-2.0 |
| MobileCLIP-S1 (datacompdr) | 512 | 85 M | 41 | 36 | 26.9 | 3363 | Apple ASCL (research/non-commercial OK) |
| MobileCLIP2-S0 (dfndr2b) | 512 | 75 M | 73 | 58 | 27.0 | 4386 | Apple ASCL |
| MobileCLIP2-S2 (dfndr2b) | 512 | 99 M | 30 | 26 | 26.5 | 4481 | Apple ASCL |

Note the unexpected result that the MobileCLIP family is not faster than ViT-B/32 on MPS: its FastViT conv/reparam blocks run poorly on the MPS backend in fp32 and use more memory at batch 64 (they are fast on the Apple Neural Engine via Core ML, which we did not test). SigLIP B/16 is 4x slower than B/32 (196 vs 49 tokens). Weights download: S0 300 MB, S2 398 MB.

### 7.2 Accuracy on our data

(a) Text->crop retrieval: 578 crops from `demo_lancedb_crops` (18 YOLO classes with >=12 crops, <=40 per class, sampled at seed 0); query "a photo of a {class}"; ground truth is the YOLO class of the tracklet (noisy: includes COCO classes such as sink/chair/tv). hit@1/hit@5 = fraction of the 18 class queries whose top-1/any top-5 crop has that class; p@10 = mean precision of top 10; img->cls = crop zero-shot classification top-1.

(b) Zero-shot verifier AUC (score = max cosine to the positive prompts minus max cosine to the hard-negative prompts, no tuning):
- fall: clip level, 8 frames per clip, clip score = max over frames; 25 positive and 36 negative clips from `evals/validation/person_labels.json` scenario 6 (GMDCSA24 staged falls vs ADL clips).
- fire: single frames from `evals/scenario_evidence` whose names contain fire/flame/smoke (12) vs the other 162 evidence frames plus 24 frames from non-fire demo sources (n=12 positives: AUC has a wide CI, roughly +-0.1).
- weapon: not scored. The only `08_weapon_*` evidence frames show a dark street with no visible weapon (the rule fired on something else), so there is no valid weapon positive on disk; AUC was computed but is meaningless (0.06-0.12) and excluded from the mean.

| model | hit@1 | hit@5 | p@10 | img->cls | fall AUC | fire AUC | mean AUC |
|---|---|---|---|---|---|---|---|
| ViT-B-32 openai (current) | 0.33 | 0.61 | 0.36 | 0.486 | 0.822 | **0.880** | **0.851** |
| ViT-B-32 laion2b | 0.44 | 0.72 | 0.47 | 0.445 | 0.772 | 0.757 | 0.764 |
| ViT-B-16-SigLIP | 0.44 | **0.83** | 0.41 | 0.436 | **0.849** | 0.756 | 0.802 |
| MobileCLIP-S1 | 0.39 | 0.61 | 0.34 | 0.460 | 0.839 | 0.731 | 0.785 |
| MobileCLIP2-S0 | **0.61** | 0.72 | **0.48** | 0.464 | 0.814 | 0.802 | 0.808 |
| MobileCLIP2-S2 | 0.39 | 0.72 | 0.45 | 0.467 | 0.819 | 0.810 | 0.815 |

Reading: with 18 queries one query is 0.056 of hit@k, and the fire set has 12 positives, so differences of a few points are within noise. Retrieval hit@k rank-orders the models differently from crop classification (img->cls, where openai is best); no model is clearly better at crop-level class recognition. On the verifier task the current openai ViT-B/32 is the best or tied-best on mean AUC, and it is 4-5x faster than SigLIP B/16 and MobileCLIP-S1/S2 on this hardware. SigLIP2 B/16 (open_clip `ViT-B-16-SigLIP2`, 1.5 GB download) and SigLIP2 B/32-256 (1.5 GB) were not tested because they exceed the 2 GB download budget together with the others; SigLIP2 B/16 would be at least as slow as SigLIP B/16 (same 196-token ViT-B/16).

Why ViT-B/32 and are there better alternatives: ViT-B/32 (OpenAI) was chosen as 512-d, 151 M params, the fastest image tower among the credible CLIP candidates on MPS/8 GB (about 160 crops/s, 1.6 GB peak on MPS at batch 64, about 3 ms per crop), and with adequate text-crop alignment. This benchmark did not find a better alternative for our workload: laion2b and MobileCLIP2 give slightly better top-k retrieval on class names (within noise) but worse verifier AUC; SigLIP B/16 has the best fall AUC and hit@5 but costs 4x the time and 1.5x the dimension; MobileCLIP is not faster on MPS. Switching would require re-embedding the lake. Recommendation: keep `ViT-B-32` / `openai` as default behind `VITASENSE_CLIP_MODEL`; if a stronger text-crop model is wanted later and ingest time budget allows, `ViT-B-16-SigLIP` / `webli` is the quality option (768-d, needs sigmoid-style scoring, and re-embed).

### 7.3 YOLO (MPS, ultralytics default imgsz 640, conf 0.22 as in ingest, ByteTrack-free detection pass)

Data: 4 demo videos (factory press line, parking lot, night home invasion, road intersection) at 5 fps, first 120 s: 2,193 frames. Reference = yolo11m pseudo-labels at conf >= 0.40 (2,697 person, 19,181 vehicle boxes; vehicle = car/motorcycle/bus/truck). P/R at IoU >= 0.5 (Hungarian), COCO groups merged. The pseudo-labels come from the YOLO11 family, so they favour 11n/11s slightly. ms/frame = median per-frame predict incl. pre/post-processing.

| weights | ms/frame | FPS | person P | person R | vehicle P | vehicle R | licence |
|---|---|---|---|---|---|---|---|
| yolo11n | 12.6 | 79 | 86.4 | 73.6 | 71.1 | 84.9 | AGPL-3.0 |
| yolo11s (current) | 22.8 | 44 | 76.4 | 87.4 | 67.7 | 95.8 | AGPL-3.0 |
| yolo26n | 12.8 | 78 | 88.5 | 62.5 | 83.1 | 69.1 | AGPL-3.0 |
| yolo26s | 25.9 | 39 | 78.0 | 88.7 | 70.5 | 97.4 | AGPL-3.0 |
| yolo11m (reference) | 51.5 | 19 | - | - | - | - | AGPL-3.0 |

ByteTrack proxy statistics on the same detections (own videos have no GT; MOT15 was not used, see caveats): tracks per concurrent object (lower = fewer ID breaks) and short-track fraction (<1 s), mean over the four videos: yolo11n 5.3 / 0.21, yolo11s 6.0 / 0.31, yolo26n 6.4 / 0.29, yolo26s 6.2 / 0.27. No generation or size is clearly better on fragmentation; nano is not worse.

Decision: nano is NOT within 2 points of small: yolo11n loses 14 points of person recall and 11 points of vehicle recall versus yolo11s (yolo26n loses more, 25 and 27 points), so the plan's "nano if within about 2 pts" rule keeps `yolo11s`. YOLO26s is marginally better in recall (+1.3 person, +1.6 vehicle) and precision, but 14% slower on MPS and the pseudo-labels favour the YOLO11 family, so there is no case to switch. Recommended default: `yolo11s.pt`. If ingest throughput matters more than recall, `yolo11n.pt` is 1.8x faster (79 vs 44 FPS).

### 7.4 Caveats
- Image-text labels are noisy (YOLO classes as crop truth; fire positives are from filename keywords on rule-candidate frames); n is small, so treat differences below about 0.05 as noise.
- No valid weapon positives on disk, so weapon verifier quality is unmeasured; use a few real weapon frames before relying on zero-shot CLIP for it.
- HOTA/IDF1 vs MOT15 GT was not run: the MOT15 archive from motchallenge.net was about 1 GB and aborted to stay within the 2 GB download budget (this transfer plus about 1.3 GB of CLIP weights overshot the budget slightly; partial archive deleted).
- MobileCLIP timings are for the PyTorch MPS backend only; Core ML / ANE would change the ranking. fp16 was not tested.
- Timings were taken with Streamlit idle in the background and other agents' jobs excluded by the heavy lock.
