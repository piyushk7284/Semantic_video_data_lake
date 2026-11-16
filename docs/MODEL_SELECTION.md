# VitaSense model selection (research, 2026-11-16)

Target: M1, 8 GB unified memory, UI + models < ~6 GB. Current stack: YOLO11s (+ specialists) @5 fps, ByteTrack, CLIP ViT-B-32, MLX Qwen3-VL-4B-Instruct-4bit (~8 s/verdict, ~3.1 GB).

Evidence caveat: the web search tool returned summaries; numbers marked (vendor) are self-reported, (3rd) are blogs/community. Nothing below was run locally. Items marked UNVERIFIED must be checked before relying on them.

## 1. VLM (verifier)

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

Verdict: switch candidate = YOLO26s (CoreML, FP16/int8) vs YOLO11s. Same ecosystem, tracker integration unchanged, NMS-free simplifies export, STAL targets exactly your small-object problem. Do not move to DETR families on an 8 GB Mac: no evidence of M1 advantage, riskier export. Check licence: Ultralytics is AGPL-3.0 (same as today).

Open-vocabulary: YOLOE-26 (needs ultralytics >= 8.4.0; text, visual-prompt and prompt-free modes; YOLOE-26x LVIS 40.6 text / 38.5 visual; uses MobileCLIP2 text encoder) https://docs.ultralytics.com/models/yoloe. YOLO-World-L 32.5 LVIS AP at ~52 FPS vs Grounding-DINO-T 27.4 AP at 1.5 FPS, 172M params (3rd). Use YOLOE-26 (s/m) with text prompts for package, smoke, door, helmet/vest gaps as a candidate generator; Grounding-DINO/OWLv2 too slow/large for 8 GB continuous use (OWLv2 numbers not found). Expect weak small-object/IR performance; validate per class on your clips and prefer fine-tuned specialists where you have data.

CLIP alternatives: MobileCLIP2 (Apple): S2 77.2% IN-1k zero-shot, 3.6+3.3 ms image+text (device unnamed) https://machinelearning.apple.com/research/mobileclip2 ; B 10.4 ms. Candidate replacement for ViT-B-32 (available in open_clip via `timm/MobileCLIP2-B-OpenCLIP`); licence apple-amlr, check. SigLIP2-B/32 for accuracy. No M1 latency comparison found; benchmark retrieval recall@k on your own captions. Re-embedding the index is required on any switch.

## 4. System-level latency
- Motion gating: skip detection when frame diff is below threshold on fixed cameras; run detector on ROI/at 1-2 fps in idle and 5 fps when motion; biggest wall-clock win.
- Decode: use VideoToolbox (`ffmpeg -hwaccel videotoolbox` / PyAV hwaccel) and seek/skip frames at decode (`-vf fps=5`), not post-decode. (From general knowledge, not verified by search.)
- CoreML (ANE) for detector frees GPU for MLX VLM; ANE+GPU concurrency is the practical parallelism on M1. Batch detector frames from multiple clips rather than one at a time.
- Run VLM only after tracker-level rule hits (already so); use the cascade from section 1; unload VLM when idle (3 GB) if the UI needs memory.

## 5. Local benchmark plan
Data: `demo_lancedb/candidates.json` (351 groups) and `demo_lancedb/verdicts.json` (304 cached Qwen3-VL-4B verdicts: keys `video|scenario|hash`; fields verdict, confidence, reason, evidence_paths, sheet_path). Reuse the same sheets/evidence frames so only the model changes. Do not touch the live lake; read-only copy.

VLM harness (one script, loop over model ids, each in a fresh process):
1. Per model: load time, per-call latency p50/p95 (excluding warmup), tokens generated, `mx.get_peak_memory()` and `mx.get_active_memory()`, RSS (`psutil`), swap delta (`vm_stat`).
2. Agreement with cached verdicts: accuracy, Cohen kappa, confusion matrix per scenario, with an extra human-labelled subset (50-100 groups, stratified by scenario incl. negatives) as ground truth, since the cached Qwen3-VL verdicts are not truth. Report where each model disagrees and who is right.
3. Variants for the winner: image resolution (max_pixels sweep), crop vs sheet, thinking off, max_tokens 48/96, prompt-prefix caching, batched multi-scenario prompt. Pick the latency/accuracy knee.
4. Pass criteria: peak < 4.5 GB with UI running; p50 < 4 s; agreement/accuracy not worse than current by > 2 points; JSON parse failure < 1%.
Tracker: run ByteTrack/OC-SORT/BoT-SORT(+ReID) on the same clips with the same detector; count ID switches, track fragments, per-frame ms; manual review of forklift/loitering clips.
Detector: YOLO11s vs YOLO26s (PyTorch MPS vs CoreML int8/FP16): ms/frame, recall at small box sizes (< 32 px) on labelled frames, peak memory, alert agreement downstream.
Search: CLIP B-32 vs MobileCLIP2-S2/B vs SigLIP2-B/32 recall@5 on 30-50 text queries over indexed keyframes; encoder ms.

## 6. Risks
- Vendor-reported scores may not transfer to dark/IR small-object CCTV; benchmark locally.
- mlx-vlm Qwen3.5 support needed a fix branch for conversions (model card note); pin versions (>= current mlx-vlm release) and test.
- Qwen3.5 thinking mode and 2B thinking loops can blow latency.
- Ultralytics (AGPL), YOLOE/YOLO-World licence implications for any distribution.
- Model swap invalidates cached verdicts and (for CLIP) the embedding index.
