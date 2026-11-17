# Known people and stranger alert (scenario 3)

Scenario 3 is **enrolment-based**. A person in a video is a *stranger* iff they do not match any person enrolled in the
gallery linked to that source. The old rule ("new person after an empty scene") is withdrawn. Without a gallery holding at
least one enrolled person the rule emits nothing and the UI says *Add known people to enable stranger alerts*.

Status in `enabled.json`: **candidate**. The rule works end to end but the promotion bar is not met (see "Promotion").

## How it works

1. **Gallery** (`lake/gallery.py`). A named gallery is a use case ("Household", "Warehouse staff"); it holds one or more
   persons with 1..N photos each. A source is linked to one gallery. Enrol from an uploaded photo, or by picking a detected
   person crop from the video itself (Sources > menu > *Known people*).
2. **Recognition per person track** (`scenarios/rules_stranger.py`, reusing the cached person tracks of
   `scenarios/observations.py`; detection is not re-run):
   * *face tier*: on the 12 largest frames of each track, crop the head region from the full-resolution frame, detect + embed
     the face (`detectors/faces.py`), gate on quality (face >= 26 px, detector score >= 0.7, yaw ratio <= 0.55, sharpness).
   * *body tier* (supporting only): HSV torso/legs descriptor vs whole-body enrolment photos.
   * tracks are split where consecutive quality faces disagree (tracker identity switch, cos < 0.05).
3. **Decision** per track (`decide`): `known` (any quality face with cosine >= **0.40** to an enrolled person) |
   `stranger` (>= 2 quality faces, all < **0.10**) | `known_body` / `stranger_unverified` (no usable face; body evidence;
   the latter alerts only with `alert_unverified=True`, default off) | `unresolved` (everything else, including the ambiguous
   0.10-0.40 zone). **Unresolved never alerts**; it is listed in `demo_lancedb/audit_unidentified.json` and in the Known people dialog.
4. **Alert**: one per stranger track, box = person box at the best-face frame, `bbox_timeline` = the track, `face_box`, evidence
   crops (face + person), `identity` scores in the alert; `bbox_source = detector`. "Run stranger check" runs this for one source
   in a background job (concurrency 1) and replaces that video's scenario-3 alerts in `demo_lancedb/alerts.json`
   (`ensure_bbox`; `merge_alerts` is applied once the scenario is validated). While scenario 3 is a candidate the alert loader
   hides these alerts (registry gate), so results are shown in the *Known people* dialog and a *Stranger check results* panel in Alerts.
5. **Verifier**: the alert verifier (`scenarios/verifier.py`) treats scenario 3 as specialist-only: the CLIP image-text check is skipped because it cannot know who is enrolled; looking at the same crop adds no identity
   evidence and would only add a false-negative path. The identity resolver is the verifier. (There is no VLM in the pipeline any more.)

## Models and licences

| Role | Model | Licence | Notes |
|---|---|---|---|
| Face detector | YuNet `face_detection_yunet_2023mar.onnx` (opencv_zoo) | MIT | 0.2 MB |
| Face embedding | SFace `face_recognition_sface_2021dec.onnx` (opencv_zoo), 128-d | Apache-2.0 (code/weights) | trained on a web-scraped face set; check data provenance before commercial use |
| Body descriptor | HSV histograms (no model) | n/a | weak; pluggable |

Both run through OpenCV (`cv2.FaceDetectorYN`, `cv2.FaceRecognizerSF`), CPU, ~40 MB; downloaded to `models/` on first use
(`detectors.faces.ensure_models()`). The engine is pluggable (`VITASENSE_FACE_MODEL`): an **InsightFace** adapter (buffalo_s/sc via
onnxruntime) exists but is not installed and is not default, because **InsightFace pretrained weights are non-commercial,
research-only**. Not tested here: facenet-pytorch (MIT code, VGGFace2 weights with their own data terms), EdgeFace, AdaFace.
A stronger ArcFace-class model with a clean licence is the most valuable next step (see limits).

## Privacy

Galleries are biometric data. They live only under `.vitasense/galleries/` (git-ignored; override with `VITASENSE_GALLERY_DIR`),
together with stranger-check evidence crops (`_runs/`) and candidate crops (`_cands/`). Nothing is uploaded. Deleting a person or
gallery in the UI removes every file. `models/*.onnx` is not git-ignored (add it if you do not want to commit weights).

## Evaluation (own footage, `scripts/eval_stranger.py`, labels in `evals/stranger_labels.json`, raw results `evals/stranger_eval.json`)

Footage: `home_ring_indoor_break_in_wm.mp4` (5 people, faces 25-98 px) and `factory_press_line_camA_compilation.mp4` (2 labelled
workers, faces 25-48 px); other demo clips have no usable faces (< 24 px or none: night/IR, wide parking lot, forklift aisle).
Identities were labelled by eye from low-resolution crops, so labels carry some uncertainty. 10 labelled person segments, only
**36 quality faces** in total, so every number below has wide error bars. Enrolment always uses frames other than the tested ones
(cross-segment, >= 2 s from tested frames in the same clip, or first half vs second half of a segment).

Face-level ROC (quality-gated faces; 75 genuine / 530 impostor pairs): AUC **0.93**, EER **15 %** at cosine 0.19; TAR 63 % at FAR 1 %
(cos 0.34), TAR 57 % at FAR 0.1 % (cos 0.38). Genuine median 0.40 (5th pct 0.10); impostor median 0.07, 99th pct 0.34, 99.9th 0.37.
The thresholds (known >= 0.40, stranger < 0.10) come from this: 0.40 sits above the impostor 99.9th percentile (0 false matches in
60 stranger tests), 0.10 is the value with 0 false-stranger calls on the 11 known tests.

Track-level (11 "known again" tests, 60 "different person" tests):

| t_match / t_reject | false stranger (known flagged) | known resolved | strangers flagged (face) | strangers called known | unresolved (all tests) |
|---|---|---|---|---|---|
| 0.40 / 0.10 (default) | 0 / 11 | 3 | 2 / 60 | 0 / 60 | 80 % |
| 0.40 / 0.15 | 2 / 11 | 3 | 5 / 60 | 0 / 60 | 73 % |
| 0.40 / 0.20 | 2 / 11 | 3 | 12 / 60 | 0 / 60 | 63 % |
| 0.30 / 0.25 | 2 / 11 | 3 | 25 / 60 | 5 / 60 | 38 % |

The two false strangers at t_reject >= 0.15 are the same woman enrolled from a single profile frame: enrolment quality dominates.
Body tier alone (faces ignored): flags 33 / 60 different-person tests as `stranger_unverified`, calls 1 / 11 known and leaves
10 / 11 unresolved; it is also clothing- and light-dependent (a known person in other clothes would be flagged), so it
stays off for alerting. End-to-end check with the real pipeline (`run_check`, glasses man enrolled from a 36 px crop of
track 7, same clip): every track `unresolved` (best cosine 0.17-0.25), 0 alerts, 0 false alarms; even the enrolled person's own
track was not recognised at that resolution.

## Limits (be honest in demos)

* CCTV faces are mostly < 40 px: SFace embeddings of such faces are weak; most tracks end `unresolved`. The default operating point
  trades recall for zero false alarms: it will rarely call a stranger on this footage (2 / 60). Higher stranger recall
  (t_reject 0.20-0.25) costs false-stranger calls whenever enrolment was poor.
* Profile / looking-down faces (very common in top-mounted cameras) fail the yaw gate. IR/night footage has no usable faces. Masks,
  hats, hoods defeat the face tier.
* Photo-to-CCTV domain gap: a clean passport photo vs a 30 px CCTV face is harder than the video-to-video tests above, which could
  not be run (no consented reference photos in the repo). Prefer enrolling from several good frames of the same camera.
* Tracker ID switches are only partly mitigated (embedding split at cos < 0.05).
* Only the largest 12 frames per track are examined; faces visible only briefly may be missed.

## Promotion to `validated` (not met)

Needs >= 5 positive (strangers) and >= 8 negative (known) cases with 0 false alarms plus a manual audit file. Missing: footage with
**enrolled people** at >= 60-80 px face width (indoor entrance / door cameras at 1080p), several visits per known person on
different days, and consented reference photos to test the photo-to-camera path. Current usable set: 11 known / 60 stranger
combinations built from only 5 + 2 identities.

## Not wired here

`scripts/build_demo.py` does not run scenario 3 (candidate => `detect` returns []). To include it in a batch build it would need to pass
`config={"gallery": <name>}` and `include_candidates=True`, or call `scenarios.stranger_check.run_check` per source.

## Files

`detectors/faces.py`, `lake/gallery.py`, `scenarios/rules_stranger.py`, `scenarios/stranger_check.py`, hook in `scenarios/specs.py`
(id 3), UI in `ui/dialogs.py` (Known people dialog, stranger option in *New alert rule*), `ui/views_sources.py` (menu action + badge),
`ui/views_alerts.py` (identity scores, results panel), `ui/data.py` / `ui/actions.py`; tests `tests/scenarios/test_stranger.py`,
`tests/ui/test_known_people.py`; eval `scripts/eval_stranger.py`.

## ArcFace engine and the public demo case (added)

`detectors/faces.py` now has an `arcface` engine: YuNet detection + InsightFace `w600k_r50` (ResNet-50, WebFace600K, 512-d) through
onnxruntime (`models/w600k_r50.onnx`, git-ignored; from the InsightFace v0.7 `buffalo_l.zip`). It is the default when the weights
are present (`VITASENSE_FACE_MODEL=sface|arcface|insightface` overrides). Cosine scales differ, so `rules_stranger.ENGINE_OVERRIDES`
holds per-engine thresholds: arcface `t_match 0.35`, `t_reject 0.20`, `t_same 0.10` (sface keeps 0.40 / 0.10 / 0.05).
Licence is not a constraint for this project.

Demo case (`eval_data/face_demo/`, git-ignored; sources: Wikimedia Commons, CC BY 3.0 video / CC BY-SA 4.0 photo):
* enrolment photo: a portrait of Hannah Cloke (own upload, different place, clothes and year than the video);
* video `face_demo_interview.mp4` (140 s, 1280x720): 120 s of the Royal Society interview (the enrolled guest and an unenrolled host)
  followed by 20 s of a different person (Michael Kende interview).
Result with the real pipeline (`stranger_check.run_check`): guest tracks 40-72 s and 76-120 s **known** (cos 0.54 / 0.52); host
0-40 s and 72-76 s **stranger** (best cos 0.18 / 0.10); the other person **stranger** (best cos 0.00); the wide shot at 32-40 s
(small faces) stays **unresolved** (never alerts). Face cosine vs the photo, guest / host / other: 0.50 / 0.14 / -0.01 median
(SFace: 0.44 / 0.16 / 0.08). The host's best cosine (0.18) is close to `t_reject` 0.20, so the margin is thin; one case, not a
calibration set.
