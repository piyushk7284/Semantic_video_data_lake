# Person-safety scenarios (6 fall, 10 collapse, 41 PPE, 43 forklift risk)

Code: `src/vitasense/scenarios/rules_person.py` (hooked in `specs.py`); eval: `scripts/eval_person_scenarios.py` (stages `obs`, `rules`, `sheets`, `verify`; verifier thresholds and records come from `scripts/eval_verifier.py`; labels `evals/validation/person_labels.json`, audits `evals/validation/{6,10,41,43}.md`). Scenario 42 stays in `candidates.rule_proximity`; 7 (heart attack/abnormal motion) is not observable: only the person-down cue is covered by 10.

| id | rule | status | evidence |
|---|---|---|---|
| 6 fall | upright->lying (pose torso angle, box aspect >=1.2, box-height collapse) within 4 s, peak drop >=0.25 body-heights/s, still >=2 s (>=1 s if the clip ends, flagged), tracks re-linked over detection gaps, frame-edge clipped boxes ignored | validated | With the CLIP verifier (threshold 0.5): 16/25 staged-fall clips alerted (rule alone 16/25), 0/36 negatives; recall 64%, staged data only, threshold calibrated on the same clips ([6.md](../../evals/validation/6.md)) |
| 10 collapse | same, strict: <=2 s, >=0.5 bh/s, down >=4 s, no recovery in 3 s | candidate | no footage with a long stay-down; with the verifier 2/25 positives alert, 0/36 negatives, recall 0.08 ([10.md](../../evals/validation/10.md)) |
| 41 PPE | per-track helmet/vest ratio, item must be evidently mandatory | candidate | 0 positives; detector unreliable |
| 43 forklift | specialist forklift detector + moving forklift + person within forklift-length-scaled danger zone | candidate | no clean positive |

Every candidate has `box` (the person) and `meta.bbox_timeline` ([{start_ts,end_ts,bbox,label,track_id}]), plus a reason string. 6 and 10 share `meta.event_group` so a UI should show one alert per group.

Cost: no new pass for 6/10 (pose and COCO already in ingest). 41 uses the existing PPE pass (0.14x realtime measured). 43 adds a forklift pass (0.12x realtime, 6 MB weights), registered outside ALL_PASSES so generic ingest is unchanged; rules themselves run on cached observations in milliseconds.

Footage added under `demo_sources_candidates/person/` (~0.6 GB): `gmdcsa24/` 44 clips, MIT (GMDCSA24, github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos), staged falls and ADL, fixed cameras; `mendeley_safe_unsafe/` 22 clips, CC BY 4.0 (Mendeley Data xjmtb22pff via HF Voxel51/Safe_and_Unsafe_Behaviours), fixed factory CCTV; `wikimedia/bc_excavator_01.webm` CC BY-SA 4.0 (Building construction Excavator Moira Close, Wikimedia Commons), fixed zoom shot.
