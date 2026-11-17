# Person-safety scenarios (6 fall, 10 collapse, 41 PPE, 43 forklift risk)

Code: `src/vitasense/scenarios/rules_person.py` (hooked in `specs.py`); eval: `scripts/eval_person_scenarios.py` (stages `obs`, `rules`, `sheets`, `verify`; verifier thresholds and records come from `scripts/eval_verifier.py`; labels `evals/validation/person_labels.json`, audits `evals/validation/{6,10,41,43}.md`). Scenario 42 stays in `candidates.rule_proximity`; 7 (heart attack/abnormal motion) is not observable: only the person-down cue is covered by 10.

| id | rule | status | evidence |
|---|---|---|---|
| 6 fall | Multi-cue v2 (`rules_fall.py`): fall velocity (body-heights/s, peak of box-top / centre descent), upright->lying transition (pose torso angle, box aspect, box-height collapse with the top dropping and the feet not receding; edge-clipped boxes only trusted when tall and narrow), lying persistence >= 1.5 s with stillness, fused score >= 0.45; slow lie-downs on a bed/sofa (COCO bed/couch overlap), scene cuts (frame-diff spike) and tracker identity swaps are suppressed. Event interval = the fall (lead 2.5 s, tail 1 s), not the whole time lying. Collapse (10) still uses the legacy strict `rule_fall` | needs_revalidation | Held-out dev/test: rule alone recall 0.40-0.48 (7-11 false-alarm negative videos), with the dev-fitted CLIP verifier recall 0.25 on test with 2 false-alarm videos; bar not met ([6.md](../../evals/validation/6.md)) |
| 10 collapse | same, strict: <=2 s, >=0.5 bh/s, down >=4 s, no recovery in 3 s | candidate | no footage with a long stay-down; with the verifier 2/25 positives alert, 0/36 negatives, recall 0.08 ([10.md](../../evals/validation/10.md)) |
| 41 PPE | per-track helmet/vest ratio, item must be evidently mandatory | candidate | 0 positives; detector unreliable |
| 43 forklift | specialist forklift detector + moving forklift + person within forklift-length-scaled danger zone | candidate | no clean positive |

Every candidate has `box` (the person) and `meta.bbox_timeline` ([{start_ts,end_ts,bbox,label,track_id}]), plus a reason string. 6 and 10 share `meta.event_group` so a UI should show one alert per group.

Cost: no new pass for 6/10 (pose and COCO already in ingest). 41 uses the existing PPE pass (0.14x realtime measured). 43 adds a forklift pass (0.12x realtime, 6 MB weights), registered outside ALL_PASSES so generic ingest is unchanged; rules themselves run on cached observations in milliseconds.

Footage added under `demo_sources_candidates/person/` (~0.6 GB): `gmdcsa24/` 44 clips, MIT (GMDCSA24, github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos), staged falls and ADL, fixed cameras; `mendeley_safe_unsafe/` 22 clips, CC BY 4.0 (Mendeley Data xjmtb22pff via HF Voxel51/Safe_and_Unsafe_Behaviours), fixed factory CCTV; `wikimedia/bc_excavator_01.webm` CC BY-SA 4.0 (Building construction Excavator Moira Close, Wikimedia Commons), fixed zoom shot.
