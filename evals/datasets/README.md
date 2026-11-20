# Eval datasets (unified schema)

One JSONL file per scenario: `evals/datasets/<scenario>.jsonl`, one line per video (or audio clip).
Scenarios: `fall, fire, explosion, weapon, burglary_intrusion, robbery_assault, loitering_dwell, person_vehicle,
crowd_count, abandoned_object, cry_glass_audio, normal`.

| field | type | meaning |
|---|---|---|
| `video` | str | path relative to the repo root (media lives in gitignored `eval_data/`, `test_dataset/`, `demo_*`) |
| `scenario` | str | one of the scenarios above (must equal the file name) |
| `negative` | bool | true = no event of this scenario anywhere in the video (`intervals` must be empty) |
| `intervals` | `[{start,end,label}]` | ground-truth events in seconds |
| `split` | `dev`/`test` | md5 of the video **basename**, ~50/50; one source video is never split. Calibrate on dev, report on test |
| `fps`, `duration` | float | from ffprobe (`fps` = 0 only for `media: "audio"`) |
| `source`, `licence` | str | provenance |
| `bboxes` | str, optional | MOT-format ground truth (`frame,id,x,y,w,h,conf,class,vis`) for tracking/count evals |
| `queries` | `[{text, intervals:[[s,e]]}]`, optional | natural-language search queries (UCA captions) |
| `coarse` | bool, optional | interval is an approximation (e.g. whole clip or window from notes); do not use for strict IoU claims |
| `needs_review` | bool, optional | a human should confirm the interval (see `manual_todo.md`) |
| `media` | `"audio"`, optional | `video` points at a wav file (ESC-50) |
| `notes` | str, optional | caveats |

A video can legitimately appear in several scenario files (e.g. a fire clip that is also a negative for `weapon`).

## Using it
```python
import sys; sys.path.insert(0, "evals/datasets")
import schema
rows = schema.load("evals/datasets/fall.jsonl")
dev = [r for r in rows if r["split"] == "dev"]
assert schema.validate("evals/datasets/fall.jsonl") == []
```
CLI: `python evals/datasets/schema.py` validates every file (also checks that the videos exist locally).

## Rebuilding
`PYTHONPATH=src .venv/bin/python scripts/fetch_eval_data.py [--only NAME] [--dry-run] [--budget-gb 100]`.
Steps: `ucf_crime, demo_dataset, demo_sources, esc50, urfall, omnifall, uca, mot17, meva, manual_todo, xd_violence, gmdcsa24, urfall_cam1, meva_full, mot17_dwell, mot15, unidata_abandoned, omnifall_syn, caucafall, bilkent_fire, avenue`
(`ucf_crime` downloads the 7.8 GB UCF test tar on first run; `meva_full` honours `MEVA_MAX_CLIPS=N`; `omnifall_syn` downloads the 9.7 GB tar and keeps a 400-video subset).
Each step stores a "part" under `eval_data/_parts/` and the files here are re-assembled from all parts, so steps are re-runnable.
See `MANIFEST.md` for sources, licences, sizes and what is unavailable.
