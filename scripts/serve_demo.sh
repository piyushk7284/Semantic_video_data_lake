#!/usr/bin/env bash
# Serve the web UI against the demo lake (only ingested videos are surfaced).
cd "$(dirname "$0")/.." || exit 1
export VITASENSE_LAKE_DB="${VITASENSE_LAKE_DB:-demo_lancedb}"
export VITASENSE_LAKE_CROPS="${VITASENSE_LAKE_CROPS:-demo_lancedb_crops}"
export VITASENSE_WEB_VIDEO_DIRS="${VITASENSE_WEB_VIDEO_DIRS:-demo_dataset:demo_videos_hq:sample_videos_demo:sample_videos:test_dataset}"
export VITASENSE_WEB_ONLY_INGESTED=1
export PYTHONPATH=src
exec .venv/bin/python -m vitasense.web "$@"
