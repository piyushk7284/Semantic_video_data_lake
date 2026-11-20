#!/usr/bin/env bash
# Launch the Streamlit UI against the demo lake.
cd "$(dirname "$0")/.."
export VITASENSE_LAKE_DB="${VITASENSE_LAKE_DB:-demo_lancedb}" VITASENSE_LAKE_CROPS="${VITASENSE_LAKE_CROPS:-demo_lancedb_crops}" PYTHONPATH=src
exec .venv/bin/streamlit run app.py --server.port "${PORT:-8501}" "$@"
