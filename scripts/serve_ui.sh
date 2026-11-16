#!/usr/bin/env bash
# Launch the Streamlit UI against the demo lake.
cd "$(dirname "$0")/.."
export BLUE_LAKE_DB="${BLUE_LAKE_DB:-demo_lancedb}" BLUE_LAKE_CROPS="${BLUE_LAKE_CROPS:-demo_lancedb_crops}" PYTHONPATH=src
exec .venv/bin/streamlit run app.py --server.port "${PORT:-8501}" "$@"
