"""Central project paths.

Data/asset directories (weights, sample_videos, lance_db, ...) live at the
repository root. Note that the pipeline modules still use cwd-relative paths
(e.g. "./blue_lancedb"), so run commands from the repository root.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEMO_VIDEOS_DIR = PROJECT_ROOT / "demo_videos_hq"
TEST_DATASET_DIR = PROJECT_ROOT / "test_dataset"
EVALS_DIR = PROJECT_ROOT / "evals"
LANCEDB_PATH = PROJECT_ROOT / "blue_lancedb"
CROPS_DIR = PROJECT_ROOT / "lake_crops"
