"""Central project paths and model configuration.

Data/asset directories (weights, sample_videos, lance_db, ...) live at the
repository root. Note that the pipeline modules still use cwd-relative paths
(e.g. "./vitasense_lancedb"), so run commands from the repository root.

Model selection (single place to change a default)
--------------------------------------------------
    VITASENSE_CLIP_MODEL    "<open_clip arch>:<pretrained>"   default ``DEFAULT_CLIP_MODEL``
    VITASENSE_YOLO_WEIGHTS  detector weights file name/path   default ``DEFAULT_YOLO_WEIGHTS``
Legacy BLUE_* / LAKE_* spellings are still honoured (see ``env``).
Changing the CLIP model needs a re-embed of existing lakes (the per-crop ``.clip.npy`` sidecars are
keyed by model name so they are never mixed up; see ``clip_sidecar_suffix``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEMO_VIDEOS_DIR = PROJECT_ROOT / "demo_videos_hq"
TEST_DATASET_DIR = PROJECT_ROOT / "test_dataset"
EVALS_DIR = PROJECT_ROOT / "evals"
LANCEDB_PATH = PROJECT_ROOT / "vitasense_lancedb"
CROPS_DIR = PROJECT_ROOT / "lake_crops"

# ---- one-line defaults (the benchmark agent tells us what to put here) --------------------------
DEFAULT_CLIP_MODEL = "ViT-B-32:openai"
DEFAULT_YOLO_WEIGHTS = "yolo11s.pt"
_LEGACY_CLIP_DEFAULT = "ViT-B-32:openai"  # sidecar files of this model keep the historic name


def env(name: str, default: Optional[str] = None, legacy: Iterable[str] = ()) -> Optional[str]:
    """Read env var ``name`` (VITASENSE_*), falling back to legacy names, then ``default``."""
    for n in (name, *legacy):
        v = os.environ.get(n)
        if v not in (None, ""):
            return v
    return default


def clip_model_spec() -> str:
    return str(env("VITASENSE_CLIP_MODEL", DEFAULT_CLIP_MODEL, ("BLUE_CLIP_MODEL", "LAKE_CLIP_MODEL")))


def parse_clip_model(spec: Optional[str] = None) -> Tuple[str, str]:
    """'ViT-B-32:openai' -> ('ViT-B-32', 'openai'); a bare arch name defaults pretrained to 'openai'."""
    spec = spec or clip_model_spec()
    arch, _, pre = spec.partition(":")
    return arch.strip(), (pre.strip() or "openai")


def clip_sidecar_suffix(spec: Optional[str] = None) -> str:
    """Per-crop feature sidecar suffix, keyed by model. The historic default model keeps '.clip.npy'."""
    spec = spec or clip_model_spec()
    if spec == _LEGACY_CLIP_DEFAULT:
        return ".clip.npy"
    safe = "".join(c if c.isalnum() else "-" for c in spec)
    return f".clip.{safe}.npy"


def yolo_weights_name() -> str:
    return str(env("VITASENSE_YOLO_WEIGHTS", DEFAULT_YOLO_WEIGHTS, ("BLUE_YOLO_WEIGHTS", "LAKE_YOLO_WEIGHTS")))


def resolve_weights(name: Optional[str] = None) -> str:
    """Find a weights file: as given, ./name, ./weights/name, <repo>/name, <repo>/weights/name; else the
    bare name (ultralytics may then auto-download it)."""
    name = name or yolo_weights_name()
    for cand in (Path(name), Path("weights") / Path(name).name, PROJECT_ROOT / name,
                 WEIGHTS_DIR / Path(name).name):
        try:
            if cand.exists():
                return str(cand)
        except OSError:
            pass
    return name


def resolve_yolo_weights() -> str:
    """Path of the primary detector weights (config default, overridable by env)."""
    return resolve_weights(yolo_weights_name())
