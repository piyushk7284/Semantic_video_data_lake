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


# ---- ingest fragmentation controls (lake/stitch.py); all overridable by env -------------------
ROUTER_TEXT_MODEL = env("VITASENSE_ROUTER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")   # query router: small sentence-embedding model (paraphrase matching)


def _env_f(name: str, default: float) -> float:
    try:
        return float(env(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


STITCH_ENABLED = str(env("VITASENSE_STITCH", "1")).lower() not in ("0", "false", "no", "off")
MIN_HITS = int(_env_f("VITASENSE_MIN_HITS", 3))                 # min detections of a track to be kept ...
MIN_DUR_SEC = _env_f("VITASENSE_MIN_DUR", 0.6)                  # ... and min span, unless exempt
MIN_CONF_EXEMPT = _env_f("VITASENSE_MIN_CONF_EXEMPT", 0.6)      # detector conf that exempts a short track
RELINK_MAX_GAP_SEC = _env_f("VITASENSE_RELINK_GAP", 1.0)        # same-class tracklet re-linking window
RELINK_MIN_COS = _env_f("VITASENSE_RELINK_COS", 0.90)           # embedding cosine for ids that differ
SPEC_GROUP_GAP_SEC = _env_f("VITASENSE_SPEC_GAP", 2.0)          # specialist detections within this gap = one event
SPEC_OPEN_MULT = _env_f("VITASENSE_SPEC_OPEN_MULT", 1.5)        # hysteresis: open at floor*mult ...
SPEC_KEEP_RATIO = _env_f("VITASENSE_SPEC_KEEP_RATIO", 0.7)      # ... keep an open event above ratio*open


# ---- label quality (lake/labels.py) ------------------------------------------------------------
LABEL_SMALL_AREA = _env_f("VITASENSE_LABEL_SMALL_AREA", 0.0015)     # normalised box area counted as "small"
LABEL_SMALL_CONF = _env_f("VITASENSE_LABEL_SMALL_CONF", 0.4)        # small boxes need this detector conf ...
LABEL_SMALL_HITS = int(_env_f("VITASENSE_LABEL_SMALL_HITS", 3))     # ... and this many hits (ingest-time)
PETS_IMGSZ = int(_env_f("VITASENSE_PETS_IMGSZ", 1280))           # input size of the small-animal (cat/dog) pass, capped at the source size
LABEL_SMALL_MIN_DUR = _env_f("VITASENSE_LABEL_SMALL_MIN_DUR", 0.5)  # read-time proxy: tiny boxes shorter than this hide
LABEL_RELABEL_MIN_PX = int(_env_f("VITASENSE_LABEL_RELABEL_MIN_PX", 48))   # CLIP relabel only if crop short side >= this
LABEL_RELABEL_PAD = _env_f("VITASENSE_LABEL_RELABEL_PAD", 0.15)     # crop padding per side for relabelling
LABEL_RELABEL_MARGIN = _env_f("VITASENSE_LABEL_RELABEL_MARGIN", 0.03)  # doubled vs background and runner-up
