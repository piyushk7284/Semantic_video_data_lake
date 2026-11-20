"""Label quality: hide/keep/relabel decisions for detector class labels (no models imported at module load).

Wrong-looking labels come from (a) COCO false positives on small / odd boxes (tv, toothbrush, airplane, traffic
light, tie...), (b) CLIP relabelling of crops that are too small to classify, (c) specialist classes firing in scenes
they do not belong to. Storage is unchanged; everything here is a pure function that ingest (``keep_detection``)
and search/alerts (``label_visible``) call. Per-label calibration lives in ``label_cal.json`` (see ``fit_calibration``).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from vitasense import config as _cfg
from vitasense import tuning as _tuning
from vitasense.lake import taxonomy as _taxonomy

CAL_PATH = Path(__file__).with_name("label_cal.json")

# classes produced by specialist detectors / motion fallback: not subject to the COCO pack allow-list
SPECIALIST_CLASSES = {"fire", "smoke", "weapon", "gloves", "helmet", "vest", "safety_shoe", "mask", "moving_object",
                      "gun", "knife_weapon", "fall", "goggles", "forklift"}
# COCO animal classes: mutually exclusive with "person". A person-only model (the pose specialist) can only ever say "person", so a pose box that
# coincides with an animal found by the primary detector is that animal, not a person. Groups and numbers: lake/taxonomy.json, vitasense/tuning.json.
ANIMAL_CLASSES = _taxonomy.group("animals")


def pose_orphan_min_hits() -> int:
    """A pose-only person needs this many detections: single frames are noise (these tracks were exempt from the detector-conf floor)."""
    return int(_tuning.get("pose_orphan", "min_hits"))


def pose_orphan_person_conf() -> float:
    """Primary-detector person confidence needed to accept a pose-only person box (real people score 0.59-0.88 on their crop, clutter scores nothing)."""
    return float(_tuning.get("pose_orphan", "person_conf"))


def pets_coco_ids() -> list:
    """COCO ids the high-resolution small-animal pass looks for (taxonomy group pets_pass)."""
    return _taxonomy.coco_ids(_taxonomy.group("pets_pass"))


PPE_CLASSES = {"gloves", "helmet", "vest", "safety_shoe", "mask", "goggles"}
# COCO classes that need CLIP support to be displayed (small-box / lookalike false positives dominate their labels)
BACKGROUND_PROMPTS = ["a blurry crop", "background", "an unrelated object"]
TEMPLATES = ["a photo of a {}", "a cropped photo of a {}", "a close-up photo of a {}", "a surveillance camera image of a {}"]
_PROMPT_NAME = {"fire": "fire and burning flames", "smoke": "thick smoke", "weapon": "gun or weapon",
                "gloves": "pair of work gloves", "helmet": "safety helmet", "vest": "high visibility vest",
                "safety_shoe": "safety boot", "mask": "face mask", "tv": "television screen", "cell phone": "mobile phone"}
COMPETITORS = ["person", "car", "truck", "bus", "motorcycle", "bicycle", "dog", "cat", "bird", "chair", "couch", "bed",
               "dining table", "tv", "laptop", "cell phone", "bottle", "cup", "bowl", "suitcase", "backpack", "handbag",
               "traffic light", "bench", "potted plant", "refrigerator", "toothbrush", "airplane", "tie", "sink",
               "umbrella", "book", "clock", "vase", "fire", "smoke", "weapon", "gloves", "helmet"]


# ----------------------------------------------------------------------------- allow-lists
def _allow_lists() -> dict:
    try:
        from vitasense.scenarios.packs import LABELS
        return LABELS
    except Exception:
        return {}


def _strict_packs() -> set:
    try:
        from vitasense.scenarios.packs import STRICT_PACKS
        return STRICT_PACKS
    except Exception:
        return set()


def normalise_pack(pack: Optional[str]) -> str:
    p = str(pack or _cfg.env("VITASENSE_LABEL_PACK", "all") or "all").strip().lower()
    return p if p in _allow_lists() else "all"


def label_allowed(cls: str, pack: Optional[str] = None) -> bool:
    """Per-pack allow-list. 'all' (default) keeps everything stored. Specialist classes pass unless the pack lists
    them explicitly as excluded via its ``-class`` entries (PPE outside industrial/office packs)."""
    p = normalise_pack(pack)
    if p == "all":
        return True
    allow = _allow_lists().get(p)
    if allow is None:
        return True
    c = str(cls or "").lower()
    if c in allow:
        return True
    if p in _strict_packs():
        return False
    if c in PPE_CLASSES:
        return False                       # PPE only where the pack lists it
    return c in SPECIALIST_CLASSES


# ----------------------------------------------------------------------------- box / evidence floors
def area_ratio(bbox) -> Optional[float]:
    try:
        return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))
    except Exception:
        return None


def keep_detection(cls: str, conf: float, area_ratio_: float, hits: int = 99,
                   small_area: float = None, min_conf: float = None, min_hits: int = None) -> bool:
    """Pure ingest-time gate. Small boxes (normalised area < LABEL_SMALL_AREA) need conf >= LABEL_SMALL_CONF and
    >= LABEL_SMALL_HITS hits; specialist classes are exempt (they carry their own verifier)."""
    if str(cls).lower() in SPECIALIST_CLASSES:
        return True
    small_area = _cfg.LABEL_SMALL_AREA if small_area is None else small_area
    min_conf = _cfg.LABEL_SMALL_CONF if min_conf is None else min_conf
    min_hits = _cfg.LABEL_SMALL_HITS if min_hits is None else min_hits
    if area_ratio_ is not None and area_ratio_ < small_area:
        return conf >= min_conf and hits >= min_hits
    return True


def small_box_ok(cls: str, bbox, duration: float) -> bool:
    """Read-time proxy of the floor (conf/hits are not stored): a tiny box that lived < LABEL_SMALL_MIN_DUR is dropped."""
    if str(cls).lower() in SPECIALIST_CLASSES:
        return True
    a = area_ratio(bbox)
    if a is None or a >= _cfg.LABEL_SMALL_AREA:
        return True
    return float(duration or 0.0) >= _cfg.LABEL_SMALL_MIN_DUR


# ----------------------------------------------------------------------------- CLIP support scoring
class LabelScorer:
    """support(feat, cls) = sim(feat, class ensemble) - max(runner-up class sim, background sim). ``encode_text`` maps
    list[str] -> (n, d) np.ndarray (any norm). Built lazily and cached per instance."""

    def __init__(self, encode_text: Callable[[list], np.ndarray], classes: Iterable[str] = ()):
        self._enc = encode_text
        self._ce: dict[str, np.ndarray] = {}
        self._bg: Optional[np.ndarray] = None
        for c in list(COMPETITORS) + list(classes):
            self._class_emb(c)

    @staticmethod
    def _norm(a):
        a = np.asarray(a, dtype=np.float32)
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)

    def _class_emb(self, c: str) -> np.ndarray:
        if c not in self._ce:
            name = _PROMPT_NAME.get(c, c.replace("_", " "))
            e = self._norm(self._enc([t.format(name) for t in TEMPLATES])).mean(0)
            self._ce[c] = e / max(float(np.linalg.norm(e)), 1e-8)
        return self._ce[c]

    @property
    def bg(self) -> np.ndarray:
        if self._bg is None:
            self._bg = self._norm(self._enc(BACKGROUND_PROMPTS))
        return self._bg

    def support(self, feat, cls: str, exclude: Iterable[str] = ()) -> float:
        f = self._norm(np.asarray(feat, dtype=np.float32).reshape(-1))
        s = float(self._class_emb(cls) @ f)
        ex = {cls, *exclude}
        oth = max((float(e @ f) for c, e in self._ce.items() if c not in ex), default=-1.0)
        bg = float((self.bg @ f).max())
        return s - max(oth, bg)

    def top_two(self, feat) -> tuple:
        f = self._norm(np.asarray(feat, dtype=np.float32).reshape(-1))
        sims = sorted(((float(e @ f), c) for c, e in self._ce.items()), reverse=True)
        return sims[0], sims[1], float((self.bg @ f).max())


# ----------------------------------------------------------------------------- calibration
@lru_cache(maxsize=1)
def load_calibration() -> dict:
    try:
        return json.loads(CAL_PATH.read_text())
    except (OSError, ValueError):
        return {}


def reload_calibration() -> None:
    load_calibration.cache_clear()


def threshold_for(cls: str, cal: dict = None) -> Optional[float]:
    """Minimum CLIP support for ``cls`` to be shown; None = no check (not calibrated)."""
    cal = load_calibration() if cal is None else cal
    if not cal:
        return None
    per = cal.get("per_label", {})
    c = str(cls).lower()
    if c in per:
        return per[c]
    return cal.get("default")


def label_visible(cls: str, bbox=None, duration: float = None, support: float = None,
                  pack: Optional[str] = None, cal: dict = None) -> bool:
    """Search/alert-time visibility of a stored label. support=None skips the CLIP check."""
    c = str(cls or "").lower()
    if not label_allowed(c, pack):
        return False
    if duration is not None and not small_box_ok(c, bbox, duration):
        return False
    if support is not None and c not in SPECIALIST_CLASSES:   # specialists keep their own verifier (recall risk)
        thr = threshold_for(c, cal)
        if thr is not None and support < thr:
            return False
    return True


ROBUST_CLASSES = {"person", "car", "truck", "bus", "motorcycle", "bicycle", "dog", "cat"}   # YOLO is strong here: protect recall


def fit_calibration(rows: Sequence[dict], min_n: int = 4, min_keep_ok: float = 0.85, robust_keep_ok: float = 0.97) -> dict:
    """rows: [{pred, truth, support}] (truth == pred means the label is right).
    Per label: all-correct -> -inf (always keep); all-wrong (n>=3) -> just above the best wrong support (or hide);
    mixed -> threshold with the best (kept correct - kept wrong) subject to keeping >= min_keep_ok of the correct.
    ``default`` = global threshold with the same rule over all rows of non-specialist-robust classes."""
    by = defaultdict(list)
    for r in rows:
        by[str(r["pred"]).lower()].append((float(r["support"]), str(r["truth"]).lower() == str(r["pred"]).lower()))

    def best_thr(pairs, min_keep_ok=min_keep_ok):
        cands = sorted({s for s, _ in pairs})
        cands = [cands[0] - 1e-3] + [(a + b) / 2 for a, b in zip(cands, cands[1:])] + [cands[-1] + 1e-3]
        n_ok = sum(1 for _, o in pairs if o)
        best = (-1e9, cands[0])
        for t in cands:
            ko = sum(1 for s, o in pairs if o and s >= t)
            kb = sum(1 for s, o in pairs if not o and s >= t)
            if n_ok and ko / n_ok < min_keep_ok:
                continue
            sc = ko - kb
            if sc > best[0]:
                best = (sc, t)
        return best[1]

    per = {}
    for c, pairs in by.items():
        n = len(pairs)
        if n < 3:
            continue
        oks = sum(1 for _, o in pairs if o)
        if oks == n:
            per[c] = -1.0
        elif oks == 0:
            per[c] = round(max(s for s, _ in pairs) + 0.005, 4)
        elif n >= min_n:
            per[c] = round(best_thr(pairs, robust_keep_ok if c in ROBUST_CLASSES else min_keep_ok), 4)
    allp = [p for c, ps in by.items() if c not in SPECIALIST_CLASSES for p in ps]
    default = round(best_thr(allp), 4) if allp else None
    return {"default": default, "per_label": per, "n_rows": len(rows), "scorer": "LabelScorer support (class - max(runner-up, bg))"}


# ----------------------------------------------------------------------------- relabel gate
def relabel_decision(yolo_cls: str, scorer: LabelScorer, crop_feat, crop_wh: tuple, margin: float = None,
                     min_px: int = None, allowed: Optional[Iterable[str]] = None) -> str:
    """Return the class to store. Keep the YOLO label unless the crop is large enough (>= LABEL_RELABEL_MIN_PX on
    its short side), a *different* class beats the YOLO class by ``margin`` and also beats every background prompt
    by ``margin`` (doubling the usual margin vs runner-up and background). ``crop_feat``: normalised CLIP feature of
    a 10-20 % padded crop."""
    min_px = _cfg.LABEL_RELABEL_MIN_PX if min_px is None else min_px
    margin = _cfg.LABEL_RELABEL_MARGIN if margin is None else margin
    if min(crop_wh) < min_px or (str(yolo_cls) in SPECIALIST_CLASSES and str(yolo_cls) not in ("moving_object",)):
        return yolo_cls
    (s1, c1), (s2, c2), bg = scorer.top_two(crop_feat)
    if c1 == yolo_cls or c1 in ("moving_object",) or (allowed is not None and c1 not in set(allowed)):
        return yolo_cls
    yolo_s = float(scorer._class_emb(yolo_cls) @ scorer._norm(np.asarray(crop_feat, dtype=np.float32).reshape(-1))) \
        if yolo_cls in scorer._ce else s2
    if s1 - bg >= 2 * margin and s1 - max(s2 if c2 != yolo_cls else -1.0, yolo_s) >= 2 * margin:
        return c1
    return yolo_cls


def padded_box(x1, y1, x2, y2, w, h, pad: float = None):
    """Expand a pixel box by ``pad`` (default LABEL_RELABEL_PAD) per side, clipped to the frame."""
    pad = _cfg.LABEL_RELABEL_PAD if pad is None else pad
    bw, bh = x2 - x1, y2 - y1
    return (max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh)), min(w, int(x2 + pad * bw)), min(h, int(y2 + pad * bh)))


# ----------------------------------------------------------------------------- data-driven class alignment
def cooccurrence(rows: Sequence[dict], window: float = 2.5) -> dict:
    """rows: [{class_name, video_id, start_ts, duration_sec}]. Returns {anchor: {class: P(class row has an anchor
    row within +-window s in its video)}} for the anchors that occur."""
    vids = defaultdict(list)
    for r in rows:
        s = float(r.get("start_ts") or 0.0)
        vids[r.get("video_id")].append((str(r["class_name"]), s, s + float(r.get("duration_sec") or 0.0)))
    cnt = defaultdict(lambda: defaultdict(int))
    tot = defaultdict(int)
    for items in vids.values():
        for c, s, e in items:
            tot[c] += 1
            near = {c2 for c2, s2, e2 in items if max(s, s2 - window) <= min(e, e2 + window)}
            for a in near:
                cnt[a][c] += 1
    return {a: {c: cnt[a][c] / tot[c] for c in tot} for a in cnt}


def cooccurrence_alignment(anchor: str, cls: str, co: dict, pack_classes: Optional[Iterable[str]] = None,
                           cap: float = 0.95, floor: float = 0.03, ref: float = 0.10) -> float:
    """Alignment of a row class with an anchor query class, from data. anchor itself = 1.0; classes outside the pack
    list, or whose rows have the anchor nearby less than ``floor`` of the time = 0; otherwise
    cap * min(1, P(anchor near | class) / ref), i.e. full credit once the class co-occurs >= ``ref`` of the time."""
    if cls == anchor:
        return 1.0
    if pack_classes is not None and cls not in set(pack_classes) and cls not in SPECIALIST_CLASSES:
        return 0.0
    p = co.get(anchor, {}).get(cls, 0.0)
    return 0.0 if p < floor else float(min(cap, cap * p / ref))


def lake_cooccurrence(lake) -> dict:
    """Class co-occurrence of the lake table, cached on the lake and refreshed when the row count changes."""
    try:
        tbl = lake.db.open_table(lake.table_name)
        n = tbl.count_rows()
        c = lake.__dict__.get("_cooc_cache")
        if c and c[0] == n:
            return c[1]
        df = tbl.search().select(["class_name", "video_id", "start_ts", "duration_sec"]).limit(max(n, 1)).to_pandas()
        co = cooccurrence(df.to_dict("records"))
        lake.__dict__["_cooc_cache"] = (n, co)
        return co
    except Exception:
        return {}


def pack_classes(pack: Optional[str] = None) -> Optional[set]:
    p = normalise_pack(pack)
    return None if p == "all" else set(_allow_lists().get(p, set()))


# ----------------------------------------------------------------------------- lake integration (search/alert time)
def _lake_scorer(lake) -> LabelScorer:
    sc = lake.__dict__.get("_label_scorer")
    if sc is None:
        import torch

        def enc(ps):
            with torch.no_grad():
                f = lake.clip_model.encode_text(lake.tokenizer(list(ps)))
            return f.detach().cpu().float().numpy()
        sc = lake.__dict__["_label_scorer"] = LabelScorer(enc)
    return sc


def filter_visible(lake, rows: list, pack: Optional[str] = None, stats: dict = None) -> list:
    """Drop rows whose stored class label is implausible (pack allow-list, small-box floor, calibrated CLIP support).
    Never raises: on any failure the rows are returned unchanged."""
    if not rows or _cfg.env("VITASENSE_LABEL_FILTER", "1") == "0":
        return rows
    try:
        cal = load_calibration()
        feats = {}
        if cal:
            paths = [str(r.get("crop_path") or "") for r in rows if str(r.get("class_name", "")).lower() not in SPECIALIST_CLASSES]
            lake._crop_feats([p for p in paths if p])
            fc = lake.__dict__.get("_crop_feat_cache", {})
            feats = {p: fc[p] for p in paths if p in fc}
        sc = _lake_scorer(lake) if feats else None
        out = []
        for r in rows:
            c = str(r.get("class_name", "")).lower()
            sup = None
            f = feats.get(str(r.get("crop_path") or ""))
            if f is not None and sc is not None and c not in SPECIALIST_CLASSES:
                sup = sc.support(f.reshape(-1).numpy(), c)
            if label_visible(c, r.get("bbox"), r.get("duration_sec"), sup, pack, cal):
                out.append(r)
            elif stats is not None:
                stats["label_hidden"] = stats.get("label_hidden", 0) + 1
        return out
    except Exception:
        return rows


def pet_orphan_ok(hits: int, max_conf: float) -> bool:
    """Evidence floor for an animal only the high-resolution pass found (the primary tracker has no row for it)."""
    return hits >= int(_tuning.get("pets", "min_hits")) and max_conf >= float(_tuning.get("pets", "min_conf"))
