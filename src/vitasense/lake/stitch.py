"""Ingest-time fragmentation control on stored tracklet rows (pure functions, no lake / model access).

The same code runs (a) at the end of a video's ingest on the rows just written and (b) from
``scripts/migrate_lake.py --stitch`` on an existing lake, so both paths give identical results.

Pipeline (``stitch_rows``), each stage idempotent:
  1. continuation: rows with the SAME tracker id that follow each other (<= 1 s apart, e.g. across a 20 s
     chunk edge, where the tracker state is carried but the per-chunk tracklet dict is not) are merged.
  2. re-link: same-class rows with different ids, gap <= RELINK_MAX_GAP_SEC, embedding cosine and spatial
     plausibility (IoU / displacement budget), mutual-best + unambiguous, are merged.
  3. specialist grouping: fire/smoke/weapon/ppe-style rows (ids >= 50000 or specialist classes) of one class
     within SPEC_GROUP_GAP_SEC and near each other become one event row with the real start/end.
  4. min-evidence: drop non-exempt rows with < MIN_HITS hits or < MIN_DUR_SEC span.
A merged row keeps the earliest member's (track_id, start_ts), hence its event_id: re-running changes nothing and
write_records(upsert=True) never duplicates.
"""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np

from vitasense import config as C
from vitasense import tuning as _tuning
from vitasense.lake.ids import make_event_id

SPECIALIST_ID_MIN = _tuning.specialist_id_min()   # vitasense/tuning.json specialists.id_base
SPECIALIST_CLASSES = {"fire", "smoke", "weapon", "knife", "gun", "pistol", "rifle", "explosion",
                      "helmet", "vest", "gloves", "mask", "goggles", "no_helmet", "no_vest", "hardhat",
                      "safety_vest", "boots", "glasses", "ear_protection"}
STRONG_EVENT_TAGS = {"fight_alert", "hazard", "fall_alert"}  # not vehicle_collision: fires on any car overlap
MAX_TIMELINE = 120
_TAG_COLS = ("event_tag", "threat_tag", "pose_tag", "ppe_tag", "gunshot_tag", "intrusion_tag")


# ------------------------------------------------------------------ row helpers
def timeline(row: dict) -> list:
    v = row.get("bbox_timeline")
    if isinstance(v, str):
        try:
            v = json.loads(v) if v.strip().startswith("[") else []
        except Exception:
            v = []
    return [e for e in (v or []) if isinstance(e, dict) and e.get("bbox") and len(e["bbox"]) >= 4]


def hits(row: dict) -> int:
    return max(1, len(timeline(row)))


def span(row: dict) -> float:
    return max(0.0, float(row["end_ts"]) - float(row["start_ts"]))


def max_conf(row: dict) -> float:
    tl = timeline(row)
    return max([float(e.get("max_conf", 0.0) or 0.0) for e in tl] + [0.0])


def is_specialist(row: dict) -> bool:
    return int(row.get("track_id") or 0) >= SPECIALIST_ID_MIN or str(row.get("class_name", "")).lower() in SPECIALIST_CLASSES


def is_exempt(row: dict) -> bool:
    """Short rows that are kept anyway: specialist detections, confident detections, and rows carrying a
    specific event/threat tag. gunshot/intrusion tags are NOT used: they are applied video-wide."""
    if is_specialist(row):
        return True
    if max_conf(row) >= C.MIN_CONF_EXEMPT:
        return True
    if row.get("threat_tag") or row.get("ppe_tag") or row.get("pose_tag") == "fall_detected":
        return True
    return str(row.get("event_tag") or "") in STRONG_EVENT_TAGS


def _first_box(row):
    tl = timeline(row)
    return list(tl[0]["bbox"]) if tl else list(row.get("bbox") or [0, 0, 1, 1])


def _last_box(row):
    tl = timeline(row)
    return list(tl[-1]["bbox"]) if tl else list(row.get("bbox") or [0, 0, 1, 1])


def _area(b):
    return max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def _iou(a, b) -> float:
    xa, ya, xb, yb = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    return inter / (_area(a) + _area(b) - inter + 1e-12)


def _centre(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _unit(v) -> Optional[np.ndarray]:
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else None


def cosine(a: dict, b: dict) -> float:
    ua, ub = _unit(a.get("vector")), _unit(b.get("vector"))
    if ua is None or ub is None or ua.shape != ub.shape:
        return 0.0
    return float(ua @ ub)


def spatial_ok(a: dict, b: dict, gap: float) -> tuple[bool, float]:
    """Is b's first box a plausible continuation of a's last box after `gap` seconds? -> (ok, distance)"""
    la, fb = _last_box(a), _first_box(b)
    iou = _iou(la, fb)
    (cx1, cy1), (cx2, cy2) = _centre(la), _centre(fb)
    dist = math.hypot(cx1 - cx2, cy1 - cy2)
    size = math.sqrt(max(_area(la), _area(fb)))
    ratio = _area(la) / _area(fb)
    if ratio > 4.0 or ratio < 0.25:
        return False, dist
    budget = 0.5 * size + 0.04 + 0.12 * max(0.0, gap)       # half a box plus a walking-speed budget
    return (iou >= 0.1 or dist <= budget), dist


# ------------------------------------------------------------------ merging
def merge_pair(a: dict, b: dict) -> dict:
    """Merge b into a (a is the earlier row and survives with its track_id / start_ts => same event_id)."""
    ha, hb = hits(a), hits(b)
    out = dict(a)
    tid = int(a.get("track_id") or 0)
    tl = {}
    for e in sorted(timeline(a) + timeline(b), key=lambda e: float(e["start_ts"])):
        e = dict(e)
        e["track_id"] = tid
        tl.setdefault(round(float(e["start_ts"]), 2), e)
    ent = list(tl.values())
    if len(ent) > MAX_TIMELINE:
        step = (len(ent) - 1) / float(MAX_TIMELINE - 1)
        ent = [ent[int(round(i * step))] for i in range(MAX_TIMELINE)]
    mc = max(max_conf(a), max_conf(b))
    if ent and mc > 0:
        ent[0]["max_conf"] = round(mc, 2)
    out["bbox_timeline"] = json.dumps(ent)
    out["start_ts"] = min(float(a["start_ts"]), float(b["start_ts"]))
    out["end_ts"] = max(float(a["end_ts"]), float(b["end_ts"]))
    out["duration_sec"] = round(out["end_ts"] - out["start_ts"], 2)
    va, vb = _unit(a.get("vector")), _unit(b.get("vector"))
    if va is not None and vb is not None and va.shape == vb.shape:
        m = _unit(va * ha + vb * hb)
        if m is not None:
            out["vector"] = [float(x) for x in m]
    elif va is None and vb is not None:
        out["vector"] = b.get("vector")
    big = b if _area(b.get("bbox") or [0, 0, 1, 1]) > _area(a.get("bbox") or [0, 0, 1, 1]) else a
    for k in ("bbox", "crop_path", "thumb_path"):
        out[k] = big.get(k, out.get(k))
    if hb > ha and not (is_specialist(a) and not is_specialist(b)):
        out["class_name"] = b.get("class_name", out.get("class_name"))
    for c in _TAG_COLS:
        if c == "ppe_tag":
            items = set(filter(None, (str(a.get(c) or "") + ", " + str(b.get(c) or "")).split(", ")))
            out[c] = ", ".join(sorted(items))
        elif c == "pose_tag":
            out[c] = "fall_detected" if "fall_detected" in (a.get(c), b.get(c)) else (a.get(c) or b.get(c) or "")
        else:
            out[c] = a.get(c) or b.get(c) or ""
    out["gunshot_conf"] = max(float(a.get("gunshot_conf") or 0), float(b.get("gunshot_conf") or 0))
    out["intrusion_score"] = max(float(a.get("intrusion_score") or 0), float(b.get("intrusion_score") or 0))
    return out


def _eid(row: dict) -> str:
    return make_event_id(row.get("video_id") or "", row.get("track_id", 0) or 0, row.get("start_ts", 0.0))


def _pairs_pass(rows: list, cand_fn) -> tuple[list, int]:
    """One greedy mutual-best merge pass. cand_fn(a, b) -> score or None for a (earlier) / b (later)."""
    order = sorted(range(len(rows)), key=lambda i: (float(rows[i]["start_ts"]), float(rows[i]["end_ts"])))
    cands = []
    for ii, i in enumerate(order):
        a = rows[i]
        for j in order[ii + 1:]:
            b = rows[j]
            if float(b["start_ts"]) - float(a["end_ts"]) > C.RELINK_MAX_GAP_SEC + 1e-6:
                break  # sorted by start: later rows only start later (a.end >= a.start so gaps only grow once past)
            s = cand_fn(a, b)
            if s is not None:
                cands.append((s, i, j))
    cands.sort(reverse=True)
    used_a, used_b, merges = set(), set(), []
    # ambiguity guard: a candidate whose runner-up (for either endpoint) is within 0.03 is skipped
    by_a: dict = {}
    by_b: dict = {}
    for s, i, j in cands:
        by_a.setdefault(i, []).append(s)
        by_b.setdefault(j, []).append(s)
    for s, i, j in cands:
        if i in used_a or j in used_b or i in used_b or j in used_a:
            continue
        sa, sb = sorted(by_a[i], reverse=True), sorted(by_b[j], reverse=True)
        if (len(sa) > 1 and sa[0] - sa[1] < 0.03) or (len(sb) > 1 and sb[0] - sb[1] < 0.03):
            if s < 1.5:  # identical-id continuations are never ambiguous
                continue
        used_a.add(i), used_b.add(j)
        merges.append((i, j))
    if not merges:
        return rows, 0
    drop, rep = set(), {}
    for i, j in merges:
        rep[i] = merge_pair(rows[i], rows[j])
        drop.add(j)
    out = [rep.get(k, r) for k, r in enumerate(rows) if k not in drop]
    return out, len(merges)


def _continuation_score(a, b):
    gap = float(b["start_ts"]) - float(a["end_ts"])
    if gap < -0.05 or gap > 1.0:
        return None
    ta, tb = int(a.get("track_id") or 0), int(b.get("track_id") or 0)
    if ta != tb or ta >= 20000 or is_specialist(a) != is_specialist(b):
        return None
    if cosine(a, b) < 0.80:
        return None
    return 2.0 - gap * 0.1


def _relink_score(a, b):
    gap = float(b["start_ts"]) - float(a["end_ts"])
    if gap < -0.05 or gap > C.RELINK_MAX_GAP_SEC:
        return None
    if is_specialist(a) or is_specialist(b) or a.get("class_name") != b.get("class_name"):
        return None
    cos = cosine(a, b)
    if cos < C.RELINK_MIN_COS:
        return None
    ok, dist = spatial_ok(a, b, max(0.0, gap))
    if not ok:
        return None
    return cos - dist - 0.02 * gap


def group_specialists(rows: list) -> tuple[list, int]:
    """Cluster specialist rows of one class by time (gap <= SPEC_GROUP_GAP_SEC) and proximity (centres within
    0.35 of the frame or any IoU), union members into one event row."""
    spec_idx = [i for i, r in enumerate(rows) if is_specialist(r)]
    by_cls: dict = {}
    for i in spec_idx:
        by_cls.setdefault(str(rows[i].get("class_name")), []).append(i)
    drop, rep, n = set(), {}, 0
    for idxs in by_cls.values():
        idxs.sort(key=lambda i: float(rows[i]["start_ts"]))
        clusters: list = []   # each: [indices], running end, last boxes
        for i in idxs:
            r = rows[i]
            placed = False
            for cl in clusters:
                if float(r["start_ts"]) - cl["end"] <= C.SPEC_GROUP_GAP_SEC:
                    near = any(_iou(_last_box(rows[k]), _first_box(r)) > 0 or
                               math.hypot(*(np.subtract(_centre(_last_box(rows[k])), _centre(_first_box(r))))) <= 0.35
                               for k in cl["idx"][-3:])
                    if near:
                        cl["idx"].append(i)
                        cl["end"] = max(cl["end"], float(r["end_ts"]))
                        placed = True
                        break
            if not placed:
                clusters.append({"idx": [i], "end": float(r["end_ts"])})
        for cl in clusters:
            if len(cl["idx"]) < 2:
                continue
            ms = sorted(cl["idx"], key=lambda k: (float(rows[k]["start_ts"]), int(rows[k].get("track_id") or 0)))
            cur = rows[ms[0]]
            for k in ms[1:]:
                cur = merge_pair(cur, rows[k])
                drop.add(k)
                n += 1
            rep[ms[0]] = cur
    return [rep.get(k, r) for k, r in enumerate(rows) if k not in drop], n


def min_evidence(rows: list) -> tuple[list, int]:
    keep = []
    for r in rows:
        if is_exempt(r) or (hits(r) >= C.MIN_HITS and span(r) >= C.MIN_DUR_SEC):
            keep.append(r)
    return keep, len(rows) - len(keep)


def _stitch_once(rows, continuation, relink, group, evidence):
    stats = {"continuation": 0, "relinked": 0, "spec_grouped": 0, "dropped_min_evidence": 0}
    cur = [dict(r) for r in rows]
    if continuation:
        for _ in range(8):
            cur, n = _pairs_pass(cur, _continuation_score)
            stats["continuation"] += n
            if not n:
                break
    if relink:
        for _ in range(8):
            cur, n = _pairs_pass(cur, _relink_score)
            stats["relinked"] += n
            if not n:
                break
    if group:
        cur, stats["spec_grouped"] = group_specialists(cur)
    if evidence:
        cur, stats["dropped_min_evidence"] = min_evidence(cur)
    return cur, stats


def stitch_rows(rows: list, *, continuation=True, relink=True, group=True, evidence=True) -> tuple[list, dict]:
    """rows: dicts of ONE video (scalar columns + vector). Returns (new_rows, stats). new_rows is the full
    replacement set; rows whose event_id is absent from it are to be deleted, changed ones upserted.
    Runs to a fixpoint (<= 4 rounds) so a second run on its own output changes nothing."""
    tot = {"rows_in": len(rows), "continuation": 0, "relinked": 0, "spec_grouped": 0, "dropped_min_evidence": 0}
    cur = rows
    for _ in range(4):
        cur, st = _stitch_once(cur, continuation, relink, group, evidence)
        for k, v in st.items():
            tot[k] += v
        if not any(st.values()):
            break
    tot["rows_out"] = len(cur)
    return cur, tot


def diff_rows(old: list, new: list) -> tuple[list, list]:
    """-> (event_ids to delete, rows to upsert) between an old and a stitched row set."""
    old_ids = {_eid(r): r for r in old}
    new_ids = {_eid(r): r for r in new}
    delete = [e for e in old_ids if e not in new_ids]
    changed = []
    for e, r in new_ids.items():
        o = old_ids.get(e)
        if o is None or float(o["end_ts"]) != float(r["end_ts"]) or o.get("bbox_timeline") != r.get("bbox_timeline") \
                or o.get("class_name") != r.get("class_name") or any(o.get(c) != r.get(c) for c in _TAG_COLS):
            changed.append(r)
    return delete, changed


def hysteresis_ok(floor: float, conf: float, active: bool) -> bool:
    """Specialist event hysteresis: a detection opens an event only at floor*SPEC_OPEN_MULT, but an already
    open event is kept while conf stays above SPEC_KEEP_RATIO * open threshold (never below the detector floor)."""
    if not C.STITCH_ENABLED:
        return True
    open_thr = floor * C.SPEC_OPEN_MULT
    return conf >= (max(floor, C.SPEC_KEEP_RATIO * open_thr) if active else open_thr)
