"""Small-object weapon pipeline (scenario 27): person-anchored, high-resolution weapon inference.

Why: the specialist weights (weapon_yolov8_cctv.pt) were trained on large, close-up guns. On a 720p/1080p CCTV frame a
handgun is 15-20 px, and downscaled to 640 it is 8-10 px: the model then fires on static car parts / lamps and misses the
real gun. This module keeps the work cheap and puts the pixels where a gun can be:

  1. crop the black pillar/letter-box bars away (frame statistics)             -> `content_rect`
  2. motion-gate a LOW-rate (hr_fps) small-person detection (COCO yolo11s at high imgsz on the cropped frame) so static
     scenes cost almost nothing                                                  -> `HRPass`
  3. IoU person tracks; for each tracked person crop an expanded hand/arm region, upscale it to the weapon model's
     native scale (640) and run the weapon model on that crop                    -> `HRPass._weapon_on_person`
  4. suppress static hits (same place for > static_span seconds, or no motion on a vehicle/furniture box) and require a
     person's hand/arm zone                                                      -> `static_hit_flags`, `in_arm_zone`
  5. temporal voting per person track -> 'possible'/'probable' tiers (same label vocabulary as flags.weapon_flags)
                                                                                 -> `hr_flags`

Everything except `HRPass` is pure (numpy / lists) and unit-tested (tests/scenarios/test_weapon_hr.py).
Observations are stored in `obs.extras["weapon_hr"]` as plain lists so they pickle/JSON cheaply:
  persons [t, tid, conf, x1, y1, x2, y2]      (normalised to the FULL frame, bars included)
  hits    [t, tid, conf, x1, y1, x2, y2, mot, scale_idx]  weapon boxes on person crops; mot = mean abs grey change inside
  objs    [t, cls, conf, x1, y1, x2, y2]      vehicles / furniture (static-object context)
"""
from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger("scenarios.weapon_hr")

DEFAULT_WEIGHTS = "weapon_yolov8_cctv.pt"
PERSON_COCO = 0
OBJ_COCO = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 56: "chair", 57: "couch", 59: "bed",
            60: "dining table", 62: "tv", 63: "laptop"}

# pass (inference) settings
PASS_DEFAULTS = dict(
    weapon_hr=True,            # master switch: run the pass (observations) and use it in rule_weapon
    weapon_weights=DEFAULT_WEIGHTS,   # weapon model used for the person crops (drop-in replacement point)
    hr_fps=4.0,                # frame rate of the motion-gated high-res pass
    hr_person_conf=0.15,       # low: a person only ANCHORS a crop, the weapon evidence decides
    hr_person_imgsz=0,         # 0 = 1.25x the cropped frame's long side (small people), clamped to [640, 1280]
    hr_conf=0.08,              # weapon-model conf stored for offline voting (flags filter higher)
    hr_max_persons=3,          # anchored people per frame (largest/most confident first)
    hr_ghost_s=1.0,            # carry a track's last box for this long when the detector misses the person (0 = off)
    hr_min_person_px=40,       # person boxes shorter than this (px, full res) are not anchored (a gun would be < 6 px)
    hr_person_motion=0.004,    # share of changed pixels inside the expanded person region needed to anchor it (static crowds cost nothing); 0 = off
    hr_crop_scales=(1.8,),     # crop side = scale * max(person w, h); several scales = several weapon-model passes per person
    hr_weapon_imgsz=640,
    hr_motion_px=0.0006,       # share of pixels (160 px wide grey) that changed by > 25 -> frame is 'active'
    hr_hold_s=1.0,             # keep detecting this long after the last active frame
    hr_idle_s=3.0,             # ... and at least once per idle period (a person standing still holding a gun)
)
# flag (voting) settings; tuned from the non-gun positives and the negatives (evals/results/weapon_pipeline.md)
FLAG_DEFAULTS = dict(
    hr_vote_conf=0.10,         # a hit below this is ignored
    hr_window=2.5,             # s: sliding window for votes of one person track
    hr_gap=1.5,                # s: gap that closes a vote cluster
    hr_min_possible_votes=3,   # distinct sample times with a (non-static, arm-zone) hit
    hr_min_probable_votes=5,
    hr_possible_conf=0.20,     # best conf inside the window
    hr_probable_conf=0.35,
    hr_arm_pad=0.6,            # arm zone = person box padded by this fraction of its size (arms reach out)
    hr_static_iou=0.5,         # same-place test for static suppression
    hr_static_span=1.5,        # s: a hit that stays in one place this long is a fixture (car part / lamp), not a held gun
    hr_min_motion=0.0,         # extra: mean abs grey change inside the box must exceed this (0 = off)
    hr_max_rel_area=0.5,       # weapon box area / person box area
    hr_max_person_h=0.30,      # only SMALL people (box height / frame height) are anchored: large ones are covered by the legacy 640-px path
)


# ───────────────────────── geometry ─────────────────────────

def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def content_rect(col_max, row_max, thr: float = 24.0, min_bar_frac: float = 0.02, min_keep: float = 0.5):
    """Pillar/letter-box detection from per-column / per-row MAX grey over a few frames (a black bar stays below `thr`
    in every frame; real content, even at night, has bright pixels somewhere in the column). Only bars that touch the
    frame edge and are >= min_bar_frac wide are removed; at least `min_keep` of each axis must remain.
    -> (x0, y0, x1, y1) in pixels (x1/y1 exclusive)."""
    def span(v):
        n = len(v)
        lo = 0
        while lo < n and v[lo] < thr:
            lo += 1
        hi = n
        while hi > lo and v[hi - 1] < thr:
            hi -= 1
        if lo < min_bar_frac * n:
            lo = 0
        if n - hi < min_bar_frac * n:
            hi = n
        if hi - lo < min_keep * n:
            return 0, n
        return lo, hi
    x0, x1 = span(np.asarray(col_max, dtype=np.float32))
    y0, y1 = span(np.asarray(row_max, dtype=np.float32))
    return int(x0), int(y0), int(x1), int(y1)


def person_crop(box, rect, scale: float = 1.8, min_side: int = 96):
    """Expanded hand/arm region around a person box. box/rect are pixel xyxy; the crop is a square of side
    scale*max(w,h) (>= min_side), centred slightly above the person's centre (arms reach upwards), shifted/clamped
    inside `rect`. -> (x1, y1, x2, y2) ints."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    side = max(min_side, scale * max(bw, bh))
    rw, rh = rect[2] - rect[0], rect[3] - rect[1]
    side = min(side, rw, rh)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2 - 0.08 * bh
    x1 = min(max(rect[0], cx - side / 2), rect[2] - side)
    y1 = min(max(rect[1], cy - side / 2), rect[3] - side)
    return int(round(x1)), int(round(y1)), int(round(x1 + side)), int(round(y1 + side))


def in_arm_zone(w, p, pad: float = 0.6, max_rel_area: float = 0.5) -> bool:
    """Weapon box centre inside the person box padded by `pad` of its size (arms/hands reach out of the box), box not
    bigger than max_rel_area of the person box."""
    pw, ph = p[2] - p[0], p[3] - p[1]
    if pw <= 0 or ph <= 0:
        return False
    if (w[2] - w[0]) * (w[3] - w[1]) > max_rel_area * pw * ph:
        return False
    cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
    return p[0] - pad * pw <= cx <= p[2] + pad * pw and p[1] - pad * ph <= cy <= p[3] + 0.1 * ph


# ───────────────────────── tracking ─────────────────────────

class IoUTracker:
    """Greedy IoU person tracker (a track survives `max_age` seconds of misses). Deliberately tiny; the weapon voting only
    needs 'the same person over a few seconds', not identities."""

    def __init__(self, iou_thr: float = 0.25, max_age: float = 1.5):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def ghosts(self, t: float, seen: list, hold: float) -> list:
        """(tid, last box) of tracks not matched at `t` but seen within `hold` s (the person detector flickers on small
        people; the last box still anchors the hand zone)."""
        return [(k, v["box"]) for k, v in self.tracks.items() if k not in seen and 0 < t - v["t"] <= hold]

    def update(self, t: float, boxes: list) -> list[int]:
        """boxes: list of xyxy (normalised or px, consistently). -> track id per box."""
        for k in [k for k, v in self.tracks.items() if t - v["t"] > self.max_age]:
            del self.tracks[k]
        pairs = sorted(((iou(tr["box"], b), k, i) for k, tr in self.tracks.items() for i, b in enumerate(boxes)), reverse=True)
        ids: list = [None] * len(boxes)
        used: set = set()
        for ov, k, i in pairs:
            if ov < self.iou_thr:
                break
            if ids[i] is None and k not in used:
                ids[i] = k
                used.add(k)
        for i, b in enumerate(boxes):
            if ids[i] is None:
                ids[i] = self.next_id
                self.next_id += 1
            self.tracks[ids[i]] = dict(box=b, t=t)
        return ids


# ───────────────────────── static suppression ─────────────────────────

def static_hit_flags(hits, iou_thr: float = 0.5, span: float = 1.5, min_conf: float = 0.0, cell: float = 0.06) -> list[bool]:
    """hits: rows [t, tid, conf, x1, y1, x2, y2, ...]. A hit is STATIC when the hits overlapping it (IoU >= iou_thr, or
    centres closer than half the larger box side, boxes of similar size; any person track) are present at times spanning
    >= `span` s: a gun that is held and used moves; a car part / lamp / sign never does. Neighbourhood, not transitive
    chaining, so a slowly drifting object is not merged into a fixture. Hits below `min_conf` do not count as neighbours.
    Spatial hashing keeps it near-linear on long videos. -> one bool per hit (True = reject)."""
    n = len(hits)
    out = [False] * n
    idx = [i for i in range(n) if hits[i][2] >= min_conf]
    if not idx:
        return out
    A = np.asarray([hits[i][:7] for i in idx], dtype=np.float64)
    t, bx = A[:, 0], A[:, 3:7]
    w, h = bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]
    cx, cy = (bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2
    side = np.maximum(w, h)
    grid: dict = {}
    for k in range(len(idx)):
        grid.setdefault((int(cx[k] // cell), int(cy[k] // cell)), []).append(k)
    for k in range(len(idx)):
        gx, gy = int(cx[k] // cell), int(cy[k] // cell)
        cand = np.asarray([j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in grid.get((gx + dx, gy + dy), ())], dtype=np.int64)
        if len(cand) > 600:                                   # a huge fixture cluster: an even sample of it is enough to prove the span
            cand = cand[np.linspace(0, len(cand) - 1, 600).astype(np.int64)]
            cand = np.union1d(cand, [k])
        ix1, iy1 = np.maximum(bx[k, 0], bx[cand, 0]), np.maximum(bx[k, 1], bx[cand, 1])
        ix2, iy2 = np.minimum(bx[k, 2], bx[cand, 2]), np.minimum(bx[k, 3], bx[cand, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        ua = w[k] * h[k] + w[cand] * h[cand] - inter
        io = np.where(ua > 0, inter / np.where(ua > 0, ua, 1), 0.0)
        sa = np.maximum(side[k], side[cand])
        sb = np.minimum(side[k], side[cand])
        near = (np.hypot(cx[k] - cx[cand], cy[k] - cy[cand]) < 0.5 * sa) & (sb >= 0.5 * sa)
        same = cand[(io >= iou_thr) | near]
        if len(same) and t[same].max() - t[same].min() >= span:
            out[idx[k]] = True
    return out


# ───────────────────────── voting ─────────────────────────

def hr_flags(hits, persons, cfg: dict | None = None) -> list[dict]:
    """Temporal voting per person track over the surviving hits.
    hits: rows [t, tid, conf, x1, y1, x2, y2, mot]; persons: rows [t, tid, conf, x1, y1, x2, y2] (for the arm zone).
    -> [{tier, start, end, votes, max_conf, mean_conf, box, pbox, tid, n_static, why}] time ordered.
    A vote = one distinct sample time. Hits that are static (see static_hit_flags), outside the person's arm zone, or
    below hr_vote_conf / hr_min_motion do not vote. `possible`: >= hr_min_possible_votes in hr_window with best conf >=
    hr_possible_conf; `probable`: >= hr_min_probable_votes and best conf >= hr_probable_conf."""
    c = {**FLAG_DEFAULTS, **(cfg or {})}
    allhits = list(hits)
    hits = [h for h in allhits if h[2] >= c["hr_vote_conf"]]
    if not hits:
        return []
    # static test against ALL stored hits (low-conf ones still prove a fixture sits there), verdict kept for the voting hits
    st_all = static_hit_flags(allhits, c["hr_static_iou"], c["hr_static_span"])
    static = [s for h, s in zip(allhits, st_all) if h[2] >= c["hr_vote_conf"]]
    pers = {}
    for p in persons:
        pers.setdefault((p[1], round(p[0], 3)), p)
    good = []
    for h, st in zip(hits, static):
        if st:
            continue
        if c["hr_min_motion"] and len(h) > 7 and h[7] < c["hr_min_motion"]:
            continue
        p = pers.get((h[1], round(h[0], 3)))
        if p is None or p[6] - p[4] > c["hr_max_person_h"] or not in_arm_zone(h[3:7], p[3:7], c["hr_arm_pad"], c["hr_max_rel_area"]):
            continue
        good.append((h, p))
    n_static = sum(static)
    by_tid: dict = {}
    for h, p in good:
        by_tid.setdefault(h[1], []).append((h, p))
    out = []
    for tid, rows in by_tid.items():
        best_at: dict = {}
        for h, p in rows:                       # one vote per sample time (best conf)
            if h[0] not in best_at or h[2] > best_at[h[0]][0][2]:
                best_at[h[0]] = (h, p)
        ts = sorted(best_at)
        clusters, cur = [], [ts[0]]
        for t in ts[1:]:
            if t - cur[-1] <= c["hr_gap"]:
                cur.append(t)
            else:
                clusters.append(cur)
                cur = [t]
        clusters.append(cur)
        for cl in clusters:
            best = None
            for i, t0 in enumerate(cl):
                win = [t for t in cl[i:] if t - t0 <= c["hr_window"]]
                conf = max(best_at[t][0][2] for t in win)
                score = (len(win), conf)
                if best is None or score > best[0]:
                    best = (score, win, conf)
            (_v, conf), win, _ = best
            votes = len(win)
            tier = None
            if votes >= c["hr_min_probable_votes"] and conf >= c["hr_probable_conf"]:
                tier = "probable"
            elif votes >= c["hr_min_possible_votes"] and conf >= c["hr_possible_conf"]:
                tier = "possible"
            if tier is None:
                continue
            bh, bp = max((best_at[t] for t in win), key=lambda r: r[0][2])
            out.append(dict(tier=tier, start=cl[0], end=cl[-1], votes=votes, max_conf=round(conf, 3),
                            mean_conf=round(float(np.mean([best_at[t][0][2] for t in win])), 3),
                            box=[round(float(x), 4) for x in bh[3:7]], pbox=[round(float(x), 4) for x in bp[3:7]], tid=tid,
                            n_static=n_static,
                            why=f"{votes} person-anchored votes in {c['hr_window']:.1f}s (non-static, arm zone), max conf {conf:.2f}"))
    return sorted(out, key=lambda f: f["start"])


# ───────────────────────── the pass (needs models) ─────────────────────────

class HRPass:
    """Streaming person-anchored high-res weapon pass. feed(t, full_res_bgr_frame) at ~hr_fps; result() -> dict."""

    def __init__(self, cfg: dict | None = None, device: str | None = None):
        from . import observations as O
        self.c = {**PASS_DEFAULTS, **{k: v for k, v in (cfg or {}).items() if k in PASS_DEFAULTS}}
        self.O = O
        self.dev = device or O._device()
        self.coco = O._yolo("yolo11s.pt")
        self.wm = O._yolo(self.c["weapon_weights"])
        self.wnames = {int(k): str(v).lower() for k, v in self.wm.names.items()}
        self.trk = IoUTracker()
        self.rect = None
        self.col_max = self.row_max = None
        self.n_probe = 0
        self.prev_small = None
        self.prev_gray = None
        self.last_active = -1e9
        self.last_det = -1e9
        self.persons: list = []
        self.hits: list = []
        self.objs: list = []
        self.stats = dict(frames=0, det_frames=0, crops=0, hit_boxes=0)

    # -- helpers
    def _predict(self, model, img, **kw):
        """predict one image or a list of images -> list of Results (mps op gaps fall back to cpu)."""
        try:
            return model.predict(img, verbose=False, device=self.dev, **kw)
        except Exception as e:
            logger.warning("weapon_hr: %s failed on %s (%s); retry cpu", model, self.dev, e)
            self.dev = "cpu"
            return model.predict(img, verbose=False, device="cpu", **kw)

    def _probe_rect(self, fr):
        import cv2
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        cm, rm = g.max(axis=0).astype(np.float32), g.max(axis=1).astype(np.float32)
        self.col_max = cm if self.col_max is None else np.maximum(self.col_max, cm)
        self.row_max = rm if self.row_max is None else np.maximum(self.row_max, rm)
        self.n_probe += 1
        if self.n_probe >= 3 or self.rect is None:
            self.rect = content_rect(self.col_max, self.row_max)

    def _active(self, t, crop) -> bool:
        import cv2
        g = cv2.cvtColor(cv2.resize(crop, (160, max(8, int(160 * crop.shape[0] / crop.shape[1]))), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.int16)
        act = False
        if self.prev_small is not None and self.prev_small.shape == g.shape:
            frac = float((np.abs(g - self.prev_small) > 25).mean())
            act = frac >= self.c["hr_motion_px"]
        else:
            act = True
        self.prev_small = g
        if act:
            self.last_active = t
        return act or (t - self.last_active) <= self.c["hr_hold_s"] or (t - self.last_det) >= self.c["hr_idle_s"]

    # -- main
    def feed(self, t: float, fr) -> None:
        import cv2
        H, W = fr.shape[:2]
        self.stats["frames"] += 1
        if self.n_probe < 3 or self.rect is None:
            self._probe_rect(fr)
        x0, y0, x1, y1 = self.rect
        cont = fr[y0:y1, x0:x1]
        if not self._active(t, cont):
            return
        self.last_det = t
        self.stats["det_frames"] += 1
        gray = cv2.cvtColor(cont, cv2.COLOR_BGR2GRAY)
        imgsz = self.c["hr_person_imgsz"] or int(min(1280, max(640, -(-int(1.25 * max(cont.shape[:2])) // 32) * 32)))
        r = self._predict(self.coco, cont, imgsz=imgsz, conf=self.c["hr_person_conf"], classes=[PERSON_COCO, *OBJ_COCO])[0]
        pb = []
        if r.boxes is not None and len(r.boxes):
            for b, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                bx = [float(b[0]) + x0, float(b[1]) + y0, float(b[2]) + x0, float(b[3]) + y0]
                if int(cl) == PERSON_COCO:
                    if bx[3] - bx[1] >= self.c["hr_min_person_px"]:
                        pb.append((bx, float(cf)))
                elif cf >= 0.3:
                    self.objs.append([round(t, 3), OBJ_COCO[int(cl)], round(float(cf), 3), round(bx[0] / W, 4), round(bx[1] / H, 4),
                                      round(bx[2] / W, 4), round(bx[3] / H, 4)])
        pb.sort(key=lambda p: -p[1] * (p[0][3] - p[0][1]))
        ids = self.trk.update(t, [p[0] for p in pb])             # tracks first (stable ids), then pick whom to anchor
        ghosts = self.trk.ghosts(t, ids, self.c["hr_ghost_s"]) if self.c["hr_ghost_s"] else []
        cand = list(zip(pb, ids)) + [((g[1], 0.0), g[0]) for g in ghosts]      # conf 0.0 = carried-over box
        if self.c["hr_person_motion"] and self.prev_gray is not None and self.prev_gray[0].shape == gray.shape:
            dm = self._diff_map(gray)
            cand = [c_ for c_ in cand if self._moving(dm, c_[0][0], x0, y0)]
        cand = cand[: self.c["hr_max_persons"]]
        pb, ids = [c_[0] for c_ in cand], [c_[1] for c_ in cand]
        crops = []                                           # (tid, x1, y1, scale, input) for ONE batched weapon-model call
        for (bx, cf), tid in zip(pb, ids):
            self.persons.append([round(t, 3), int(tid), round(cf, 3), round(bx[0] / W, 4), round(bx[1] / H, 4), round(bx[2] / W, 4), round(bx[3] / H, 4)])
            for si, cs in enumerate(self.c["hr_crop_scales"]):
                cx1, cy1, cx2, cy2 = person_crop(bx, self.rect, cs)
                cr = fr[cy1:cy2, cx1:cx2]
                if cr.size == 0:
                    continue
                sc = self.c["hr_weapon_imgsz"] / max(cr.shape[:2])
                crops.append((tid, cx1, cy1, sc, si, cv2.resize(cr, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)))
        if crops:
            self.stats["crops"] += len(crops)
            res = self._predict(self.wm, [c[5] for c in crops], imgsz=self.c["hr_weapon_imgsz"], conf=self.c["hr_conf"])
            for (tid, cx1, cy1, sc, si, _inp), rr in zip(crops, res):
                self._collect(t, rr, tid, cx1, cy1, sc, gray, W, H, si)
        self.prev_gray = (gray, (x0, y0))

    def _diff_map(self, gray):
        """Binary map (1/4 resolution) of pixels that changed by > 25 grey levels since the previous high-res sample."""
        import cv2
        d = cv2.absdiff(gray, self.prev_gray[0])
        return (cv2.resize(d, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) > 25).astype(np.uint8)

    def _moving(self, dm, box, ox, oy) -> bool:
        x1, y1, x2, y2 = person_crop(box, self.rect, 1.3, min_side=16)
        a = dm[max(0, int((y1 - oy) / 4)): int((y2 - oy) / 4) + 1, max(0, int((x1 - ox) / 4)): int((x2 - ox) / 4) + 1]
        return a.size > 0 and float(a.mean()) >= self.c["hr_person_motion"]

    def _collect(self, t, r, tid, cx1, cy1, s, gray, W, H, si=0):
        if r.boxes is None or not len(r.boxes):
            return
        for b, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            if self.wnames.get(int(cl), "") not in ("weapon", "gun", "pistol", "knife", "handgun", "rifle", "firearm"):
                continue
            bx = [cx1 + float(b[0]) / s, cy1 + float(b[1]) / s, cx1 + float(b[2]) / s, cy1 + float(b[3]) / s]
            mot = 0.0
            if self.prev_gray is not None:
                pg, (ox, oy) = self.prev_gray
                gx1, gy1, gx2, gy2 = (int(max(0, bx[0] - ox)), int(max(0, bx[1] - oy)), int(min(gray.shape[1], bx[2] - ox)), int(min(gray.shape[0], bx[3] - oy)))
                if gx2 > gx1 and gy2 > gy1 and pg.shape == gray.shape:
                    mot = float(np.abs(gray[gy1:gy2, gx1:gx2].astype(np.int16) - pg[gy1:gy2, gx1:gx2].astype(np.int16)).mean())
            self.stats["hit_boxes"] += 1
            self.hits.append([round(t, 3), int(tid), round(float(cf), 3), round(bx[0] / W, 4), round(bx[1] / H, 4), round(bx[2] / W, 4),
                              round(bx[3] / H, 4), round(mot, 2), si])

    def result(self) -> dict:
        return dict(rect=list(self.rect) if self.rect else None, persons=self.persons, hits=self.hits, objs=self.objs, stats=self.stats,
                    weights=self.c["weapon_weights"], cfg={k: self.c[k] for k in ("hr_fps", "hr_person_conf", "hr_conf", "hr_crop_scales", "hr_person_imgsz")})


def run_pass(obs, windows=None, max_seconds=None, cfg: dict | None = None, device: str | None = None) -> None:
    """Standalone driver (own decode at hr_fps over `windows`): fills obs.extras['weapon_hr'] and marks the pass done."""
    from . import observations as O
    if "weapon_hr" in obs.done:
        return
    p = HRPass(cfg, device)
    for t, fr in O.iter_frames(obs.video_path, p.c["hr_fps"], windows, max_seconds, max_side=100000):
        p.feed(t, fr)
    obs.extras["weapon_hr"] = p.result()
    obs.done.add("weapon_hr")
