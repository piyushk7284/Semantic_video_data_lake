#!/usr/bin/env python3
"""Fetch + convert open annotated datasets into the unified eval schema (evals/datasets/<scenario>.jsonl).

  python scripts/fetch_eval_data.py --list
  python scripts/fetch_eval_data.py --dry-run                 # show what would be downloaded / budget
  python scripts/fetch_eval_data.py --only ucf_crime --only urfall
  python scripts/fetch_eval_data.py                           # everything (local converters + downloads)

Design: every converter writes a "part" (eval_data/_parts/<name>.json: list of records, plus optional
extras); `assemble` merges all parts into evals/datasets/<scenario>.jsonl (idempotent, re-runnable).
Downloads go to the gitignored eval_data/, are per-file (never bulk archives, except range-reads inside
the MOT17 zip), have polite delays, no cookies, and are guarded by a global byte budget (--budget-gb,
default 100) recorded in eval_data/_budget.json. Sources are only read, never modified.
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "evals", "datasets"))
import schema  # noqa: E402

DATA = os.path.join(ROOT, "eval_data")
PARTS = os.path.join(DATA, "_parts")
OUT = os.path.join(ROOT, "evals", "datasets")
BUDGET_FILE = os.path.join(DATA, "_budget.json")
UA = "vitasense-eval-fetch/1.0 (research; polite)"
DELAY = 0.2
GB = 1024 ** 3
STATE = {"dry": False, "budget": 100 * GB}


# ----------------------------------------------------------------------------- helpers
def rel(p: str) -> str:
    return os.path.relpath(os.path.abspath(p), ROOT)


def ffprobe(path: str) -> dict:
    """-> {fps, duration, frames}; zeros when unreadable."""
    try:
        o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=r_frame_rate,avg_frame_rate,nb_frames:format=duration", "-of", "json", path],
                           capture_output=True, text=True, timeout=60).stdout
        j = json.loads(o)
        st = (j.get("streams") or [{}])[0]
        fr = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
        n, d = (fr.split("/") + ["1"])[:2]
        fps = float(n) / float(d) if float(d) else 0.0
        dur = float(j.get("format", {}).get("duration") or 0.0)
        return {"fps": round(fps, 3), "duration": round(dur, 3), "frames": int(st.get("nb_frames") or round(fps * dur))}
    except Exception:  # noqa: BLE001
        return {"fps": 0.0, "duration": 0.0, "frames": 0}


def make_record(video, scenario, intervals, source, licence, negative=False, info=None, **extra):
    info = info or ffprobe(os.path.join(ROOT, video))
    dur = info["duration"]
    ivs = []
    for iv in intervals:
        s, e = float(iv["start"]), float(iv["end"])
        if dur and s >= dur:
            extra["needs_review"] = True
            continue
        if dur and e > dur:
            e = dur
        ivs.append({"start": round(s, 3), "end": round(e, 3), "label": iv["label"]})
    if negative:
        ivs = []
    r = {"video": video, "scenario": scenario, "negative": bool(negative), "intervals": ivs,
         "split": schema.split_for(video), "fps": info["fps"], "duration": dur, "source": source, "licence": licence}
    r.update({k: v for k, v in extra.items() if v is not None})
    return r


def save_part(name: str, records: list, extra: dict | None = None):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, f"{name}.json"), "w") as f:
        json.dump({"records": records, "extra": extra or {}}, f)
    print(f"[{name}] {len(records)} records "
          f"({sum(not r['negative'] for r in records)} pos / {sum(r['negative'] for r in records)} neg)")


# ----- budget / network
def spent() -> int:
    try:
        return int(json.load(open(BUDGET_FILE)).get("bytes", 0))
    except Exception:  # noqa: BLE001
        return 0


_LEDGER_LOCK = threading.Lock()


def _add_spent(n: int):
    with _LEDGER_LOCK:
        os.makedirs(DATA, exist_ok=True)
        json.dump({"bytes": spent() + n}, open(BUDGET_FILE, "w"))


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get("Content-Length") or 0)


class BudgetExceeded(RuntimeError):
    pass


def guard(extra_bytes: int, what: str):
    if spent() + extra_bytes > STATE["budget"]:
        raise BudgetExceeded(f"{what}: would exceed budget ({(spent() + extra_bytes) / GB:.2f} GB > {STATE['budget'] / GB:.2f} GB)")


def fetch(url: str, dest: str, size: int | None = None) -> int:
    """Download one file (skip if present). Checks size first; returns bytes fetched."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return 0
    size = size if size is not None else head_size(url)
    guard(size, url)
    if STATE["dry"]:
        print(f"  [dry-run] would fetch {url} ({size / 1e6:.1f} MB)")
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            n += len(b)
    os.replace(tmp, dest)
    _add_spent(n)
    time.sleep(DELAY)
    return n


def fetch_big(url: str, dest: str, size: int | None = None, retries: int = 3) -> int:
    """Resumable large download via curl (no cookie jar, follows redirects). Ledger counts bytes once, on completion."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0 and not os.path.exists(dest + ".part"):
        return 0
    if size is None:
        try:
            size = head_size(url)
        except Exception:  # noqa: BLE001
            size = 0
    guard(size, url)
    if STATE["dry"]:
        print(f"  [dry-run] would fetch {url} ({size / 1e6:.1f} MB)")
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(retries):
        r = subprocess.run(["curl", "-L", "-sS", "-C", "-", "--fail", "-A", UA, "-o", tmp, url])
        if r.returncode == 0:
            break
        time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"curl failed for {url}")
    n = os.path.getsize(tmp)
    os.replace(tmp, dest)
    _add_spent(n)
    return n


def fetch_ranged(url: str, dest: str, size: int, parts: int = 12) -> int:
    """Large download as `parts` parallel curl Range requests (some hosts throttle single streams); resumable per part."""
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return 0
    guard(size, url)
    if STATE["dry"]:
        print(f"  [dry-run] would fetch {url} ({size / 1e6:.1f} MB) in {parts} ranges")
        return 0
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    step = -(-size // parts)
    rngs = [(i, i * step, min((i + 1) * step, size) - 1) for i in range(parts)]

    def one(r):
        i, a, b = r
        pf = f"{dest}.p{i:02d}"
        for _ in range(8):
            have = os.path.getsize(pf) if os.path.exists(pf) else 0
            if a + have > b:
                return
            subprocess.run(["curl", "-L", "-sS", "--fail", "-A", UA, "-r", f"{a + have}-{b}", "-o", pf + ".tmp", url])
            if os.path.exists(pf + ".tmp"):
                with open(pf, "ab") as f, open(pf + ".tmp", "rb") as g:
                    shutil.copyfileobj(g, f)
                os.remove(pf + ".tmp")
        raise RuntimeError(f"range {i} incomplete")
    with ThreadPoolExecutor(parts) as ex:
        list(ex.map(one, rngs))
    with open(dest, "wb") as out:
        for i, a, b in rngs:
            pf = f"{dest}.p{i:02d}"
            with open(pf, "rb") as g:
                shutil.copyfileobj(g, out, 1 << 22)
            os.remove(pf)
    _add_spent(size)
    return size


def fetch_many(jobs: list, workers: int = 4, big: bool = True) -> int:
    """jobs = [(url, dest, size)]; threaded; failures are reported and skipped (BudgetExceeded stops the pool)."""
    from concurrent.futures import ThreadPoolExecutor
    fn = fetch_big if big else fetch
    tot, errs = 0, []

    def one(j):
        try:
            return fn(j[0], j[1], j[2])
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            errs.append((j[0], e))
            return 0
    with ThreadPoolExecutor(workers) as ex:
        for n in ex.map(one, jobs):
            tot += n
    for u, e in errs[:5]:
        print(f"  [warn] {u}: {type(e).__name__}: {e}")
    if len(errs) > 5:
        print(f"  [warn] ... {len(errs)} failures total")
    return tot


def safe_name(n: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", n)


def hf_url(repo: str, path: str, kind: str = "datasets") -> str:
    return f"https://huggingface.co/{kind}/{repo}/resolve/main/{urllib.parse.quote(path)}"


def hf_tree(repo: str, path: str = "", kind: str = "datasets") -> list:
    u = f"https://huggingface.co/api/{kind}/{repo}/tree/main/{urllib.parse.quote(path)}".rstrip("/")
    return json.loads(get_text(u))


def to_mp4(src: str, dst: str, crf: int = 28, scale_h: int | None = None) -> bool:
    """Transcode any ffmpeg-readable video (avi/AV1/...) to a compact h264 mp4. Returns success."""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    vf = ["-vf", f"scale=-2:{scale_h}"] if scale_h else []
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, *vf, "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-an", dst])
    if r.returncode != 0 and os.path.exists(dst):
        os.remove(dst)
    return r.returncode == 0


def get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (lets zipfile pull single members from a huge zip)."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        self.size = head_size(url)
        self.fetched = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _blk(self, i):
        if i not in self.cache:
            a = i * self.block
            b = min(a + self.block, self.size) - 1
            req = urllib.request.Request(self.url, headers={"User-Agent": UA, "Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                self.cache[i] = r.read()
            self.fetched += len(self.cache[i])
            if len(self.cache) > 8:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out, end = [], min(self.pos + n, self.size)
        while self.pos < end:
            i, o = divmod(self.pos, self.block)
            b = self._blk(i)[o:o + end - self.pos]
            out.append(b)
            self.pos += len(b)
        return b"".join(out)

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def read_zip_member(url: str, info: zipfile.ZipInfo) -> bytes:
    """Stateless single-member read from a remote zip via one Range request (thread-safe, no shared cache)."""
    import struct
    import zlib
    a = info.header_offset
    b = a + 30 + len(info.filename.encode()) + 512 + info.compress_size
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={a}-{b}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                buf = r.read()
            break
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    nlen, elen = struct.unpack("<HH", buf[26:30])
    data = buf[30 + nlen + elen:30 + nlen + elen + info.compress_size]
    return data if info.compress_type == 0 else zlib.decompress(data, -15)


def frames_to_mp4(img_glob_dir: str, pattern: str, fps: float, out: str, crf: int = 26):
    """pattern: printf-style (%06d.jpg) or a shell glob (*.jpg) when it contains '*'."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pt = ["-pattern_type", "glob"] if "*" in pattern else []
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), *pt, "-i", os.path.join(img_glob_dir, pattern),
                    "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", out], check=True)


# ----------------------------------------------------------------------------- local converters
UCF_MAP = {"Arson": ("fire", "fire"), "Explosion": ("explosion", "explosion"), "Shooting": ("weapon", "shooting"),
           "Burglary": ("burglary_intrusion", "burglary"), "Robbery": ("robbery_assault", "robbery"),
           "Assault": ("robbery_assault", "assault"), "Fighting": ("robbery_assault", "fighting"),
           "Abuse": ("robbery_assault", "abuse"), "RoadAccidents": ("person_vehicle", "road_accident")}


UCF_TEST_DIR = os.path.join(DATA, "ucf_crime_test")
UCF_TEST_URL = "https://huggingface.co/datasets/backseollgi/UCF-Crime_TEST_SET/resolve/main/UCF-Crime_TEST_SET.tar.gz"


def ensure_ucf_test():
    """Full UCF-Crime test split (290 videos, 7.8 GB tar.gz from an HF mirror) -> eval_data/ucf_crime_test/; tar removed after extract."""
    if os.path.isdir(UCF_TEST_DIR) and glob.glob(os.path.join(UCF_TEST_DIR, "**/*.mp4"), recursive=True):
        return
    tar = os.path.join(DATA, "_dl", "ucf_test.tar.gz")
    fetch_big(UCF_TEST_URL, tar, 7841518071)
    if STATE["dry"] or not os.path.exists(tar):
        return
    os.makedirs(UCF_TEST_DIR, exist_ok=True)
    subprocess.run(["tar", "-xzf", tar, "-C", UCF_TEST_DIR], check=True)
    os.remove(tar)


def conv_ucf_crime():
    ann = json.load(open(os.path.join(ROOT, "test_dataset/annotations/ucf_crime_temporal_annotations.json")))
    ensure_ucf_test()
    local = {}
    for p in glob.glob(os.path.join(ROOT, "test_dataset/**/*.mp4"), recursive=True) + glob.glob(os.path.join(UCF_TEST_DIR, "**/*.mp4"), recursive=True):
        local.setdefault(os.path.basename(p), p)
    recs, skipped = [], 0
    for name, a in sorted(ann.items()):
        cls = a["class_label"]
        if name not in local:
            skipped += 1
            continue
        if cls == "Normal":
            scen, lab = "normal", "normal"
        elif cls in UCF_MAP:
            scen, lab = UCF_MAP[cls]
        else:
            continue
        v = rel(local[name])
        info = ffprobe(local[name])
        if cls == "Normal":
            recs.append(make_record(v, "normal", [], "UCF-Crime (test)", UCF_LICENCE, True, info))
            continue
        ivs = [{"start": schema.frames_to_sec(s, info["fps"]), "end": schema.frames_to_sec(e, info["fps"]), "label": lab}
               for s, e in a["temporal_spans_frames"] if s >= 0 and e >= 0]
        recs.append(make_record(v, scen, ivs, "UCF-Crime (test, temporal annotations)", UCF_LICENCE, False, info,
                                notes="320x240 low-res; spans converted frames->sec with ffprobe fps"))
    save_part("ucf_crime", recs, {"annotated_not_local": skipped})


UCF_LICENCE = "UCF-Crime: research/non-commercial use (Sultani et al. CVPR'18)"

DEMO_DATASET_MAP = [  # filename prefix -> (scenario, negative, label, note)
    ("fall_staged", "fall", False, "fall"), ("collapse_staged", "fall", False, "collapse"),
    ("sleeping_bed", "fall", True, None), ("night_intrusion", "burglary_intrusion", False, "night_intrusion"),
    ("package_delivery", "normal", True, None), ("parking_lot", "normal", True, None),
    ("highway_traffic", "normal", True, None), ("occupancy_retail", "crowd_count", False, "crowd"),
    ("protest_rally", "crowd_count", False, "crowd"), ("pet_glass_break", "cry_glass_audio", False, "glass_break"),
    ("gunshot_audio_candidate", "cry_glass_audio", False, "gunshot"),
]
MANUAL_ONLY_PREFIX = ("forklift", "unsafe_worker", "stranger_near_vehicle")


def conv_demo_dataset():
    man = json.load(open(os.path.join(ROOT, "demo_dataset/manifest.json")))["clips"]
    recs = []
    for c in man:
        f = c["file"]
        m = next((x for x in DEMO_DATASET_MAP if f.startswith(x[0])), None)
        if not m:
            continue
        path = os.path.join(ROOT, "demo_dataset", f)
        if not os.path.exists(path):
            continue
        info = ffprobe(path)
        whole = [{"start": 0.0, "end": info["duration"], "label": m[3]}] if not m[2] else []
        recs.append(make_record(rel(path), m[1], whole, f"demo_dataset ({c['source_url']})", c["licence"], m[2], info,
                                coarse=True if not m[2] else None, needs_review=True if not m[2] else None,
                                notes=c.get("notes", "")[:200]))
    save_part("demo_dataset", recs)


# coarse windows from visual inspection notes in demo_sources/sources.json (what_you_saw)
WEAPON_WINDOWS = {"weapon_nashville_church_hall_rifle.mp4": (7.0, 13.0), "weapon_nashville_lobby_rifle.mp4": (0.0, 4.0),
                  "weapon_store_counter_handgun_robbery.mp4": (0.0, 6.0)}
SRC_SCENARIO = {11: "fire", 45: "fire", 38: "explosion", 3: "burglary_intrusion", 4: "burglary_intrusion",
                19: "burglary_intrusion", 26: "burglary_intrusion", 28: "loitering_dwell", 20: "crowd_count",
                34: "person_vehicle", 35: "person_vehicle"}


def conv_demo_sources():
    s = json.load(open(os.path.join(ROOT, "demo_sources/sources.json")))["sources"]
    recs = []
    for x in s:
        f = x["file"]
        path = os.path.join(ROOT, "demo_sources", f)
        if not os.path.exists(path):
            continue
        info = ffprobe(path)
        lic = x.get("licence", "unknown")
        if f.startswith("weapon_"):
            a, b = WEAPON_WINDOWS.get(f, (0.0, info["duration"]))
            recs.append(make_record(rel(path), "weapon", [{"start": a, "end": b, "label": "weapon"}], f"demo_sources ({x.get('source_url', '')})",
                                    lic, False, info, coarse=True, needs_review=True,
                                    notes="coarse window from visual notes in sources.json; confirm in manual_todo.md"))
        elif f.startswith("nonweapon_"):
            recs.append(make_record(rel(path), "weapon", [], f"demo_sources negative ({x.get('source', '')})", lic, True, info))
        else:
            by = {}
            for sc in x.get("scenarios_visible", []):
                scen = SRC_SCENARIO.get(sc["scenario_id"])
                if scen and sc.get("confidence") == "seen" and "approx_start_s" in sc:
                    by.setdefault(scen, []).append({"start": sc["approx_start_s"], "end": sc["approx_end_s"], "label": scen})
            for scen, ivs in by.items():
                recs.append(make_record(rel(path), scen, ivs, f"demo_sources ({x.get('source_url', '')[:80]})", lic, False, info,
                                        coarse=True, needs_review=True, notes="approx windows from sources.json notes"))
    # one video may appear in several scenario files (allowed: uniqueness is per file)
    save_part("demo_sources", recs)


ESC_POS = {"crying_baby": "cry", "glass_breaking": "glass"}
ESC_NEG = ["dog", "cat"]
ESC_LOCAL_CANDIDATES = glob.glob("/private/tmp/claude-501/*/*/scratchpad/esc") + glob.glob(os.path.join(DATA, "esc50_src"))


def conv_esc50():
    meta = None
    for d in ESC_LOCAL_CANDIDATES:
        if os.path.exists(os.path.join(d, "meta.csv")):
            meta, src = list(csv.DictReader(open(os.path.join(d, "meta.csv")))), d
            break
    if meta is None:
        meta = list(csv.DictReader(io.StringIO(get_text("https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"))))
        src = None
    recs, fetched = [], 0
    for r in meta:
        cat = r["category"]
        if cat not in ESC_POS and cat not in ESC_NEG:
            continue
        dst = os.path.join(DATA, "esc50", cat, r["filename"])
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            lp = os.path.join(src, "wav", r["filename"]) if src else None
            if lp and os.path.exists(lp):
                if not STATE["dry"]:
                    shutil.copy(lp, dst)
            else:
                fetched += fetch(f"https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{r['filename']}", dst, 441_000)
        if not os.path.exists(dst) and not STATE["dry"]:
            continue
        neg = cat in ESC_NEG
        recs.append(make_record(rel(dst), "cry_glass_audio", [] if neg else [{"start": 0.0, "end": 5.0, "label": ESC_POS.get(cat, cat)}],
                                "ESC-50", "CC BY-NC 3.0 (ESC-50 / Freesound clips, Piczak 2015)", neg,
                                {"fps": 0.0, "duration": 5.0, "frames": 0}, media="audio", coarse=None if neg else True,
                                notes=f"ESC-50 category={cat}; positive interval = whole 5 s clip (clip may be zero-padded)"))
    save_part("esc50", recs, {"downloaded_bytes": fetched})


# ----------------------------------------------------------------------------- downloads
URFALL = "https://fenix.ur.edu.pl/mkepski/ds/data"
URFALL_LIC = "CC BY-NC-SA 4.0 (UR Fall Detection Dataset, Kwolek & Kepski)"


def conv_urfall(n_fall=30, n_adl=40):
    seqs = [f"fall-{i:02d}" for i in range(1, n_fall + 1)] + [f"adl-{i:02d}" for i in range(1, n_adl + 1)]
    lab = {}
    for kind in ("falls", "adls"):
        d = os.path.join(DATA, "urfall", f"urfall-cam0-{kind}.csv")
        fetch(f"{URFALL}/urfall-cam0-{kind}.csv", d)
        if os.path.exists(d):
            for row in csv.reader(open(d)):
                lab.setdefault(row[0], []).append((int(row[1]), int(row[2])))
    recs = []
    for s in seqs:
        dst = os.path.join(DATA, "urfall", f"{s}-cam0.mp4")
        fetch(f"{URFALL}/{s}-cam0.mp4", dst)
        if not os.path.exists(dst):
            continue
        info = ffprobe(dst)
        fr = sorted(lab.get(s, []))
        csv_fps = (info["frames"] / info["duration"]) if info["duration"] else 30.0
        if s.startswith("adl"):
            recs.append(make_record(rel(dst), "fall", [], "UR Fall (ADL sequence)", URFALL_LIC, True, info,
                                    notes="activities of daily living; includes deliberate lying (hard negative)"))
            continue
        zero = [f for f, l in fr if l == 0]
        lying = [f for f, l in fr if l == 1]
        if not zero and not lying:
            continue
        a = zero[0] if zero else max(lying[0] - 20, 0)
        b = next((f for f in lying if f > a), a + 20)
        recs.append(make_record(rel(dst), "fall", [{"start": schema.frames_to_sec(a, csv_fps), "end": schema.frames_to_sec(b, csv_fps),
                                                    "label": "fall"}], "UR Fall (cam0, labels from urfall-cam0-falls.csv)",
                                URFALL_LIC, False, info,
                                notes="interval = first 'temporary pose' (label 0) frame to first lying (label 1) frame; frames->sec via mp4 fps"))
    save_part("urfall", recs)


def conv_omnifall_labels():
    base = "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/labels"
    for n in ("caucafall.csv", "GMDCSA24.csv", "label2id.csv"):
        fetch(f"{base}/{n}", os.path.join(DATA, "omnifall_labels", n), 30_000)
    print("[omnifall] labels only (no videos hosted for staged sets); nothing to convert into records")
    save_part("omnifall", [], {"labels_only": True})


def conv_uca():
    d = os.path.join(DATA, "uca", "UCFCrime_Test.json")
    fetch("https://raw.githubusercontent.com/Xuange923/Surveillance-Video-Understanding/main/UCF%20Annotation/json/UCFCrime_Test.json", d, 842_652)
    if not os.path.exists(d):
        return
    j = json.load(open(d))
    q = {}
    for name, v in j.items():
        base = re.sub(r"\.mp4$", "", name)
        q[base] = [{"text": s.strip(), "intervals": [[round(a, 2), round(b, 2)]]}
                   for s, (a, b) in zip(v["sentences"], v["timestamps"])]
    save_part("uca", [], {"queries": q})


def conv_mot17(seqs=("MOT17-02", "MOT17-04", "MOT17-09"), max_frames=2000):  # full sequences (02: 600, 04: 1050, 09: 525 frames)
    url = "https://motchallenge.net/data/MOT17.zip"
    rf = RangeFile(url)
    zf = zipfile.ZipFile(rf)
    recs = []
    for s in seqs:
        pre = f"MOT17/train/{s}-DPM/"
        names = sorted(n for n in zf.namelist() if n.startswith(pre + "img1/") and n.endswith(".jpg"))[:max_frames]
        if not names:  # layout without the MOT17/ prefix
            pre = f"train/{s}-DPM/"
            names = sorted(n for n in zf.namelist() if n.startswith(pre + "img1/") and n.endswith(".jpg"))[:max_frames]
        if not names:
            print(f"[mot17] {s}: not found in zip")
            continue
        total = sum(zf.getinfo(n).compress_size for n in names)
        guard(total, f"MOT17 {s}")
        out_mp4 = os.path.join(DATA, "mot17", f"{s}.mp4")
        if STATE["dry"]:
            print(f"  [dry-run] MOT17 {s}: {len(names)} frames, {total / 1e6:.0f} MB")
            continue
        fps = 30.0
        try:
            ini = zf.read(pre + "seqinfo.ini").decode()
            fps = float(re.search(r"frameRate=(\d+)", ini).group(1))
        except Exception:  # noqa: BLE001
            pass
        if not os.path.exists(out_mp4):
            tmp = os.path.join(DATA, "mot17", f"_{s}_frames")
            os.makedirs(tmp, exist_ok=True)
            import struct
            import zlib
            infos = [zf.getinfo(n) for n in names]
            lo = min(i.header_offset for i in infos)
            hi = max(i.header_offset + 30 + len(i.filename.encode()) + 512 + i.compress_size for i in infos)
            span = os.path.join(DATA, "mot17", f"_{s}.span")
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={lo}-{min(hi, rf.size) - 1}"})
            with urllib.request.urlopen(req, timeout=300) as r, open(span, "wb") as f:  # one contiguous request
                shutil.copyfileobj(r, f, 1 << 20)
            buf = open(span, "rb").read()
            for i in infos:
                o = i.header_offset - lo
                nlen, elen = struct.unpack("<HH", buf[o + 26:o + 30])
                d = buf[o + 30 + nlen + elen:o + 30 + nlen + elen + i.compress_size]
                open(os.path.join(tmp, os.path.basename(i.filename)), "wb").write(d if i.compress_type == 0 else zlib.decompress(d, -15))
            os.remove(span)
            frames_to_mp4(tmp, "%06d.jpg", fps, out_mp4)
            shutil.rmtree(tmp)
            _add_spent(total)
        gt_dst = os.path.join(DATA, "mot17", f"{s}_gt.txt")
        with open(gt_dst, "wb") as f:  # keep only frames we exported
            for line in zf.read(pre + "gt/gt.txt").decode().splitlines():
                if int(line.split(",")[0]) <= max_frames:
                    f.write((line + "\n").encode())
        info = ffprobe(out_mp4)
        recs.append(make_record(rel(out_mp4), "crowd_count", [{"start": 0.0, "end": info["duration"], "label": "pedestrians"}],
                                "MOT17 (train, DPM variant images, fixed camera)", "CC BY-NC-SA 3.0 (MOTChallenge)", False, info,
                                bboxes=rel(gt_dst), notes=f"full sequence ({len(names)} frames); gt.txt MOT format (frame,id,x,y,w,h,conf,class,vis)"))
    if recs:
        save_part("mot17", recs)


MEVA = "https://mevadata-public-01.s3.amazonaws.com"
MEVA_CLIPS = ["2018-03-07/16/2018-03-07.16-50-01.16-55-01.school.G328", "2018-03-07/16/2018-03-07.16-50-06.16-55-06.school.G336",
              "2018-03-07/16/2018-03-07.16-50-01.16-55-01.admin.G326", "2018-03-07/16/2018-03-07.16-50-07.16-55-07.hospital.G301",
              "2018-03-07/16/2018-03-07.16-50-00.16-55-00.admin.G329"]


def parse_meva_activities(text: str, fps: float = 30.0):
    ivs = []
    for m in re.finditer(r"act3:\s*\{\s*([A-Za-z_]+):.*?timespan:\s*\[\{tsr0:\s*\[(\d+),\s*(\d+)\]", text):
        ivs.append({"start": schema.frames_to_sec(int(m.group(2)), fps), "end": schema.frames_to_sec(int(m.group(3)), fps), "label": m.group(1).lower()})
    return ivs


def conv_meva():
    recs = []
    for k in MEVA_CLIPS:
        base = os.path.basename(k)
        ann_url = f"{MEVA}/examples/annotations/{k}.activities.yml"
        vid_url = f"{MEVA}/drops-123-r13/{k}.r13.avi"
        try:
            ann = get_text(ann_url)
            fetch(vid_url, os.path.join(DATA, "meva", base + ".avi"))
        except BudgetExceeded as e:
            print("[meva]", e)
            break
        except Exception as e:  # noqa: BLE001
            print(f"[meva] {base}: {e}")
            continue
        dst = os.path.join(DATA, "meva", base + ".avi")
        if not os.path.exists(dst):
            continue
        open(os.path.join(DATA, "meva", base + ".activities.yml"), "w").write(ann)
        info = ffprobe(dst)
        fps = info["fps"] or 30.0
        recs.append(make_record(rel(dst), "person_vehicle", parse_meva_activities(ann, fps), "MEVA (static camera, truth activities)",
                                "CC BY 4.0 (MEVA, Kitware/NIST)", False, info, notes="activity labels from examples/annotations/*.activities.yml"))
    if recs:
        save_part("meva", recs)


# ----------------------------------------------------------------------------- expansion converters (100 GB budget)
# ---- XD-Violence (test split, 800 videos, HF mirror jherng/xd-violence; frame-level violent-segment annotations)
XD_REPO = "jherng/xd-violence"
XD_LIC = "XD-Violence (Wu et al. ECCV'20): research/non-commercial; HF mirror jherng/xd-violence (MIT wrapper)"
XD_MAP = {"B1": ("robbery_assault", "fighting"), "B5": ("robbery_assault", "abuse"), "B2": ("weapon", "shooting"),
          "G": ("explosion", "explosion"), "B6": ("person_vehicle", "road_accident")}  # B4 (riot) has no scenario


def parse_xd_name(stem: str):
    """'<id>__#..._label_B1-B2-0' -> ['B1','B2'] (label codes; 'A' = normal)."""
    m = re.search(r"_label_([A-Z0-9-]+)$", stem)
    return [c for c in (m.group(1).split("-") if m else []) if c and c != "0"]


def parse_xd_annotations(text: str) -> dict:
    """test_annotations.txt: '<stem> s1 e1 [s2 e2 ...]' (frames) -> {stem: [(s, e), ...]}."""
    out = {}
    for ln in text.splitlines():
        p = ln.split()
        if len(p) >= 3:
            nums = [int(x) for x in p[1:]]
            out[p[0]] = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
    return out


def xd_records_for(video_rel: str, stem: str, spans, info: dict) -> list:
    """Pure converter: one record per mapped scenario (multi-label videos appear in several files)."""
    codes = parse_xd_name(stem)
    if codes == ["A"] or not codes:  # label A = normal
        return [make_record(video_rel, "normal", [], "XD-Violence (test, normal)", XD_LIC, True, info)]
    recs = []
    fps = info["fps"] or 24.0
    for c in codes:
        if c not in XD_MAP:
            continue
        scen, lab = XD_MAP[c]
        ivs = [{"start": schema.frames_to_sec(s, fps), "end": schema.frames_to_sec(e, fps), "label": lab} for s, e in spans]
        multi = len([k for k in codes if k in XD_MAP]) > 1
        recs.append(make_record(video_rel, scen, ivs, "XD-Violence (test, frame-level segments)", XD_LIC, False, info,
                                coarse=True if multi else None, needs_review=True if (multi or not ivs) else None,
                                notes="movie/YouTube footage (not all CCTV); "
                                      + ("multi-label video: segments are shared by all its violence classes" if multi else "single-class")))
    return recs


def conv_xd_violence():
    ann = parse_xd_annotations(get_text(f"https://huggingface.co/datasets/{XD_REPO}/raw/main/data/test_annotations.txt"))
    files = [x for x in hf_tree(XD_REPO, "data/video/test_videos") if x.get("type") == "file"]
    jobs, items = [], []
    for x in files:
        stem = os.path.basename(x["path"])[:-4]
        dst = os.path.join(DATA, "xd_violence", safe_name(stem) + ".mp4")
        jobs.append((hf_url(XD_REPO, x["path"]), dst, x.get("size", 0)))
        items.append((stem, dst))
    fetch_many(jobs, workers=4)
    recs = []
    for stem, dst in items:
        if os.path.exists(dst):
            recs += xd_records_for(rel(dst), stem, ann.get(stem, []), ffprobe(dst))
    save_part("xd_violence", recs)


# ---- GMDCSA24 (GitHub videos, OmniFall segment labels)
GM_REPO = "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos"
GM_LIC = "GMDCSA-24 (Alam et al.), see repo LICENSE (MIT); labels: OmniFall CC BY-NC-SA 4.0"


def parse_omnifall_csv(text: str) -> dict:
    """OmniFall label csv -> {path: [(label_id, start, end), ...]}."""
    out = {}
    for r in csv.DictReader(io.StringIO(text)):
        out.setdefault(r["path"], []).append((int(r["label"]), float(r["start"]), float(r["end"])))
    return out


def fall_record(video_rel, segs, source, licence, info, **extra):
    """Label 1 ('fall') segments -> positive; none -> ADL negative."""
    falls = [{"start": a, "end": b, "label": "fall"} for l, a, b in segs if l == 1]
    return make_record(video_rel, "fall", falls, source, licence, negative=not falls, info=info, **extra)


def conv_gmdcsa24():
    labels = parse_omnifall_csv(get_text("https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/labels/GMDCSA24.csv"))
    api = f"https://api.github.com/repos/{GM_REPO}/contents"
    jobs, items = [], []
    for subj in range(1, 5):
        for kind in ("ADL", "Fall"):
            d = json.loads(get_text(f"{api}/{urllib.parse.quote(f'Subject {subj}/{kind}')}"))
            for x in d:
                if x["name"].endswith(".mp4"):
                    dst = os.path.join(DATA, "gmdcsa24", f"Subject_{subj}_{kind}_{x['name']}")
                    jobs.append((x["download_url"], dst, x["size"]))
                    items.append((f"Subject_{subj}/{kind}/{x['name'][:-4]}", dst))
    fetch_many(jobs, workers=4)
    recs = []
    for key, dst in items:
        if os.path.exists(dst) and key in labels:
            recs.append(fall_record(rel(dst), labels[key], "GMDCSA24 (home, labels from OmniFall)", GM_LIC, ffprobe(dst)))
    save_part("gmdcsa24", recs)


# ---- UR Fall cam1 (side camera, falls only; frame labels of cam0 are reused => coarse)
def conv_urfall_cam1(n_fall=30):
    d = os.path.join(DATA, "urfall", "urfall-cam0-falls.csv")
    fetch(f"{URFALL}/urfall-cam0-falls.csv", d)
    lab = {}
    for row in csv.reader(open(d)):
        lab.setdefault(row[0], []).append((int(row[1]), int(row[2])))
    recs = []
    for i in range(1, n_fall + 1):
        s = f"fall-{i:02d}"
        dst = os.path.join(DATA, "urfall", f"{s}-cam1.mp4")
        try:
            fetch(f"{URFALL}/{s}-cam1.mp4", dst)
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[urfall_cam1] {s}: {e}")
        if not os.path.exists(dst):
            continue
        info = ffprobe(dst)
        fr = sorted(lab.get(s, []))
        zero = [f for f, l in fr if l == 0]
        lying = [f for f, l in fr if l == 1]
        if not lying:
            continue
        a = zero[0] if zero else max(lying[0] - 20, 0)
        b = next((f for f in lying if f > a), a + 20)
        fps = (info["frames"] / info["duration"]) if info["duration"] else 30.0
        recs.append(make_record(rel(dst), "fall", [{"start": schema.frames_to_sec(a, fps), "end": schema.frames_to_sec(b, fps), "label": "fall"}],
                                "UR Fall (cam1, cam0 frame labels reused)", URFALL_LIC, False, info, coarse=True, needs_review=True,
                                notes="cam1 is a second viewpoint; frame indices assumed synchronised with cam0 labels"))
    save_part("urfall_cam1", recs)


# ---- MEVA: all annotated 5-min clips + short examples (abandon-package / theft)
MEVA_LIC = "CC BY 4.0 (MEVA, Kitware/NIST)"
MEVA_SCEN = {"person_abandons_package": ("abandoned_object", "abandon_package"), "person_steals_object": ("burglary_intrusion", "theft")}


def split_meva_intervals(ivs: list):
    """-> (person_vehicle intervals, {scenario: intervals}) so abandon/theft also land in their own scenario files."""
    extra, pv = {}, []
    for iv in ivs:
        if iv["label"] in MEVA_SCEN:
            sc, lab = MEVA_SCEN[iv["label"]]
            extra.setdefault(sc, []).append({**iv, "label": lab})
        pv.append(iv)
    return pv, extra


def meva_list(prefix: str) -> list:
    out, tok = [], None
    while True:
        u = f"{MEVA}/?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
        x = get_text(u)
        out += re.findall(r"<Key>([^<]*)</Key><LastModified>[^<]*</LastModified><ETag>[^<]*</ETag><Size>(\d+)", x)
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", x)
        if not m:
            return out
        tok = m.group(1)


def conv_meva_full(max_clips: int = int(os.environ.get("MEVA_MAX_CLIPS", 80))):
    """Already-downloaded clips first, then new ones up to max_clips (the S3 bucket is slow from some networks: ~0.1 MB/s)."""
    keys = [k for k, _ in meva_list("examples/annotations/") if k.endswith(".activities.yml")]
    have = lambda k: os.path.exists(os.path.join(DATA, "meva", os.path.basename(k[:-len(".activities.yml")]) + ".avi"))  # noqa: E731
    keys = sorted(keys, key=lambda k: (not have(k), k))[:max_clips]
    pre = [(f"{MEVA}/drops-123-r13/{k[len('examples/annotations/'):-len('.activities.yml')]}.r13.avi",
            os.path.join(DATA, "meva", os.path.basename(k[:-len(".activities.yml")]) + ".avi"), None) for k in keys]
    try:
        for u, d, _ in pre:  # S3 throttles single streams => parallel Range parts per file
            try:
                fetch_ranged(u, d, head_size(u), parts=8)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"[meva_full] {os.path.basename(d)}: {e}")
    except BudgetExceeded as e:
        print("[meva_full]", e)
    recs = []
    for k in keys:
        k0 = k[len("examples/annotations/"):-len(".activities.yml")]
        base = os.path.basename(k0)
        dst = os.path.join(DATA, "meva", base + ".avi")
        try:
            ann = get_text(f"{MEVA}/{k}")
            fetch_big(f"{MEVA}/drops-123-r13/{k0}.r13.avi", dst)
        except BudgetExceeded as e:
            print("[meva_full]", e)
            break
        except Exception as e:  # noqa: BLE001
            print(f"[meva_full] {base}: {e}")
            continue
        if not os.path.exists(dst):
            continue
        open(os.path.join(DATA, "meva", base + ".activities.yml"), "w").write(ann)
        info = ffprobe(dst)
        ivs = parse_meva_activities(ann, info["fps"] or 30.0)
        pv, extra = split_meva_intervals(ivs)
        recs.append(make_record(rel(dst), "person_vehicle", pv, "MEVA (static camera, truth activities)", MEVA_LIC, False, info,
                                notes="activity labels from examples/annotations/*.activities.yml"))
        for sc, iv in extra.items():
            recs.append(make_record(rel(dst), sc, iv, "MEVA (static camera, truth activities)", MEVA_LIC, False, info,
                                    notes="derived from MEVA activity " + ",".join(sorted(MEVA_SCEN))))
    # short example clips for abandon-package / theft (whole clip is the activity)
    for k, sz in meva_list("examples/videos/"):
        n = os.path.basename(k)
        sc = "abandoned_object" if "abandon-package" in n else "burglary_intrusion" if n.endswith("-theft.mp4") else None
        if not sc:
            continue
        dst = os.path.join(DATA, "meva", n)
        fetch_big(f"{MEVA}/{k}", dst, int(sz))
        if os.path.exists(dst):
            info = ffprobe(dst)
            recs.append(make_record(rel(dst), sc, [{"start": 0.0, "end": info["duration"], "label": "abandon_package" if sc == "abandoned_object" else "theft"}],
                                    "MEVA examples/videos (activity-cropped clip)", MEVA_LIC, False, info, coarse=True,
                                    notes="clip is a crop around the activity; whole clip is positive"))
    if recs:
        save_part("meva_full", recs)


# ---- dwell / loitering derived from MOT ground truth
def derive_dwell(gt_lines, fps: float, min_s: float = 8.0, radius_h: float = 1.0, has_class: bool = True) -> list:
    """Pedestrian (class 1) tracks whose box centre stays within `radius_h` x their mean box height for >= min_s.
    Returns [{start, end, id}] merged per id (seconds). Greedy window scan; deterministic."""
    tr = {}
    for ln in gt_lines:
        p = ln.strip().split(",")
        if len(p) < 7 or float(p[6]) == 0 or (has_class and (len(p) < 8 or int(float(p[7])) != 1)):
            continue
        f, i = int(p[0]), int(p[1])
        x, y, w, h = map(float, p[2:6])
        tr.setdefault(i, []).append((f, x + w / 2, y + h / 2, h))
    out = []
    for i, pts in tr.items():
        pts.sort()
        mh = sum(p[3] for p in pts) / len(pts)
        r = radius_h * mh
        a = 0
        best = None
        for b in range(len(pts)):
            while a < b and (abs(pts[b][1] - pts[a][1]) > r or abs(pts[b][2] - pts[a][2]) > r):
                a += 1
            # extend window anchor check: all points in [a,b] within r of pts[a]
            if (pts[b][0] - pts[a][0]) / fps >= min_s:
                best = (a, b) if best is None or (pts[b][0] - pts[a][0]) > (pts[best[1]][0] - pts[best[0]][0]) else best
        if best:
            out.append({"start": round(pts[best[0]][0] / fps, 3), "end": round(pts[best[1]][0] / fps, 3), "id": i})
    return sorted(out, key=lambda d: d["start"])


def dwell_record(video_rel, gt_rel, fps, info, source, licence, min_s=8.0, has_class=True):
    gt = open(os.path.join(ROOT, gt_rel)).read().splitlines()
    d = derive_dwell(gt, fps, min_s=min_s, has_class=has_class)
    ivs = [{"start": x["start"], "end": x["end"], "label": "dwell"} for x in d]
    return make_record(video_rel, "loitering_dwell", ivs, source, licence, negative=not ivs, info=info, bboxes=gt_rel,
                       coarse=True if ivs else None, needs_review=True if ivs else None,
                       notes=f"derived from MOT gt: pedestrian centre stays within 1 body-height for >= {min_s:.0f} s (one interval per track id; overlapping tracks may merge visually)")


def conv_mot17_dwell():
    recs = []
    for s in ("MOT17-02", "MOT17-04", "MOT17-09"):
        mp4 = os.path.join(DATA, "mot17", f"{s}.mp4")
        gt = os.path.join(DATA, "mot17", f"{s}_gt.txt")
        if os.path.exists(mp4) and os.path.exists(gt):
            info = ffprobe(mp4)
            if info["duration"] >= 2 * 10.0:
                recs.append(dwell_record(rel(mp4), rel(gt), info["fps"] or 30.0, info, "MOT17 gt-derived dwell", "CC BY-NC-SA 3.0 (MOTChallenge)", min_s=10.0))
    if recs:
        save_part("mot17_dwell", recs)


# ---- MOT15 (PETS09-S2L1, AVG-TownCentre, TUD-*): fixed cameras, local zip -> mp4 + gt, crowd_count + dwell
MOT15_SEQS = {"PETS09-S2L1": 7.0, "TUD-Stadtmitte": 25.0, "TUD-Campus": 25.0, "ADL-Rundle-6": 30.0, "ADL-Rundle-8": 30.0, "Venice-2": 30.0}  # seq -> fps (no seqinfo.ini in the zip)
MOT15_LIC = "CC BY-NC-SA 3.0 (MOTChallenge 2D MOT 2015; PETS2009 / TownCentre / TUD sequences)"


def conv_mot15():
    zp = os.path.join(DATA, "_dl", "mot15.zip")
    fetch_big("https://motchallenge.net/data/2DMOT2015.zip", zp, 1313257228)
    if not os.path.exists(zp) or STATE["dry"]:
        return
    zf = zipfile.ZipFile(zp)
    names = zf.namelist()
    recs_c, recs_d = [], []
    for s in MOT15_SEQS:
        pre = next((n[:n.index("img1/")] for n in names if f"/{s}/img1/" in n or n.startswith(f"{s}/img1/")), None)
        if pre is None:
            print(f"[mot15] {s}: not in zip")
            continue
        imgs = sorted(n for n in names if n.startswith(pre + "img1/") and n.endswith(".jpg"))
        out_mp4 = os.path.join(DATA, "mot15", f"{s}.mp4")
        fps = MOT15_SEQS[s]
        if not os.path.exists(out_mp4):
            tmp = os.path.join(DATA, "mot15", f"_{s}_frames")
            os.makedirs(tmp, exist_ok=True)
            for n in imgs:
                open(os.path.join(tmp, os.path.basename(n)), "wb").write(zf.read(n))
            frames_to_mp4(tmp, "%06d.jpg", fps, out_mp4)
            shutil.rmtree(tmp)
        gt = os.path.join(DATA, "mot15", f"{s}_gt.txt")
        try:
            open(gt, "wb").write(zf.read(pre + "gt/gt.txt"))
        except KeyError:
            continue
        info = ffprobe(out_mp4)
        src = f"MOT15 {s} (fixed camera)"
        recs_c.append(make_record(rel(out_mp4), "crowd_count", [{"start": 0.0, "end": info["duration"], "label": "pedestrians"}], src, MOT15_LIC,
                                  False, info, bboxes=rel(gt), notes="gt.txt MOT format (frame,id,x,y,w,h,conf,class,vis); MOT15 gt has no class column (all rows pedestrians)"))
        if info["duration"] >= 2 * 10.0:  # too-short clips cannot show 10 s dwell with context
            recs_d.append(dwell_record(rel(out_mp4), rel(gt), fps, info, src + " gt-derived dwell", MOT15_LIC, min_s=10.0, has_class=False))
    save_part("mot15", recs_c + recs_d)


# ---- UniDataPro abandoned-object videos (left-behind item), CC BY-NC-ND; no temporal labels => coarse
def conv_unidata_abandoned():
    recs = []
    for i, sz in enumerate([81063497, 126687440, 74594214, 88984986, 99743055], 1):
        n = f"left-behined_item_{i:04d}.mp4"
        dst = os.path.join(DATA, "unidata_abandoned", n)
        fetch_big(hf_url("UniDataPro/abandoned-object-detection-video", n), dst, sz)
        if os.path.exists(dst):
            info = ffprobe(dst)
            recs.append(make_record(rel(dst), "abandoned_object", [{"start": 0.0, "end": info["duration"], "label": "left_item"}],
                                    "UniDataPro/abandoned-object-detection-video (HF sample)", "CC BY-NC-ND 4.0 (evaluation only, not redistributed)",
                                    False, info, coarse=True, needs_review=True,
                                    notes="object is left behind somewhere in the clip; exact time not labelled in the sample"))
    save_part("unidata_abandoned", recs)



# ---- OmniFall OF-Syn (synthetic, diffusion-generated; deterministic subset of the 12k videos, transcoded AV1 -> h264)
OFSYN_URL = "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/data_files/omnifall-synthetic_av1.tar"
OFSYN_LIC = "OmniFall OF-Syn: CC BY-NC-SA 4.0 (synthetic videos, Kuehne lab / simplexsigil2)"


def pick_syn_subset(labels: dict, members: list, n_fall: int = 250, n_other: int = 150) -> list:
    """Deterministic subset (md5 order): n_fall videos containing a 'fall' (1) segment + n_other without."""
    import hashlib
    by_hash = sorted(members, key=lambda m: hashlib.md5(m.encode()).hexdigest())
    has_fall = lambda m: any(l == 1 for l, _, _ in labels.get(m[2:-4] if m.startswith("./") else m[:-4], []))  # noqa: E731
    falls = [m for m in by_hash if has_fall(m)][:n_fall]
    other = [m for m in by_hash if not has_fall(m) and (m[2:-4] if m.startswith("./") else m[:-4]) in labels][:n_other]
    return falls + other


def conv_omnifall_syn(n_fall=250, n_other=150):
    labels = parse_omnifall_csv(get_text("https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/labels/of-syn.csv"))
    tar = os.path.join(DATA, "_dl", "omnifall_syn.tar")
    fetch_ranged(OFSYN_URL, tar, 9716480000)
    if STATE["dry"] or not os.path.exists(tar):
        return
    raw = os.path.join(DATA, "omnifall_syn_av1")
    if not glob.glob(os.path.join(raw, "**/*.mp4"), recursive=True):
        lst = subprocess.run(["tar", "-tf", tar], capture_output=True, text=True, check=True).stdout.splitlines()
        members = [m for m in lst if m.endswith(".mp4")]
        pick = pick_syn_subset(labels, members, n_fall, n_other)
        os.makedirs(raw, exist_ok=True)
        lf = os.path.join(raw, "_list.txt")
        open(lf, "w").write("\n".join(pick))
        subprocess.run(["tar", "-xf", tar, "-C", raw, "-T", lf], check=True)
    recs = []
    for p in sorted(glob.glob(os.path.join(raw, "**/*.mp4"), recursive=True)):
        key = os.path.relpath(p, raw)[:-4]
        if key not in labels:
            continue
        dst = os.path.join(DATA, "omnifall_syn", safe_name(key) + ".mp4")
        if not to_mp4(p, dst, crf=26):
            continue
        recs.append(fall_record(rel(dst), labels[key], "OmniFall OF-Syn (synthetic, subset)", OFSYN_LIC, ffprobe(dst),
                                notes="synthetic diffusion-generated video; transcoded from AV1"))
    save_part("omnifall_syn", recs)


# ---- Avenue (HF mirror 123zdm/avenue): training videos are normal-only => `normal` negatives
def conv_avenue(max_videos=16):
    tgz = os.path.join(DATA, "_dl", "avenue.tar.gz")
    fetch_big("https://huggingface.co/datasets/123zdm/avenue/resolve/main/avenue.tar.gz", tgz, 2225699602)
    if STATE["dry"] or not os.path.exists(tgz):
        return
    raw = os.path.join(DATA, "avenue_raw")
    if not os.path.isdir(raw):
        os.makedirs(raw)
        subprocess.run(["tar", "-xzf", tgz, "-C", raw], check=True)
    dirs = sorted(d for d in glob.glob(os.path.join(raw, "**/training/frames/*"), recursive=True) if os.path.isdir(d))[:max_videos]
    print(f"[avenue] {len(dirs)} training frame folders found")
    recs = []
    for d in dirs:
        dst = os.path.join(DATA, "avenue", f"avenue_train_{os.path.basename(d)}.mp4")
        if not os.path.exists(dst):
            frames_to_mp4(d, "*.jpg", 25.0, dst)
        recs.append(make_record(rel(dst), "normal", [], "CUHK Avenue (training, normal only)",
                                "CUHK Avenue: research use (Lu et al. ICCV'13); HF mirror 123zdm/avenue", True, ffprobe(dst)))
    save_part("avenue", recs)



# ---- CAUCAFall (Mendeley 7w7fccy7ky v5; public "download all" zip, read member-by-member via HTTP Range; 100 .avi of 8 GB zip)
CAUCA_ZIP = "https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/5"
CAUCA_LIC = "CAUCAFall (Univ. del Cauca, Eraso et al.): CC BY 4.0 (Mendeley Data); labels: OmniFall CC BY-NC-SA 4.0"


def _cauca_loc() -> str:
    r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{redirect_url}", CAUCA_ZIP], capture_output=True, text=True)
    return r.stdout.strip()


def cauca_index(cache: str) -> list:
    """[(name, header_offset, compress_size, file_size, compress_type)] of the .avi members (cached; one ~5 MB range read)."""
    if os.path.exists(cache):
        return json.load(open(cache))
    loc = _cauca_loc()

    class RF(RangeFile):
        def __init__(self, url, size):
            self.url, self.pos, self.block, self.cache, self.size, self.fetched = url, 0, 1 << 20, {}, size, 0
    hdr = subprocess.run(["curl", "-s", "-L", "-r", "0-0", "-D", "-", "-o", "/dev/null", CAUCA_ZIP], capture_output=True, text=True).stdout
    size = int(re.search(r"(?i)content-range:\s*bytes \d+-\d+/(\d+)", hdr).group(1))
    zf = zipfile.ZipFile(RF(loc, size))
    idx = [(i.filename, i.header_offset, i.compress_size, i.file_size, i.compress_type) for i in zf.infolist() if i.filename.endswith(".avi")]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(idx, open(cache, "w"))
    return idx


def conv_caucafall():
    labels = parse_omnifall_csv(open(os.path.join(DATA, "omnifall_labels", "caucafall.csv")).read())
    by_stem = {k.split("/")[-1]: v for k, v in labels.items()}
    idx = cauca_index(os.path.join(DATA, "caucafall", "_index.json"))
    total = sum(i[2] for i in idx)
    guard(total, "CAUCAFall avi members")
    jobs = [i for i in idx if not os.path.exists(os.path.join(DATA, "caucafall", safe_name(os.path.basename(i[0])[:-4]) + ".mp4"))]
    if STATE["dry"]:
        print(f"  [dry-run] CAUCAFall: {len(idx)} avi, {total / 1e9:.2f} GB")
        return
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        name, off, csz, fsz, ctype = i
        stem = os.path.basename(name)[:-4]
        avi = os.path.join(DATA, "caucafall", "_avi", stem + ".avi")
        mp4 = os.path.join(DATA, "caucafall", safe_name(stem) + ".mp4")
        if not os.path.exists(avi):
            zi = zipfile.ZipInfo(name)
            zi.header_offset, zi.compress_size, zi.file_size, zi.compress_type = off, csz, fsz, ctype
            os.makedirs(os.path.dirname(avi), exist_ok=True)
            data = read_zip_member(CAUCA_ZIP, zi)
            open(avi, "wb").write(data)
            _add_spent(csz)
        to_mp4(avi, mp4, crf=26)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, jobs))
    recs = []
    for name, *_ in idx:
        stem = os.path.basename(name)[:-4]
        mp4 = os.path.join(DATA, "caucafall", safe_name(stem) + ".mp4")
        if os.path.exists(mp4) and stem in by_stem:
            recs.append(fall_record(rel(mp4), by_stem[stem], "CAUCAFall (home, labels from OmniFall)", CAUCA_LIC, ffprobe(mp4)))
    save_part("caucafall", recs)



# ---- Bilkent VisiFire fire/smoke clips (small avi; whole-clip labels; host is slow, ~15 KB/s)
BILKENT = "http://signal.ee.bilkent.edu.tr/VisiFire/Demo"
BILKENT_LIC = "Bilkent VisiFire clips (Toreyin et al.): published for research use, no explicit licence; evaluation only"
BILKENT_FIRE = ["40m_PanFire_20060824", "ForestFire1", "barbeq", "controlled1", "controlled2", "controlled3", "fBackYardFire", "fire1",
                "forest1", "forest2", "forest3", "forest4", "forest5"]
BILKENT_SMOKE_POS = ["sBehindtheFence", "sBtFence2", "sMoky", "sParkingLot", "sWasteBasket", "sWindow"]
BILKENT_SMOKE_NEG = ["CarLights1", "CarLights2", "ShorterIsyamNight", "sEmptyR1", "sEmptyR2"]  # false-alarm / empty-scene clips (needs_review)


def conv_bilkent_fire():
    items = [(f"FireClips/{n}", n, "fire", False) for n in BILKENT_FIRE] + [(f"SmokeClips/{n}", n, "smoke", False) for n in BILKENT_SMOKE_POS] \
        + [(f"SmokeClips/{n}", n, "none", True) for n in BILKENT_SMOKE_NEG]
    jobs = [(f"{BILKENT}/{p}.avi", os.path.join(DATA, "bilkent", f"{n}.avi"), None) for p, n, *_ in items]
    fetch_many(jobs, workers=6, big=False)
    recs = []
    for (p, n, lab, neg), (_, avi, _) in zip(items, jobs):
        if not os.path.exists(avi):
            continue
        mp4 = os.path.join(DATA, "bilkent", f"{n}.mp4")
        if not to_mp4(avi, mp4, crf=26):
            continue
        info = ffprobe(mp4)
        recs.append(make_record(rel(mp4), "fire", [] if neg else [{"start": 0.0, "end": info["duration"], "label": lab}], "Bilkent VisiFire clip",
                                BILKENT_LIC, neg, info, coarse=None if neg else True, needs_review=True,
                                notes="whole-clip label; " + ("assumed negative (car lights / empty scene) - verify" if neg else "fire/smoke visible for (most of) the clip")))
    if recs:
        save_part("bilkent_fire", recs)



# ----------------------------------------------------------------------------- manual annotation helper
def manual_review_section() -> list:
    """Counts of records needing human labels in the assembled jsonl files (coarse / needs_review / unlabelled scenarios)."""
    rows = {}
    for p in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
        sc = os.path.basename(p)[:-6]
        if sc in schema.SCENARIOS:
            rows[sc] = schema.load(p)
    out = ["", "## Dataset records that still need human labels (auto-generated counts)", "",
           "| scenario | positives | negatives | coarse | needs_review | what to label |", "|---|---|---|---|---|---|"]
    todo = {"abandoned_object": "UniDataPro clips: time the item is left; MEVA clips are activity crops (fine)",
            "loitering_dwell": "dwell intervals are derived from MOT gt (heuristic); confirm which tracks are really loitering",
            "weapon": "XD-Violence 'shooting' is movie footage; demo_sources windows are coarse",
            "explosion": "XD-Violence multi-label videos share one interval set across classes",
            "robbery_assault": "XD-Violence fighting/abuse: confirm intervals for multi-label videos",
            "fire": "Bilkent/FIRESENSE (if fetched) are whole-clip labels; UCF Arson spans are video-level",
            "fall": "UR Fall cam1 reuses cam0 frame labels (sync assumed)"}
    for sc in schema.SCENARIOS:
        r = rows.get(sc, [])
        out.append(f"| {sc} | {sum(not x['negative'] for x in r)} | {sum(x['negative'] for x in r)} | {sum(bool(x.get('coarse')) for x in r)} | "
                   f"{sum(bool(x.get('needs_review')) for x in r)} | {todo.get(sc, '')} |")
    out += ["", "No open annotated video exists for: PPE, forklift proximity, pet activity, night intrusion, weapon refinement, shoplifting-as-theft scenarios "
            "(these need hand labels or a licensed dataset; see sections above and the Unavailable list in MANIFEST.md)."]
    return out


def conv_manual_todo():
    sheets = os.path.join(DATA, "contact_sheets")
    os.makedirs(sheets, exist_ok=True)
    clips = [p for pat in ("demo_dataset/forklift_*", "demo_dataset/unsafe_worker_*", "demo_dataset/pet_glass_break*",
                           "demo_dataset/night_intrusion_*", "demo_dataset/stranger_near_vehicle*", "demo_sources/weapon_*",
                           "demo_sources/dogs_cctv_yard*", "demo_sources/factory_*", "demo_sources/night*")
             for p in sorted(glob.glob(os.path.join(ROOT, pat)))]
    cands = {}
    for f in ("alerts", "audit_rejected"):
        p = os.path.join(ROOT, "demo_lancedb", f"{f}.json")
        if os.path.exists(p):
            for a in json.load(open(p)):
                cands.setdefault(a.get("video_id"), []).append((f, a))
    lines = ["# Manual annotation TODO (generated by scripts/fetch_eval_data.py --only manual_todo)", "",
             "Scenarios with no open annotated video: PPE, forklift proximity, pet activity, night intrusion, weapon.",
             "For each clip fill the `[ ]` interval slots (seconds) in the table below, then transcribe into `evals/datasets/<scenario>.jsonl` "
             "(or send them back and they will be added). Candidates marked `needs_review` come from existing alerts/rule candidates; "
             "they are NOT ground truth. Contact sheets: one tile every N seconds, row-major, in `eval_data/contact_sheets/` (not committed).", ""]
    for p in clips:
        info = ffprobe(p)
        n = max(1, int(round(info["duration"] / 24))) if info["duration"] else 1
        sheet = os.path.join(sheets, os.path.basename(p) + ".jpg")
        if not os.path.exists(sheet) and not STATE["dry"]:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p, "-vf", f"fps=1/{n},scale=320:-2,tile=6x4", "-frames:v", "1", sheet],
                           check=False)
        lines += [f"## {rel(p)}", f"- duration {info['duration']:.1f}s, fps {info['fps']}, contact sheet: `{rel(sheet)}` (1 tile = {n}s)",
                  "- ground-truth intervals (fill): `scenario=____  start=__  end=__  label=____` | `scenario=____  start=__  end=__  label=____`"]
        for f, a in sorted(cands.get(os.path.basename(p), []), key=lambda x: x[1].get("start", 0))[:12]:
            lines.append(f"  - candidate `needs_review` [{f}] {a.get('scenario_name', '')[:45]}: {a.get('start', 0):.1f}-{a.get('end', 0):.1f}s conf={a.get('confidence')}")
        lines.append("")
    lines += manual_review_section()
    if not STATE["dry"]:
        open(os.path.join(OUT, "manual_todo.md"), "w").write("\n".join(lines))
    print(f"[manual_todo] {len(clips)} clips")


# ----------------------------------------------------------------------------- assemble
def assemble():
    by = {s: [] for s in schema.SCENARIOS}
    queries = {}
    for p in sorted(glob.glob(os.path.join(PARTS, "*.json"))):
        j = json.load(open(p))
        for r in j["records"]:
            by[r["scenario"]].append(r)
        queries.update(j.get("extra", {}).get("queries", {}))
    n_q = 0
    for scen, recs in by.items():
        seen, uniq = set(), []
        for r in recs:
            if r["video"] in seen:
                continue
            seen.add(r["video"])
            q = queries.get(re.sub(r"\.mp4$", "", os.path.basename(r["video"])))
            if q and "ucf" in r["source"].lower():
                r["queries"] = q
                n_q += 1
            uniq.append(r)
        if uniq:
            with open(os.path.join(OUT, f"{scen}.jsonl"), "w") as f:
                for r in uniq:
                    f.write(json.dumps(r) + "\n")
    print(f"[assemble] wrote {sum(1 for s in by if by[s])} scenario files; {n_q} records got UCA queries")
    return by


def stats():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
        for r in schema.load(p):
            rows.append(r)
    return rows


STEPS = {"ucf_crime": conv_ucf_crime, "demo_dataset": conv_demo_dataset, "demo_sources": conv_demo_sources, "esc50": conv_esc50,
         "urfall": conv_urfall, "omnifall": conv_omnifall_labels, "uca": conv_uca, "mot17": conv_mot17, "meva": conv_meva,
         "manual_todo": conv_manual_todo,
         "xd_violence": conv_xd_violence, "gmdcsa24": conv_gmdcsa24, "urfall_cam1": conv_urfall_cam1, "meva_full": conv_meva_full,
         "mot17_dwell": conv_mot17_dwell, "mot15": conv_mot15, "unidata_abandoned": conv_unidata_abandoned,
         "omnifall_syn": conv_omnifall_syn, "caucafall": conv_caucafall, "bilkent_fire": conv_bilkent_fire, "avenue": conv_avenue}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", choices=list(STEPS), help="run only these steps (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="check sizes/budget, download nothing")
    ap.add_argument("--budget-gb", type=float, default=100.0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(STEPS))
        return 0
    STATE["dry"], STATE["budget"] = a.dry_run, int(a.budget_gb * GB)
    os.makedirs(DATA, exist_ok=True)
    print(f"budget {a.budget_gb} GB, already downloaded {spent() / GB:.3f} GB")
    for name in (a.only or list(STEPS)):
        try:
            STEPS[name]()
        except BudgetExceeded as e:
            print(f"[{name}] STOPPED: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")
    if not a.dry_run:
        assemble()
    print(f"total downloaded so far: {spent() / GB:.3f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
