#!/usr/bin/env python
"""Frame-level firearm-detector benchmark on the Gun Action Recognition frames (scripts/prep_gun_dataset.py).

    scripts/heavy.sh env PYTHONPATH=src .venv/bin/python scripts/eval_gun_frames.py run [--model a,b] [--imgsz 1280]
    PYTHONPATH=src .venv/bin/python scripts/eval_gun_frames.py report

run: each ultralytics-loadable candidate in scripts/eval_weapon_models.CANDS, full frame at --imgsz, conf floor 0.05; detections of the
     model's gun classes are cached (evals/results/_cache/gun_frames/<model>_<imgsz>.json). One model at a time (8 GB machine).
report: on the held-out TEST scene groups: recall@IoU0.3 on handgun / machine-gun frames and the false-positive FRAME rate on No_Gun frames,
        at thresholds chosen on DEV (the conf where dev No_Gun FP-frame rate <= 2 %), plus AP@0.3 -> evals/results/gun_frames.{md,json}."""
from __future__ import annotations
import argparse, importlib.util, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
DATA = ROOT / "eval_data" / "gun_action"
CACHE = ROOT / "evals" / "results" / "_cache" / "gun_frames"
OUT = ROOT / "evals" / "results"


def cands():
    spec = importlib.util.spec_from_file_location("ewm", ROOT / "scripts" / "eval_weapon_models.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.CANDS


def manifest(n_dev=150):
    rows = [json.loads(x) for x in (DATA / "manifest.jsonl").read_text().splitlines()]
    test = [r for r in rows if r["split"] == "test"]
    dev = [r for r in rows if r["split"] == "dev" and r["cls"] in ("handgun", "none")]
    keep = []
    for c in ("handgun", "none"):
        d = [r for r in dev if r["cls"] == c]
        keep += d[:: max(1, len(d) // n_dev)]
    return test + keep


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def run(a):
    from ultralytics import YOLO
    C = cands()
    if a.weights:   # --weights path --name tag: our own fine-tuned model (single class "gun")
        C = {a.name: (a.weights, {"gun"}, 640, "fine-tuned")}
        a.model = a.name
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = manifest()
    names = a.model.split(",") if a.model else list(C)
    for n in names:
        f, gun, _, note = C[n]
        out = CACHE / f"{n}_{a.imgsz}.json"
        if out.exists() and not a.force:
            continue
        if not Path(f).exists():
            print("skip (no weights)", n, flush=True); continue
        try:
            m = YOLO(str(f))
        except Exception as e:
            print("skip (cannot load)", n, type(e).__name__, flush=True); continue
        ids = {i for i, nm in m.names.items() if str(nm).lower() in gun}
        if not ids:
            print("skip (no gun class)", n, m.names, flush=True); continue
        t0 = time.time(); det = {}
        for r in rows:
            res = m.predict(str(DATA / r["img"]), imgsz=a.imgsz, conf=0.05, verbose=False, device=os.environ.get("WEAPON_DEV", "mps"))[0]
            det[r["img"]] = [[*map(float, b.xyxy[0].tolist()), float(b.conf[0])] for b in res.boxes if int(b.cls[0]) in ids]
        dt = time.time() - t0
        json.dump(dict(model=n, imgsz=a.imgsz, ms_per_frame=round(1000 * dt / len(rows), 1), det=det), open(out, "w"))
        print(f"{n}: {len(rows)} frames {dt:.0f}s ({1000*dt/len(rows):.0f} ms/frame)", flush=True)
        del m
        import gc; gc.collect()
        try:
            import torch; torch.mps.empty_cache()
        except Exception:
            pass


def ap(items, npos):
    """items: [(conf, is_tp)] -> AP (area under precision-recall, all-point)."""
    items = sorted(items, key=lambda x: -x[0]); tp = fp = 0; pts = []
    for c, ok in items:
        tp += ok; fp += (not ok)
        pts.append((tp / max(npos, 1), tp / (tp + fp)))
    ap_, prev = 0.0, 0.0
    for i, (r, p) in enumerate(pts):
        p = max(q for _, q in pts[i:]); ap_ += (r - prev) * p; prev = r
    return ap_


def val_groups():
    spec = importlib.util.spec_from_file_location("pgt", ROOT / "scripts" / "prep_gun_train.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return {g for (f, g), sp in m.groups_split().items() if f == "No_Gun" and sp == "val"}


def report(a):
    rows = {r["img"]: r for r in manifest()}
    res = []
    for f in sorted(CACHE.glob(f"*_{a.imgsz}.json")):
        d = json.load(open(f)); det = d["det"]

        def hit(r, thr):
            return any(iou(b[:4], g) >= a.iou for b in det[r["img"]] if b[4] >= thr for g in r["boxes"])

        def anyfp(r, thr):
            return any(b[4] >= thr for b in det[r["img"]])
        dev_neg = [r for r in rows.values() if r["split"] == "dev" and r["cls"] == "none"]
        if d["model"].startswith("gun_"):   # fine-tuned on dev scenes: pick the threshold on VAL-group No_Gun frames only (never trained on)
            vg = val_groups()
            dev_neg = [r for r in dev_neg if r["group"] in vg]
        thr = next((t / 100 for t in range(5, 100) if sum(anyfp(r, t / 100) for r in dev_neg) / max(len(dev_neg), 1) <= a.fp), 1.0)
        out = dict(model=d["model"], ms=d["ms_per_frame"], thr=thr)
        for c in ("handgun", "machine_gun"):
            pos = [r for r in rows.values() if r["split"] == "test" and r["cls"] == c]
            if pos:
                out[f"rec_{c}"] = round(sum(hit(r, thr) for r in pos) / len(pos), 3)
                items = []
                for r in pos:
                    used = set()
                    for b in sorted(det[r["img"]], key=lambda b: -b[4]):
                        m = next((gi for gi, g in enumerate(r["boxes"]) if gi not in used and iou(b[:4], g) >= a.iou), None)
                        if m is not None:
                            used.add(m); items.append((b[4], 1))
                        else:
                            items.append((b[4], 0))
                out[f"ap_{c}"] = round(ap(items, sum(len(r["boxes"]) for r in pos)), 3)
        neg = [r for r in rows.values() if r["split"] == "test" and r["cls"] == "none"]
        out["fp_frames"] = round(sum(anyfp(r, thr) for r in neg) / max(len(neg), 1), 3)
        gneg = [r for r in rows.values() if r["split"] == "test" and r["cls"] == "handgun"]
        out["n"] = dict(handgun=len(gneg), none=len(neg))
        res.append(out)
    res.sort(key=lambda o: -(o.get("ap_handgun", 0)))
    OUT.mkdir(exist_ok=True)
    json.dump(res, open(OUT / "gun_frames.json", "w"), indent=1)
    L = [f"# Firearm detectors on held-out Gun Action frames (imgsz {a.imgsz}, IoU>={a.iou}, threshold = dev No_Gun FP-frame rate <= {a.fp:.0%})\n",
         "| model | thr | handgun recall | handgun AP | machine-gun recall | No_Gun FP frames | ms/frame |", "|---|---|---|---|---|---|---|"]
    for o in res:
        L.append(f"| {o['model']} | {o['thr']:.2f} | {o.get('rec_handgun','-')} | {o.get('ap_handgun','-')} | {o.get('rec_machine_gun','-')} | {o['fp_frames']} | {o['ms']} |")
    (OUT / "gun_frames.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["run", "report"])
    ap_.add_argument("--model", default="")
    ap_.add_argument("--imgsz", type=int, default=1280)
    ap_.add_argument("--force", action="store_true")
    ap_.add_argument("--weights", default="")
    ap_.add_argument("--name", default="gun_ft")
    ap_.add_argument("--iou", type=float, default=0.3)
    ap_.add_argument("--fp", type=float, default=0.02)
    a = ap_.parse_args()
    (run if a.cmd == "run" else report)(a)
