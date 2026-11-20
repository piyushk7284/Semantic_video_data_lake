#!/usr/bin/env python
"""CLIP / image-text model benchmark: speed, text->crop retrieval, zero-shot scenario-verifier AUC.

  PYTHONPATH=src .venv/bin/python scripts/bench_clip.py prep
  PYTHONPATH=src .venv/bin/python scripts/bench_clip.py run --model ViT-B-32 --pretrained openai
Outputs go to bench_work/clip (never into the lake). Hold /private/tmp/claude-501/heavy.lock around `run`.
"""
from __future__ import annotations
import argparse, json, os, random, resource, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "bench_work" / "clip"
random.seed(0)

CLASSES_MIN = 12
PER_CLASS = 40
FALL_FRAMES = 8
LABELS = ROOT / "evals/validation/person_labels.json"

# scenario prompts: (positive prompts, hard-negative prompts)
PROMPTS = {
    "fall": (["a person lying on the floor after a fall", "a person who has collapsed on the ground"],
             ["a person standing", "a person sitting on a chair", "a person walking", "a person bending over", "an empty room"]),
    "fire": (["a photo of a fire with flames", "a photo of thick smoke and fire"],
             ["a photo of a normal indoor scene", "a photo of a street with vehicles", "a photo of people walking", "a photo of an empty parking lot", "a photo of a factory floor"]),
    "weapon": (["a person holding a gun", "a person pointing a firearm"],
               ["a person holding a phone", "a person holding a tool", "a person carrying a bag", "a person walking", "an empty scene"]),
}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# ------------------------------------------------------------------ prep (no models)
def cmd_prep(a):
    import cv2, lancedb
    WORK.mkdir(parents=True, exist_ok=True)
    meta = {}
    # (a) retrieval crops
    t = lancedb.connect(str(ROOT / "demo_lancedb")).open_table("video_tracklets")
    df = t.search().select(["class_name", "crop_path"]).limit(100000).to_pandas()
    df = df[df.crop_path.map(lambda p: Path(p).exists())]
    # one crop per (path); require reasonably sized crop
    vc = df.class_name.value_counts()
    keep = [c for c in vc.index if vc[c] >= CLASSES_MIN]
    crops = []
    for c in keep:
        sub = df[df.class_name == c].sample(min(PER_CLASS, vc[c]), random_state=0)
        crops += [(r.crop_path, c) for r in sub.itertuples()]
    meta["crops"] = crops
    # (b) scenario images
    fr = WORK / "frames"; fr.mkdir(exist_ok=True)
    lab = json.load(open(LABELS))["6"]
    items = []
    for role, key in (("pos", "pos"), ("neg", "neg")):
        for rel in lab[key]:
            p = ROOT / rel
            cap = cv2.VideoCapture(str(p)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            paths = []
            for k in range(FALL_FRAMES):
                idx = int((k + 0.5) / FALL_FRAMES * max(n - 1, 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, im = cap.read()
                if not ok: continue
                im = cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])))
                o = fr / f"{p.stem}_{k}.jpg"; cv2.imwrite(str(o), im); paths.append(str(o))
            if paths: items.append(dict(group=p.stem, role=role, imgs=paths))
    meta["fall_clips"] = items
    # evidence images (single frames, 'fN.jpg'); keyword -> scenario labels
    ev = sorted(p for p in (ROOT / "evals/scenario_evidence").glob("*_f[0-9].jpg"))
    fire_kw = ("fire", "flame", "smoke")
    meta["evidence"] = [dict(path=str(p), fire=any(k in p.name.lower() for k in fire_kw),
                             weapon="weapon" in p.name.lower()) for p in ev]
    # extra negatives: frames from non-fire demo sources for fire/weapon
    neg_src = ["parking_lot_wide_fixed_0_154s", "factory_press_line_camA_compilation", "road_intersection_thailand_fixed",
               "dogs_cctv_yard", "home_ring_indoor_break_in_wm", "night_home_invasion_cam11"]
    extra = []
    for s in neg_src:
        cap = cv2.VideoCapture(str(ROOT / "demo_sources" / f"{s}.mp4")); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for k in range(4):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + .5) / 4 * n)); ok, im = cap.read()
            if ok:
                im = cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])))
                o = fr / f"src_{s}_{k}.jpg"; cv2.imwrite(str(o), im); extra.append(str(o))
    meta["extra_neg"] = extra
    json.dump(meta, open(WORK / "meta.json", "w"))
    print(len(crops), "crops", len(set(c for _, c in crops)), "classes;", len(items), "fall clips;", len(ev), "evidence;", len(extra), "extra neg")


# ------------------------------------------------------------------ run
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg): return None
    g = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
    return float(g)


def cmd_run(a):
    import torch, open_clip
    from PIL import Image
    meta = json.load(open(WORK / "meta.json"))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tag = f"{a.model}__{a.pretrained}".replace("/", "_")
    r0 = rss_mb()
    t0 = time.perf_counter()
    model, _, pre = open_clip.create_model_and_transforms(a.model, pretrained=a.pretrained)
    tok = open_clip.get_tokenizer(a.model)
    model = model.to(dev).eval()
    load_s = time.perf_counter() - t0
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)

    @torch.no_grad()
    def enc_text(txts):
        e = model.encode_text(tok(txts).to(dev)); return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def enc_imgs(paths, bs=64):
        out = []
        for i in range(0, len(paths), bs):
            x = torch.stack([pre(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(dev)
            e = model.encode_image(x); out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    res = dict(model=a.model, pretrained=a.pretrained, device=dev, params_m=round(nparam, 1), load_s=round(load_s, 2))
    # ---- speed: batch 64 pre-processed tensor, image-embed only
    crops = [p for p, _ in meta["crops"]]
    x = torch.stack([pre(Image.open(p).convert("RGB")) for p in crops[:64]]).to(dev)
    with torch.no_grad():
        for _ in range(3): model.encode_image(x)
        sync(); ts = []
        for _ in range(5):
            t = time.perf_counter(); model.encode_image(x); sync(); ts.append(time.perf_counter() - t)
    res["img_crops_per_s_bs64"] = round(64 / float(np.median(ts)), 1)
    # incl. preprocessing (end-to-end from jpg)
    t = time.perf_counter(); enc_imgs(crops[:128]); res["e2e_crops_per_s"] = round(128 / (time.perf_counter() - t), 1)
    tt = []
    for _ in range(10):
        t = time.perf_counter(); enc_text(["a photo of a person", "a photo of a car", "a dog", "a gun"]); sync(); tt.append(time.perf_counter() - t)
    res["text_ms_4prompts"] = round(float(np.median(tt)) * 1000, 1)
    if dev == "mps": res["mps_mem_mb"] = round(torch.mps.driver_allocated_memory() / 1e6)
    res["rss_mb"] = round(rss_mb()); res["rss_delta_mb"] = round(rss_mb() - r0)
    # ---- (a) retrieval
    ci = enc_imgs(crops); cls = np.array([c for _, c in meta["crops"]])
    names = sorted(set(cls)); res["dim"] = int(ci.shape[1])
    ct = enc_text([f"a photo of a {c}" for c in names])
    S = ct @ ci.T                                    # classes x crops
    h1 = h5 = p10 = 0
    for k, c in enumerate(names):
        o = np.argsort(-S[k]); h1 += cls[o[0]] == c; h5 += any(cls[o[:5]] == c); p10 += (cls[o[:10]] == c).mean()
    res["retrieval"] = dict(n_crops=len(crops), n_classes=len(names), hit1=round(h1 / len(names), 3),
                            hit5=round(h5 / len(names), 3), p10=round(p10 / len(names), 3),
                            img2cls_top1=round(float((np.array(names)[(ci @ ct.T).argmax(1)] == cls).mean()), 3))
    # ---- (b) verifier AUC
    def margin(E, key):
        pp, nn = PROMPTS[key]; P = enc_text(pp); N = enc_text(nn)
        return (E @ P.T).max(1) - (E @ N.T).max(1)
    v = {}
    allimgs = [p for c in meta["fall_clips"] for p in c["imgs"]]
    E = enc_imgs(allimgs); m = margin(E, "fall"); i = 0; pos, neg = [], []
    for c in meta["fall_clips"]:
        s = m[i:i + len(c["imgs"])]; i += len(c["imgs"])
        (pos if c["role"] == "pos" else neg).append(float(s.max()))
    v["fall_clip_auc_max"] = round(auc(pos, neg), 3); v["fall_n"] = [len(pos), len(neg)]
    ev = meta["evidence"]; EE = enc_imgs([e["path"] for e in ev] + meta["extra_neg"])
    nev = len(ev)
    for key in ("fire", "weapon"):
        mm = margin(EE, key); lab = np.array([e[key] for e in ev] + [False] * len(meta["extra_neg"]))
        v[f"{key}_auc"] = round(auc(mm[lab], mm[~lab]), 3); v[f"{key}_n"] = [int(lab.sum()), int((~lab).sum())]
        v[f"{key}_auc_evidence_neg_only"] = round(auc(mm[:nev][lab[:nev]], mm[:nev][~lab[:nev]]), 3)
    # NOTE: the 08_weapon_* evidence frames show no visible weapon (night street) -> weapon AUC is meaningless; excluded.
    v["mean_auc"] = round(float(np.mean([v["fall_clip_auc_max"], v["fire_auc"]])), 3)
    res["verifier"] = v
    (WORK / f"res_{tag}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prep").set_defaults(f=cmd_prep)
    r = sp.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--pretrained", required=True); r.set_defaults(f=cmd_run)
    a = ap.parse_args(); a.f(a)
