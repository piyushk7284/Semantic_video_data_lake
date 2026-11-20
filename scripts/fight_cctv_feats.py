"""Per-clip training-free fight scores for SCVD + RWF-2000 val (results: evals/results/fight_cctv_feats.jsonl). Usage: python scripts/fight_cctv_feats.py <workdir>
(workdir holds scvd_db/obs_cache; writes <workdir>/fight_feats.jsonl; resumable). Paths: ~/Downloads/SCVD and eval_data/rwf_godseye (HF valiantlynxz/godseye-violence-detection-dataset val/)."""
import glob, json, os, sys, time
import cv2, numpy as np, torch, open_clip
from PIL import Image
sys.path.insert(0, "src")
from vitasense.scenarios import prepare_observations, rules_violence as RV

S = sys.argv[1]; OUT = S + "/fight_feats.jsonl"; DB = S + "/scvd_db"
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["video"] for l in open(OUT)}
vids = []
for f in sorted(glob.glob("/Users/piyushkumar/Downloads/SCVD/SCVD_converted/*/*/*.avi")):
    sp, cls = f.split("/")[-3], f.split("/")[-2]
    vids.append((f, "SCVD", sp, cls))
for f in sorted(glob.glob("eval_data/rwf_godseye/val/*/*/*.avi")):
    cls = f.split("/")[-3]
    vids.append((os.path.abspath(f), "RWF", "val", cls))

dev = "mps" if torch.backends.mps.is_available() else "cpu"
cm, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai"); cm = cm.to(dev).eval()
tok = open_clip.get_tokenizer("ViT-B-32")
FIGHT = ["a surveillance camera photo of people fighting", "a photo of people punching and kicking each other", "a photo of a violent brawl between people"]
CALM = ["a surveillance camera photo of people walking normally", "a photo of people standing and talking", "a photo of an empty street or room", "a photo of people playing or dancing"]
with torch.no_grad():
    T = cm.encode_text(tok(FIGHT + CALM).to(dev)); T = T / T.norm(dim=-1, keepdim=True)

def clip_scores(cap_frames):
    ims = torch.stack([pre(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in cap_frames]).to(dev)
    with torch.no_grad():
        e = cm.encode_image(ims); e = e / e.norm(dim=-1, keepdim=True)
        lg = 100 * e @ T.T
        p = lg.softmax(-1)[:, :len(FIGHT)].sum(-1)
    return p.cpu().numpy()

def read_frames(path, n=8):
    c = cv2.VideoCapture(path); N = int(c.get(7)); fps = c.get(5) or 25.0
    idx = np.linspace(0, max(0, N - 1), n).astype(int); fr = []
    for i in idx:
        c.set(1, int(i)); ok, f = c.read()
        if ok: fr.append(f)
    c.release(); return fr, N / fps, int(c.get(4)) if False else None

def motion(path):
    c = cv2.VideoCapture(path); fps = c.get(5) or 25.0; step = max(1, int(round(fps / 6)))
    prev, vals, i = None, [], 0
    while True:
        ok, f = c.read()
        if not ok: break
        if i % step == 0:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
            if prev is not None: vals.append(float(np.abs(g - prev).mean()))
            prev = g
        i += 1
    c.release()
    v = np.array(vals) if vals else np.zeros(1)
    return float(v.mean()), float(np.percentile(v, 90)), float(v.max())

t0 = time.time(); n = 0
with open(OUT, "a") as fo:
    for f, src, sp, cls in vids:
        if f in done: continue
        try:
            c = cv2.VideoCapture(f); H = int(c.get(4)); W = int(c.get(3)); c.release()
            obs = prepare_observations(f, {"sample_fps": 6.0}, cache_dir=DB + "/obs_cache", passes={"coco", "pose"})
            ts, p = RV.window_probs(obs, {"sample_fps": 6.0})
            p = np.array(p) if len(p) else np.zeros(1)
            srt = np.sort(p)[::-1]
            frames, dur, _ = read_frames(f)
            cs = clip_scores(frames) if frames else np.zeros(1)
            mm, m90, mx = motion(f)
            fo.write(json.dumps({"video": f, "src": src, "split": sp, "cls": cls, "h": H, "w": W, "dur": round(dur, 2),
                                 "pmax": float(srt[0]), "ptop3": float(srt[:3].mean()), "pfrac3": float((p >= 0.3).mean()), "nwin": int(len(p)),
                                 "clip_max": float(cs.max()), "clip_mean": float(cs.mean()),
                                 "mot_mean": mm, "mot_p90": m90, "mot_max": mx}) + "\n"); fo.flush()
        except Exception as e:
            print("ERR", f, e, flush=True)
        n += 1
        if n % 25 == 0: print(n, round(time.time() - t0), "s", flush=True)
print("done", n, round(time.time() - t0), "s")
