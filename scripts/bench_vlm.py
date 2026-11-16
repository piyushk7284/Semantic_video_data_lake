"""VLM benchmark: replays cached candidates/contact sheets through one model and compares with cached verdicts.

Run ONE model per process (8 GB machine):
  PYTHONPATH=src .venv/bin/python scripts/bench_vlm.py --model mlx-community/Qwen3.5-4B-MLX-4bit \
      --sample sample.json --out out.json [--max-tokens 64] [--scale 0.75] [--compact] [--limit N]
sample.json: list of {key, cand, base} (cand = a candidates.json entry, base = the cached verdict).
Reads only; never writes to demo_lancedb.
"""
from __future__ import annotations

import argparse, gc, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def swap_mb() -> float:
    try:
        o = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        return float(o.split("used = ")[1].split("M")[0])
    except Exception:
        return -1.0


COMPACT = ('Reply with ONLY one JSON object: {"verdict": "yes" | "no" | "uncertain", "confidence": <0.0-1.0>, "reason": "<max 12 words>"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = production default (100; 200 pet)")
    ap.add_argument("--scale", type=float, default=1.0, help="downscale contact sheet by this factor")
    ap.add_argument("--compact", action="store_true", help="shorter JSON reason")
    ap.add_argument("--style", default="full", help="prompt style: full | short")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-pet-focus", action="store_true")
    ap.add_argument("--swap-abort-mb", type=float, default=500)
    a = ap.parse_args()

    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    from PIL import Image
    import importlib
    V = importlib.import_module("blue_lakehouse.scenarios.verify")
    from blue_lakehouse.scenarios.schema import Candidate

    swap0 = swap_mb()
    t0 = time.time()
    model, proc = load(a.model)
    cfg = load_config(a.model)
    load_s = time.time() - t0
    rows = json.load(open(a.sample))
    if a.limit:
        rows = rows[: a.limit]
    tmpd = tempfile.mkdtemp(prefix="bench_vlm_")
    mx.reset_peak_memory()

    def ask(img, prompt, mt):
        if a.scale != 1.0:
            im = Image.open(img).convert("RGB")
            im = im.resize((max(28, int(im.width * a.scale)), max(28, int(im.height * a.scale))), Image.Resampling.LANCZOS)
            img = os.path.join(tmpd, "s.jpg"); im.save(img, quality=90)
        kw = {"enable_thinking": True} if a.thinking else {}
        fp = apply_chat_template(proc, cfg, prompt, num_images=1, **kw)
        t = time.time()
        r = generate(model, proc, fp, [img], max_tokens=mt, temp=0.0, verbose=False)
        dt = time.time() - t
        mx.synchronize(); mx.clear_cache()
        return r.text, dt, getattr(r, "generation_tokens", 0), getattr(r, "prompt_tokens", 0)

    res = []
    for i, r in enumerate(rows):
        c = Candidate(**r["cand"])
        base = r["base"]
        sheet = base["sheet_path"]
        n = len(base.get("evidence_paths") or []) or 3
        prompt = V.build_prompt(c, n, a.style)
        if a.compact and c.scenario_id != 17:
            prompt = prompt.replace(prompt[prompt.index("Reply with ONLY"):], COMPACT)
        mt = V.MAX_TOKENS.get(c.scenario_id) or a.max_tokens or 100
        txt, dt, gt, pt = ask(sheet, prompt, mt)
        v, conf, reason = V.parse_verdict(txt)
        parsed = '"verdict"' in txt or '"category"' in txt
        if c.scenario_id in V.PET_FOCUS and v != "yes" and not a.no_pet_focus:
            import re
            t2, d2, g2, _ = ask(sheet, V.PET_FOCUS[c.scenario_id], 90)
            dt += d2; gt += g2
            if re.match(r"\s*yes\b", t2.strip(), re.I):
                v, conf = "yes", min(0.6, max(conf, 0.5))
        res.append(dict(key=r["key"], sid=c.scenario_id, sheet=sheet, verdict=v, conf=conf, reason=reason, raw=txt[:400],
                        base_verdict=base["verdict"], base_conf=base["confidence"], base_reason=base["reason"],
                        sec=dt, gen_tokens=gt, prompt_tokens=pt, json_ok=parsed))
        sw = swap_mb()
        print(f"[{i+1}/{len(rows)}] s{c.scenario_id} {v:9s} base={base['verdict']:9s} {dt:5.1f}s tok={gt} swap={sw:.0f}", flush=True)
        if i == 0:
            swap_ref = sw   # load/first-call jump excluded; guard growth during steady state
        elif sw - swap_ref > a.swap_abort_mb:
            print("ABORT: swap grew", sw - swap_ref); break
    import numpy as np
    secs = np.array([x["sec"] for x in res])
    agree = np.mean([x["verdict"] == x["base_verdict"] for x in res])
    yn = [x for x in res if x["base_verdict"] != "uncertain"]
    summ = dict(model=a.model, args=vars(a), load_s=load_s, n=len(res), p50=float(np.percentile(secs, 50)), p95=float(np.percentile(secs, 95)),
                mean=float(secs.mean()), total=float(secs.sum()), tokens_mean=float(np.mean([x["gen_tokens"] for x in res])),
                peak_gb=mx.get_peak_memory() / 1e9, active_gb=mx.get_active_memory() / 1e9, agree=float(agree),
                agree_yes_no=float(np.mean([x["verdict"] == x["base_verdict"] for x in yn])) if yn else None,
                base_yes_lost=sum(1 for x in res if x["base_verdict"] == "yes" and x["verdict"] != "yes"),
                new_yes=sum(1 for x in res if x["base_verdict"] != "yes" and x["verdict"] == "yes"),
                json_fail=sum(1 for x in res if not x["json_ok"]), swap_delta=swap_mb() - swap0)
    print(json.dumps(summ, indent=1))
    json.dump(dict(summary=summ, rows=res), open(a.out, "w"), indent=1)
    del model, proc; gc.collect(); mx.clear_cache()


if __name__ == "__main__":
    main()
