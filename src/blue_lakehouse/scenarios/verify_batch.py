"""Batched VLM verification: fewer model calls for the same verdict bar.

 * scope 'sanity' candidates never call the VLM (they can never become alerts) -> `skip` list
 * candidates that share the SAME evidence sheet (same video, frames, crop box) are answered by ONE call that
   asks every scenario question at once (the 4B model's cost is dominated by prefill of the image+prompt)
 * verdicts are cached on disk by (sheet content hash, scenario, prompt version) so re-detection is free
Single-question prompts (verify.build_prompt) remain the reference; `verify_group(..., combine=False)` uses them.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict

import importlib

V = importlib.import_module(".verify", __package__)   # the package attr `verify` is the function
from .schema import Candidate, Verification
from .specs import SPECS

PROMPT_VERSION = "v2"
COMBINE_MAX = 5          # questions per call
PET = 17                 # two-pass describe+classify prompt: never combined


def crop_flag(c: Candidate) -> bool:
    return c.scenario_id not in (11, 45, 12, 38, 46, 47, 49, 50, 17)


def sheet_key(c: Candidate) -> tuple:
    return (c.video_path, tuple(round(float(t), 2) for t in c.evidence_ts[:4]) or (round(c.start_ts, 2),),
            tuple(round(x, 3) for x in c.box) if c.box else None, crop_flag(c),
            bool(c.meta.get("frames_plus_crop") and c.box))


def plan(items):
    """items: [(key, Candidate)] -> (groups, skipped). A group is a list of (key, Candidate) sharing one sheet."""
    skipped, by = [], defaultdict(list)
    for k, c in items:
        if SPECS[c.scenario_id].scope != "verify":
            skipped.append((k, c))
        elif c.scenario_id == PET:
            by[("pet", k)].append((k, c))
        else:
            by[sheet_key(c)].append((k, c))
    groups = []
    for g in by.values():
        for i in range(0, len(g), COMBINE_MAX):
            groups.append(g[i:i + COMBINE_MAX])
    return groups, skipped


def combined_prompt(cands: list[Candidate], n_tiles: int) -> str:
    """Several single-question blocks (worded exactly like verify.build_prompt) answered in one reply."""
    blocks = []
    for c in cands:
        note = f" Detector note: {c.reason}." if c.reason else ""
        blocks.append(f"### Task {c.scenario_id}{note}\nQuestion: {V.QUESTIONS.get(c.scenario_id, 'Does this image show the target event?')}")
    return (
        f"You are a CCTV analyst. The image is a left-to-right contact sheet of {n_tiles} frame(s) from one video clip, in time order.\n"
        "Below are independent tasks about the SAME image. Judge each one entirely on its own, exactly as if it were the only question; "
        "the answer to one task must never influence another.\n"
        + "\n".join(blocks) + "\n"
        "Be strict: answer \"no\" if it is not clearly visible; answer \"uncertain\" if the frames are too dark, small or ambiguous.\n"
        "Reply with ONLY one JSON array with one object per task: "
        "[{\"id\": <task number>, \"verdict\": \"yes\" | \"no\" | \"uncertain\", \"confidence\": <0.0-1.0>, \"reason\": \"<max 20 words>\"}]"
    )


_ARR = re.compile(r"\[.*\]", re.S)


def parse_combined(raw: str, ids: list[int]) -> dict[int, tuple[str, float, str]]:
    out = {}
    m = _ARR.search(raw or "")
    items = []
    if m:
        try:
            items = json.loads(m.group(0))
        except Exception:
            items = []
    if not items:  # tolerate truncated output: salvage complete objects
        for om in re.finditer(r"\{[^{}]*\}", raw or ""):
            try:
                items.append(json.loads(om.group(0)))
            except Exception:
                pass
    for j in items:
        try:
            sid = int(j["id"])
            v = str(j.get("verdict", "")).lower().strip()
            if sid in ids and v in ("yes", "no", "uncertain"):
                out[sid] = (v, max(0.0, min(1.0, float(j.get("confidence", 0.5)))), str(j.get("reason", ""))[:400])
        except Exception:
            continue
    return out


def verify_group(group, client, evidence_dir=None, combine=True) -> dict:
    """group: [(key, Candidate)] sharing one sheet -> {key: Verification}. Falls back to single-question calls
    for any scenario whose answer could not be parsed."""
    cands = [c for _, c in group]
    res: dict = {}
    if combine and len(group) > 1 and cands[0].scenario_id != PET:
        sheet, frames = V.make_contact_sheet(cands[0], evidence_dir, crop_flag(cands[0]))
        if sheet:
            try:
                raw = client.ask([V.vlm_image(sheet, [c.scenario_id for c in cands])], combined_prompt(cands, len(frames)), 70 * len(cands) + 20)
                got = parse_combined(raw, [c.scenario_id for c in cands])
            except Exception:
                raw, got = "", {}
            for k, c in group:
                if c.scenario_id in got:
                    v, conf, reason = got[c.scenario_id]
                    res[k] = Verification(c.scenario_id, v, conf, reason, frames, sheet, raw, SPECS[c.scenario_id].scope)
    for k, c in group:
        if k not in res:
            res[k] = V.verify(c, client, scope=SPECS[c.scenario_id].scope, out_dir=evidence_dir, crop=crop_flag(c))
    return res


def file_sha1(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:16]
    except OSError:
        return ""


def prefetch(group, evidence_dir=None, combine=True):
    """Build the contact sheet(s) for a group ahead of time (CPU/IO only; run on a helper thread while the VLM works)."""
    cs = [c for _, c in group][:1] if (combine and len(group) > 1 and group[0][1].scenario_id != PET) else [c for _, c in group]
    for c in cs:
        try:
            V.make_contact_sheet(c, evidence_dir, crop_flag(c))
        except Exception:
            pass
