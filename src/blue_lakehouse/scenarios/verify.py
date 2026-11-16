"""Stage 2: VLM verification on a small contact sheet (<=3 tiles, 960x240) -> structured verdict."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .observations import grab_frame
from .schema import Candidate, Verification, VLMClient

TILE_W, TILE_H = int(os.environ.get("SCN_TILE_W", 320)), int(os.environ.get("SCN_TILE_H", 240))

# Scenario-specific yes/no question. {} placeholders are filled from candidate.meta where relevant.
QUESTIONS: dict[int, str] = {
    1: "Is a person standing at a door/entrance facing the camera as if requesting access?",
    2: "Is a person holding up or presenting an ID badge, access card, or making an access gesture toward a reader?",
    3: "Is a person entering the premises who looks like a visitor/unauthorized intruder rather than staff in uniform? Answer 'uncertain' if you cannot tell.",
    4: "Is a door or window visibly OPEN in the later frames while it was closed in the earlier frames?",
    5: "Is a courier/delivery person placing or leaving a parcel/package at the door?",
    6: "Has a person fallen and is now lying on the floor (not by choice, e.g. not sitting or exercising)?",
    7: "Does a person show signs of a medical emergency: clutching chest, collapsing, or lying motionless?",
    8: "Is a person lying down asleep (e.g. in bed or on a couch)?",
    9: "Is an infant or small child visibly crying (open mouth, distressed face)?",
    10: "Did a person suddenly collapse to the ground and stay down?",
    11: "Is there real smoke or open flame in this indoor/kitchen scene (not steam from cooking, not a light)?",
    12: "Do people look like they react to a gas leak (covering nose/face, opening windows, evacuating) or is there visible flame/gas apparatus fault? Answer 'uncertain' if nothing visible.",
    13: "Is a stove/cooktop/induction burner on (flame or glowing/boiling cookware) with nobody attending it?",
    14: "Is there an electrical spark, arc flash or short-circuit flash visible?",
    15: "Is there visible smoke, melting, or glowing/burning on an appliance or cable?",
    16: "Is a young child (toddler/small kid) alone near a balcony edge, railing, or open window without an adult nearby?",
    17: "Is a pet (dog/cat) showing distress: pacing frantically, whining posture, trapped, injured, or lying unnaturally?",
    18: "Is an elderly person wandering around in a dark/night indoor setting?",
    19: "Is an unauthorized person (intruder/prowler) present in a dark/night-time scene?",
    20: "How many people are in the room and is the room occupied? Answer yes if at least one person is clearly present.",
    21: "Is the desk/seat area occupied by a person?",
    22: "Are two or more people using the meeting room?",
    23: "Are there people present in this space?",
    24: "Does a person show poor posture (slouching, hunched, head far forward) at a desk?",
    25: "Is a person working without required safety gear (helmet/hard hat, vest, goggles, gloves)?",
    26: "Is a person climbing over, crossing, or standing inside a fenced/restricted perimeter area?",
    27: "Is a person holding a gun or knife (a real weapon, not a phone/tool/toy)?",
    28: "Is a person lingering/loitering in the same place without a clear purpose (not queuing or shopping)?",
    29: "Is a bag/package left alone with no owner nearby?",
    30: "Are people fighting, pushing, or attacking each other?",
    31: "Is a vehicle licence plate legible in the image?",
    32: "Is a vehicle clearly moving on the road in these frames?",
    33: "Is a vehicle driving on the road in these frames (direction is checked by the rule, not by you)?",
    34: "Are parked vehicles visible in the parking area?",
    35: "Is the highlighted object a motor vehicle (car, truck, bus, motorcycle)?",
    36: "Is someone firing a gun or is there a muzzle flash / people reacting to gunfire?",
    37: "Is a glass window/door/bottle visibly shattering or already broken?",
    38: "Is there an explosion or fireworks burst (large bright flash/fireball/sparks in the sky)?",
    39: "Is this a dense crowd (many people packed closely)?",
    40: "Is this a protest or rally (crowd with signs/banners/flags marching or gathered)?",
    41: "Is a worker on a work site missing a helmet and/or high-visibility vest?",
    42: "Is a worker doing something unsafe (near moving machinery/vehicle, no protection, at height, in a restricted zone)?",
    43: "Is a person dangerously close to a moving forklift/truck/machine (risk of collision)?",
    44: "Does a worker look fatigued (head drooping, slumped, dozing, sitting idle for long)?",
    45: "Is there real smoke or fire at this construction/industrial site (not dust or vehicle exhaust)?",
    46: "Is a garbage bin overflowing with trash around it?",
    47: "Is the road or ground covered by standing water (flooding/waterlogging)?",
    48: "Is a wild animal (not a pet) present in this area?",
    49: "Is a street light that should be lit dark/off (given it is night)?",
    50: "Are there visual signs of severe weather (heavy rain, storm, strong wind effects, flooding)?",
}


PET_PROMPT = (
    "You are a CCTV analyst reviewing pet/animal footage (may be night infrared, wide-angle, animals small). "
    "The image is a left-to-right contact sheet of {n} frame(s) from one clip in time order{crop}.{hint}\n"
    "Step 1: in one sentence, describe what the animals are doing (count them, say if any is small, held down, fleeing or lying still).\n"
    "Step 2: choose ONE category:\n"
    "- play_rest: calm walking, sniffing, eating, sleeping, relaxed play with both animals willing\n"
    "- aggression: one animal chasing, biting, pinning, mauling or cornering another; an animal holding another in its mouth or paws; fur-flying fight; several animals on a smaller or fleeing one\n"
    "- injury_distress: an animal lying hurt, trapped, struggling, cowering, limping or screaming posture\n"
    "- none: no animal clearly visible\n"
    "Hints: harmless play is between similar-sized animals taking turns, loose and relaxed. If one animal is much smaller than the others (a kitten, cat or puppy next to adult dogs) and is bitten, held, pinned, carried in a mouth, lying limp, or fleeing, that is aggression/injury_distress, not play. "
    "Look closely at every crop for a small animal near the larger ones. If it is too dark or too small to tell, use none.\n"
    "Reply with ONLY one JSON object: {{\"description\": \"<max 25 words>\", \"category\": \"play_rest|aggression|injury_distress|none\", "
    "\"verdict\": \"yes|no|uncertain\", \"confidence\": <0.0-1.0>, \"reason\": \"<max 20 words>\"}} "
    "(verdict yes only for aggression or injury_distress)."
)
MAX_TOKENS = {17: 200}
# Second, focused pass (scenario 17 only). Measured: the describe+classify prompt on a 4B VLM defaults to
# 'play_rest' even when a dog holds a small animal in its mouth, while a single focused question catches it.
# Only runs when pass 1 did not say yes; its 'yes' is reported with capped confidence.
PET_FOCUS = {17: (
    "These are frames/close-up crops from a CCTV clip of animals. Is any animal biting, holding in its mouth, pinning down or attacking "
    "another animal in a way that looks harmful rather than playful (for example the other animal is much smaller, limp, lying on its side, "
    "cornered, or fleeing)? Answer 'Yes' or 'No' first, then one sentence saying what you see. If it is too dark or small to tell, say No."
)}


PROMPT_STYLE = os.environ.get("BLUE_VLM_PROMPT", "short")   # "short" (default, fewer prefill tokens) | "full" (reference)
# Contact-sheet downscale before the VLM: prefill cost (~120 tok/s on M1 8GB) scales with image tokens.
# Benchmarked 0.75 = ~1.5x faster. Fire/smoke/flash/explosion scenarios (small bright cues) and pets stay full-res:
# 0.75 lost a real fire (s45) and a real explosion (s38) in the 44-group benchmark.
VLM_SCALE = float(os.environ.get("BLUE_VLM_SCALE", "0.75"))
FULLRES_SCENARIOS = frozenset({11, 12, 13, 14, 15, 17, 36, 38, 45})


def vlm_image(sheet: str, scenario_ids, out_dir: str | None = None) -> str:
    """Path of the image to hand to the VLM: a downscaled temp copy of `sheet` unless any scenario needs full res.
    The original sheet (stored as evidence) is never modified."""
    if VLM_SCALE >= 0.999 or not sheet or FULLRES_SCENARIOS.intersection(scenario_ids):
        return sheet
    try:
        d = os.path.join(out_dir or tempfile.gettempdir(), "vlm_scaled")
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"{Path(sheet).stem}_{int(VLM_SCALE * 100)}.jpg")
        if not os.path.exists(dst):
            im = cv2.imread(sheet)
            if im is None:
                return sheet
            im = cv2.resize(im, (max(28, int(im.shape[1] * VLM_SCALE)), max(28, int(im.shape[0] * VLM_SCALE))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(dst + ".tmp.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            os.replace(dst + ".tmp.jpg", dst)
        return dst
    except Exception:
        return sheet


def build_prompt(c: Candidate, n_tiles: int, style: str | None = None) -> str:
    style = style or PROMPT_STYLE
    if c.scenario_id == 17:
        hint = f" Detector note: {c.reason[:160]}." if c.reason else ""
        crop = " (top-left = full-frame context; the other three tiles are close-up crops of the area where the animals interact)" if c.meta.get("frames_plus_crop") and c.box else ""
        return PET_PROMPT.format(n=n_tiles, crop=crop, hint=hint)
    q = QUESTIONS.get(c.scenario_id, "Does this image show the target event?")
    hint = f" Detector note: {c.reason}." if c.reason else ""
    if style == "short":
        # same semantics, ~40% fewer prompt tokens: prefill (~120 tok/s on M1) dominates latency
        return (
            f"CCTV contact sheet of {n_tiles} frame(s) from one clip, in time order.{hint}\n"
            f"Question: {q} Be strict: \"no\" if not clearly visible; \"uncertain\" if too dark, small or ambiguous.\n"
            "JSON only: {\"verdict\":\"yes|no|uncertain\",\"confidence\":0-1,\"reason\":\"<max 12 words>\"}"
        )
    return (
        f"You are a CCTV analyst. The image is a left-to-right contact sheet of {n_tiles} frame(s) from one video clip, in time order.{hint}\n"
        f"Question: {q}\n"
        "Be strict: answer \"no\" if it is not clearly visible; answer \"uncertain\" if the frames are too dark, small or ambiguous.\n"
        "Reply with ONLY one JSON object: {\"verdict\": \"yes\" | \"no\" | \"uncertain\", \"confidence\": <0.0-1.0>, \"reason\": \"<max 20 words>\"}"
    )


def make_contact_sheet(c: Candidate, out_dir: str | None = None, crop: bool = True):
    """Return (sheet_path, [per-frame jpg paths]), reusing a finished sheet (sidecar .json) when present so that
    a prefetch thread / a resumed run never decodes the same frames twice. Memory: <=3 frames decoded at a time."""
    out_dir = out_dir or os.path.join(tempfile.gettempdir(), "scenario_evidence")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{Path(c.video_path).stem}_s{c.scenario_id}_{int(c.start_ts * 100)}"
    side = os.path.join(out_dir, f"{stem}_sheet.json")
    key = json.dumps([c.evidence_ts[:4], c.box, bool(crop), TILE_W, TILE_H])
    try:
        with open(side) as f:
            j = json.load(f)
        if j.get("key") == key and os.path.exists(j["sheet"]) and all(os.path.exists(x) for x in j["frames"]):
            return j["sheet"], j["frames"]
    except Exception:
        pass
    sheet, frames = _build_sheet(c, out_dir, crop, stem)
    if sheet:
        try:
            tmp = side + ".tmp"
            with open(tmp, "w") as f:
                json.dump(dict(key=key, sheet=sheet, frames=frames), f)
            os.replace(tmp, side)
        except Exception:
            pass
    return sheet, frames


def _build_sheet(c: Candidate, out_dir: str, crop: bool, stem: str):
    tiles, paths = [], []
    plus_crop = bool(c.meta.get("frames_plus_crop") and c.box)
    ets = c.evidence_ts[:4] or [c.start_ts]
    if plus_crop:
        return _pet_sheet(c, ets, out_dir, stem)
    for i, t in enumerate(ets):
        fr = grab_frame(c.video_path, t, 1280)
        if fr is None:
            continue
        H, W = fr.shape[:2]
        if crop and c.box and (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) < 0.6:
            x1, y1, x2, y2 = c.box
            pw, ph = (x2 - x1) * 0.4, (y2 - y1) * 0.4
            fr = fr[int(max(0, y1 - ph) * H): int(min(1, y2 + ph) * H), int(max(0, x1 - pw) * W): int(min(1, x2 + pw) * W)]
            if fr.size == 0:
                continue
        p = os.path.join(out_dir, f"{stem}_f{i}.jpg")
        cv2.imwrite(p, fr)
        paths.append(p)
        h, w = fr.shape[:2]
        s = min(TILE_W / w, TILE_H / h)
        rs = cv2.resize(fr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        tile[:rs.shape[0], :rs.shape[1]] = rs
        cv2.putText(tile, f"t={t:.1f}s", (4, TILE_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return "", []
    sheet = np.hstack(tiles)
    sp = os.path.join(out_dir, f"{stem}_sheet.jpg")
    cv2.imwrite(sp, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return sp, paths


def _pet_sheet(c: Candidate, ets, out_dir, stem):
    """2x2 grid (400x300 tiles): full-frame context at the first time + 3 close crops around the
    animals' interaction boxes at 3 times spanning the window. Crops keep small animals legible."""
    TW, TH = 400, 300
    bt = {float(k): v for k, v in (c.meta.get("boxes_t") or {}).items()}

    def box_at(t):
        if bt:
            k = min(bt, key=lambda x: abs(x - t))
            if abs(k - t) < 3.0:
                return bt[k]
        return c.box

    def fit(img, label):
        h, w = img.shape[:2]
        sc = min(TW / w, TH / h)
        rs = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_CUBIC)
        tile = np.zeros((TH, TW, 3), np.uint8)
        tile[:rs.shape[0], :rs.shape[1]] = rs
        cv2.putText(tile, label, (4, TH - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        return tile

    tiles, paths = [], []
    ts = list(ets)
    crop_ts = ts[1:4] if len(ts) >= 4 else ts[-3:] if len(ts) > 1 else ts
    for i, t in enumerate([ts[0]] + crop_ts):
        fr = grab_frame(c.video_path, t, 1600)
        if fr is None:
            continue
        H, W = fr.shape[:2]
        if i > 0:
            x1, y1, x2, y2 = box_at(t)
            pw, ph = max((x2 - x1) * 0.35, 0.03), max((y2 - y1) * 0.35, 0.03)
            fr = fr[int(max(0, y1 - ph) * H): int(min(1, y2 + ph) * H), int(max(0, x1 - pw) * W): int(min(1, x2 + pw) * W)]
            if fr.size == 0:
                continue
        pth = os.path.join(out_dir, f"{stem}_f{i}.jpg")
        cv2.imwrite(pth, fr)
        paths.append(pth)
        tiles.append(fit(fr, f"t={t:.1f}s" + (" crop" if i else " context")))
    if not tiles:
        return "", []
    while len(tiles) < 4:
        tiles.append(np.zeros((TH, TW, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    sp = os.path.join(out_dir, f"{stem}_sheet.jpg")
    cv2.imwrite(sp, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return sp, paths


_JSON_RE = re.compile(r"\{.*?\}", re.S)


def parse_verdict(raw: str) -> tuple[str, float, str]:
    """Parse VLM text -> (verdict, confidence, reason). Tolerant: JSON, then yes/no keywords, else uncertain."""
    txt = (raw or "").strip()
    for m in _JSON_RE.finditer(txt):
        try:
            j = json.loads(m.group(0))
        except Exception:
            continue
        v = str(j.get("verdict", "")).lower().strip()
        cat = str(j.get("category", "")).lower().strip()
        if cat in ("aggression", "injury_distress"):
            v = "yes"
        elif cat in ("play_rest", "none") and v == "yes":
            v = "no"
        elif cat and v not in ("yes", "no", "uncertain"):
            v = {"aggression": "yes", "injury_distress": "yes", "play_rest": "no", "none": "no"}.get(cat, v)
        if v in ("yes", "no", "uncertain"):
            try:
                conf = float(j.get("confidence", 0.5))
            except Exception:
                conf = 0.5
            reason = str(j.get("reason", ""))
            if j.get("description"):
                reason = f"[{cat or '?'}] {j['description']} | {reason}"
            return v, max(0.0, min(1.0, conf)), reason[:400]
    low = txt.lower()
    mc = re.search(r'"category"\s*:\s*"(aggression|injury_distress|play_rest|none)', low)
    if mc:
        return ("yes" if mc.group(1) in ("aggression", "injury_distress") else "no"), 0.4, txt[:400]
    m = re.search(r"\b(yes|no|uncertain)\b", low)
    if m:
        return m.group(1), 0.4, txt[:300]
    if "[match]" in low:
        return "yes", 0.4, txt[:300]
    if "[no match]" in low:
        return "no", 0.4, txt[:300]
    return "uncertain", 0.0, txt[:300] or "empty VLM response"


def verify(candidate: Candidate, vlm_client: VLMClient, scope: str = "verify", out_dir: str | None = None,
           crop: bool = True, max_tokens: int | None = None) -> Verification:
    max_tokens = max_tokens or MAX_TOKENS.get(candidate.scenario_id, 100)
    sheet, frames = make_contact_sheet(candidate, out_dir, crop)
    if not sheet:
        return Verification(candidate.scenario_id, "uncertain", 0.0, "could not decode evidence frames", scope=scope)
    prompt = build_prompt(candidate, len(frames))
    try:
        raw = vlm_client.ask([vlm_image(sheet, [candidate.scenario_id])], prompt, max_tokens)
    except Exception as e:  # VLM offline / OOM must never crash detection
        return Verification(candidate.scenario_id, "uncertain", 0.0, f"VLM error: {e}", frames, sheet, scope=scope)
    v, conf, reason = parse_verdict(raw)
    if candidate.scenario_id in PET_FOCUS and v != "yes":
        try:
            raw2 = vlm_client.ask([vlm_image(sheet, [candidate.scenario_id])], PET_FOCUS[candidate.scenario_id], 90)
            if re.match(r"\s*yes\b", raw2.strip(), re.I):
                v, conf = "yes", min(0.6, max(conf, 0.5))
                reason = f"focused pass: {raw2.strip()[:260]} || first pass: {reason[:120]}"
            raw = raw + " || FOCUSED: " + raw2
        except Exception:
            pass
    return Verification(candidate.scenario_id, v, conf, reason, frames, sheet, raw, scope)


class AgentQueryVLMClient:
    """Real client built on vlm.agent_query.VLMVerifierM1 (shares the already-loaded model if one is passed).

    agent_query.verify_evidence() hardcodes its own prompt and downsizes to 336px, so it cannot carry a
    structured prompt/contact sheet; this uses the same loaded model + module-level generate/lock directly.
    If VLMVerifierM1 gains a public `generate(image_paths, prompt, max_tokens) -> str`, that is preferred.
    """

    def __init__(self, verifier=None, model_id: str | None = None):
        self._verifier = verifier
        self._model_id = model_id

    def _v(self):
        if self._verifier is None:
            from blue_lakehouse.vlm.agent_query import VLMVerifierM1
            self._verifier = VLMVerifierM1(self._model_id)
        return self._verifier

    def ask(self, image_paths, prompt, max_tokens=100):
        from blue_lakehouse.vlm import agent_query as aq
        v = self._v()
        if hasattr(v, "generate"):
            return v.generate(image_paths, prompt, max_tokens)
        v.load_model()
        with aq._VLM_LOCK:
            try:
                fp = aq._apply_chat_template(v.processor, v.config, prompt, num_images=len(image_paths))
                res = aq._generate(v.model, v.processor, fp, list(image_paths), max_tokens=max_tokens, temp=0.0, verbose=False)
                return res.text if hasattr(res, "text") else str(res)
            finally:
                mx = getattr(aq, "_mx", None)
                if mx is not None:
                    for fn in ("synchronize", "clear_cache"):
                        try:
                            getattr(mx, fn)()
                        except Exception:
                            pass
                import gc
                gc.collect()
