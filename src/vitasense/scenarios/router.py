"""Query -> scenario routing, driven by data (scenarios/answers.json + the scenario registry keywords), not by per-module word lists.

Two stages:
  1. lexical: a route's phrase (answers.json 'phrases' + the registry keywords/name of its scenario) appears in the query as a contiguous run of
     word stems. Longest phrase wins, then 'priority'. High precision, free.
  2. semantic: CLIP text similarity between the query and each route's phrases, accepted only when it is high in absolute terms, clearly above the
     best generic object/attribute query (COCO class names: "person", "black car" must stay ordinary lake searches), and clearly above the runner-up
     route. Thresholds live in answers.json 'router' and are fit by scripts/eval_router.py on the dev queries of evals/router/queries.jsonl.
A query that matches no route returns None and is answered by the ordinary lake search.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

ANSWERS_PATH = Path(__file__).with_name("answers.json")
TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "lake" / "taxonomy.json"


@dataclass(frozen=True)
class Route:
    id: str
    sid: int | None
    spec: dict = field(compare=False, hash=False)
    via: str = "lexical"
    score: float = 1.0

    @property
    def answer(self) -> str:
        return self.spec.get("answer", "lake")


@lru_cache(maxsize=1)
def _load_cached(mtime: float) -> dict:
    return json.loads(ANSWERS_PATH.read_text())


def load() -> dict:
    return _load_cached(ANSWERS_PATH.stat().st_mtime)


def specs() -> dict:
    return load()["routes"]


def spec(route_id) -> dict | None:
    return specs().get(str(route_id))


def route_for_sid(sid) -> tuple[str, dict] | None:
    for rid, sp in specs().items():
        if sp.get("sid") is not None and int(sp["sid"]) == int(sid):
            return rid, sp
    return None


def providers() -> list[str]:
    """Event-provider module names named by any route (their stored events are part of the result-cache key)."""
    return sorted({sp["provider"] for sp in specs().values() if sp.get("provider")})


def filters() -> list[dict]:
    return load().get("filters", [])


# ---------------------------------------------------------------------------------------------- lexical
_WORD = re.compile(r"[a-z0-9']+")


def _stem(w: str) -> str:
    w = w.replace("'", "")
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _stems(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(str(text).lower())]


def _contains(q: list[str], p: list[str]) -> bool:
    n = len(p)
    return n > 0 and any(q[i:i + n] == p for i in range(len(q) - n + 1))


def route_phrases(rid: str) -> list[str]:
    """Phrases that name a route: its own + the registry keywords and name of its scenario."""
    sp = specs()[rid]
    out = list(sp.get("phrases", []))
    if sp.get("sid") is not None:
        try:
            from .registry import SCENARIOS
            s = SCENARIOS.get(int(sp["sid"])) or {}
            out += list(s.get("keywords", [])) + ([s["name"]] if s.get("name") else [])
        except Exception:
            pass
    seen, uniq = set(), []
    for p in out:
        k = " ".join(_stems(p))
        if k and k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


@lru_cache(maxsize=1)
def _vocab(key: str) -> frozenset:
    """Words a typo may be corrected to: every word of every route phrase (answers.json + registry keywords)."""
    return frozenset(w for rid in specs() for ph in route_phrases(rid) for w in _WORD.findall(ph.lower()) if len(w) >= 4)


@lru_cache(maxsize=1)
def _english(key: str) -> frozenset:
    """Ordinary English words (OpenCLIP BPE vocabulary + class names): a query word in here is never 'corrected'."""
    try:
        import open_clip
        from vitasense import config as _cfg
        tok = open_clip.get_tokenizer(_cfg.parse_clip_model()[0])
        words = {k[:-4].lower() for k in tok.encoder if k.endswith("</w>") and k[:-4].isalpha()}
    except Exception:
        words = set()
    return frozenset(words | {w for c in generic_prototypes() for w in c.split()})


def correct(query: str) -> str:
    """Fix typos against the route vocabulary ("figth" -> "fight", "agression" -> "aggression") with difflib; words that are real English
    words (BPE vocabulary) and short words are left alone."""
    import difflib
    key = str(ANSWERS_PATH.stat().st_mtime)
    vocab, eng = _vocab(key), _english(key)
    out = []
    for w in _WORD.findall(str(query).lower()):
        if len(w) >= 4 and w not in vocab and w not in eng:
            m = difflib.get_close_matches(w, vocab, n=1, cutoff=0.8)
            out.append(m[0] if m else w)
        else:
            out.append(w)
    return " ".join(out)


def lexical(query: str) -> Route | None:
    q = _stems(correct(query))
    best = None
    for rid, sp in specs().items():
        for ph in route_phrases(rid):
            ps = _stems(ph)
            if len(" ".join(ps)) >= load()["router"].get("lexical_min_chars", 3) and _contains(q, ps):
                # priority first: "known people in the video" names the known-person route, not the generic "people in the video" one
                key = (int(sp.get("priority", 0)), len(ps), -int(sp["sid"]) if sp.get("sid") is not None else 0)
                if best is None or key > best[0]:
                    best = (key, rid, sp)
    return None if best is None else Route(best[1], best[2].get("sid"), best[2], "lexical", 1.0)


# ---------------------------------------------------------------------------------------------- semantic
def generic_prototypes() -> list[str]:
    try:
        return list(json.loads(TAXONOMY_PATH.read_text())["coco"])
    except Exception:
        return []


@lru_cache(maxsize=1)
def _index(key: str):
    """(route ids per phrase, phrase embeddings, generic embeddings) -- built once per process for the current answers.json / registry."""
    from . import text_embed
    ids, phrases = [], []
    for rid in specs():
        for ph in route_phrases(rid):
            ids.append(rid)
            phrases.append(ph)
    gen = generic_prototypes()
    emb = text_embed.encode(phrases + gen)
    return ids, emb[:len(phrases)], emb[len(phrases):]


def _index_key() -> str:
    import hashlib
    return hashlib.md5((json.dumps(load(), sort_keys=True) + "|" + "|".join(route_phrases(r)[0] for r in specs())).encode()).hexdigest()


def semantic_scores(query: str) -> dict:
    """{'routes': {route id: best cosine}, 'generic': best cosine to a generic class name} for a query (also the input of the threshold fit)."""
    from . import text_embed
    ids, pe, ge = _index(_index_key())
    q = text_embed.encode([query])[0]
    sims = pe @ q
    routes: dict = {}
    for rid, s in zip(ids, sims):
        routes[rid] = max(routes.get(rid, -1.0), float(s))
    return {"routes": routes, "generic": float((ge @ q).max()) if len(ge) else -1.0}


def decide(scores: dict, cfg: dict | None = None) -> str | None:
    """Route id the semantic scores select under thresholds `cfg` (answers.json 'router'), or None."""
    c = {**load()["router"], **(cfg or {})}
    r = scores["routes"]
    if not r:
        return None
    order = sorted(r, key=lambda k: -r[k])
    top = order[0]
    second = r[order[1]] if len(order) > 1 else -1.0
    if r[top] < c["semantic_min"]:
        return None
    if r[top] - scores["generic"] < c["semantic_margin_generic"]:
        return None
    if r[top] - second < c["semantic_margin_second"]:
        return None
    return top


def semantic(query: str) -> Route | None:
    try:
        sc = semantic_scores(query)
    except Exception:
        return None
    rid = decide(sc)
    return None if rid is None else Route(rid, specs()[rid].get("sid"), specs()[rid], "semantic", sc["routes"][rid])


def route(query: str) -> Route | None:
    """The route a free-text query is about, or None (ordinary lake search)."""
    q = str(query or "").strip()
    if not q:
        return None
    return lexical(q) or semantic(q)
