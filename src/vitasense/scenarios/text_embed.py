"""Sentence embeddings for query routing (scenarios/router.py): a small paraphrase model (all-MiniLM-L6-v2 by default, 22M parameters, CPU, ~ms per query).
CLIP's text tower was tried first and is the wrong tool: it is trained to match captions to images, so its text-text cosine barely separates paraphrases
("someone defacing a wall") from unrelated phrases. Loaded once per process through transformers (no extra dependency)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from vitasense import config as _cfg


@lru_cache(maxsize=1)
def _model():
    from transformers import AutoModel, AutoTokenizer
    name = _cfg.ROUTER_TEXT_MODEL
    return AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()


def encode(texts) -> np.ndarray:
    """L2-normalised mean-pooled sentence embeddings, shape (n, d)."""
    import torch
    texts = [str(t) for t in texts]
    if not texts:
        return np.zeros((0, 1), np.float32)
    tok, m = _model()
    with torch.no_grad():
        b = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        h = m(**b).last_hidden_state
        mask = b["attention_mask"].unsqueeze(-1).float()
        e = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        e = e / e.norm(dim=-1, keepdim=True)
    return e.numpy().astype(np.float32)


def unload() -> None:
    _model.cache_clear()
