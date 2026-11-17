"""VitaSense: local-first CCTV detection and search."""
import os as _os

# One-release compatibility: honour the old BLUE_* environment variables.
for _k, _v in list(_os.environ.items()):
    if _k.startswith("BLUE_"):
        _os.environ.setdefault("VITASENSE_" + _k[5:], _v)
