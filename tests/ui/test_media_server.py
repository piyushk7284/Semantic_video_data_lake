import urllib.request
from urllib.error import HTTPError

from blue_lakehouse.ui import media_server as ms


def _get(url, rng=None, method="GET"):
    req = urllib.request.Request(url, method=method, headers={"Range": rng} if rng else {})
    return urllib.request.urlopen(req)


def test_range_cors_and_whitelist(tmp_path):
    f = tmp_path / "clip.mp4"
    f.write_bytes(bytes(range(256)) * 40)  # 10240 bytes
    secret = tmp_path / "secret.txt"
    secret.write_text("nope")
    url = ms.url_for(f)
    assert url.startswith("http://127.0.0.1:") and url.endswith(".mp4")
    assert ms.url_for(secret) == ""  # disallowed extension, never registered
    assert ms.url_for(tmp_path / "missing.mp4") == ""

    r = _get(url)
    assert r.status == 200 and len(r.read()) == 10240
    assert r.headers["Accept-Ranges"] == "bytes" and r.headers["Access-Control-Allow-Origin"] == "*"

    r = _get(url, "bytes=100-199")
    assert r.status == 206 and r.headers["Content-Range"] == "bytes 100-199/10240"
    assert r.read() == f.read_bytes()[100:200]

    r = _get(url, "bytes=10000-")
    assert r.status == 206 and len(r.read()) == 240
    r = _get(url, "bytes=-16")
    assert r.status == 206 and r.read() == f.read_bytes()[-16:]

    try:
        _get(url, "bytes=99999-")
        assert False
    except HTTPError as e:
        assert e.code == 416

    assert _get(url, method="HEAD").headers["Content-Length"] == "10240"
    try:
        _get(url.rsplit("/", 1)[0] + "/deadbeefdeadbeef.mp4")
        assert False
    except HTTPError as e:
        assert e.code == 404
