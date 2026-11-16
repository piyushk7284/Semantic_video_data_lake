import json
import os

import pytest
from fastapi.testclient import TestClient

os.environ["BLUE_WEB_NO_APP"] = "1"
from blue_lakehouse.web.fake_backend import FakeBackend  # noqa: E402
from blue_lakehouse.web.server import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["BLUE_WEB_UPLOADS"] = str(tmp_path_factory.mktemp("up"))
    with TestClient(create_app(FakeBackend())) as c:
        yield c


def test_index_and_static(client):
    r = client.get("/")
    assert r.status_code == 200 and "VitaSense" in r.text
    assert client.get("/app.js").status_code == 200
    assert "http" not in r.text.replace("http-equiv", "").split("</head>")[0].replace('href="/style.css"', "")  # no CDN


def test_videos_scenarios(client):
    vs = client.get("/api/videos").json()
    assert vs and {"video_id", "duration", "events"} <= set(vs[0])
    sc = client.get("/api/scenarios").json()
    assert sc and "category" in sc[0]


def test_search_event_verify(client):
    r = client.post("/api/search", json={"query": "", "limit": 5}).json()
    assert 0 < len(r["results"]) <= 5
    e = r["results"][0]
    assert e["bbox_timeline"] and "event_id" in e
    assert client.get(f"/api/events/{e['event_id']}").json()["event_id"] == e["event_id"]
    v = client.post(f"/api/events/{e['event_id']}/verify").json()
    assert {"verdict", "reason", "confidence"} <= set(v)
    assert client.get("/api/events/nope-9").status_code == 404


def test_range_206(client):
    vid = client.get("/api/videos").json()[0]["video_id"]
    r = client.get(f"/media/video/{vid}", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100
    assert r.headers["content-range"].startswith("bytes 0-99/")


def test_images_cached(client):
    e = client.post("/api/search", json={"query": ""}).json()["results"][0]
    for u in (f"/media/thumb/{e['event_id']}", f"/media/crop/{e['event_id']}", f"/media/thumb/{e['video_id']}"):
        r = client.get(u)
        assert r.status_code == 200 and "immutable" in r.headers["cache-control"]


def test_ingest_sse(client):
    vid = client.get("/api/videos").json()[0]["video_id"]
    job = client.post("/api/ingest", json={"video_id": vid}).json()["job"]
    with client.stream("GET", f"/api/ingest/{job}/events") as r:
        evs = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ")]
    assert evs[-1]["type"] == "done" and any(e["type"] == "progress" for e in evs)


def test_upload(client, tmp_path):
    r = client.post("/api/videos", files={"file": ("x.mp4", b"abc", "video/mp4")})
    assert r.status_code == 200 and r.json()["video_id"] == "x"


def test_alerts_list_sorted_and_filtered(client):
    al = client.get("/api/alerts").json()
    assert al and {"alert_id", "scenario_id", "scenario_name", "category", "env", "status", "confidence", "start", "end"} <= set(al[0])
    confs = [a["confidence"] for a in al]
    assert confs == sorted(confs, reverse=True)
    sid = al[0]["scenario_id"]
    sub = client.get("/api/alerts", params={"scenario_id": sid}).json()
    assert sub and all(a["scenario_id"] == sid for a in sub)
    assert client.get("/api/alerts", params={"env": "nonexistent"}).json() == []
    v = al[0]["video_id"]
    assert all(a["video_id"] == v for a in client.get("/api/alerts", params={"video_id": v}).json())


def test_alerts_summary(client):
    s = client.get("/api/alerts/summary").json()
    n = len(client.get("/api/alerts").json())
    assert s["total"] == n and sum(x["count"] for x in s["by_scenario"]) == n
    assert sum(x["count"] for x in s["by_category"]) == n


def test_evidence_served_and_traversal_rejected(client, tmp_path):
    a = client.get("/api/alerts").json()[0]
    r = client.get(f"/media/evidence/{a['alert_id']}")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    for bad in ("..%2f..%2f..%2fetc%2fpasswd", "../../etc/passwd", "nope", "%2fetc%2fpasswd"):
        assert client.get(f"/media/evidence/{bad}").status_code == 404


def test_evidence_path_outside_root_rejected(tmp_path):
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"\xff\xd8secret")
    fb = FakeBackend()
    alerts = fb._alerts()
    alerts[0]["sheet_path"] = str(outside)
    alerts[0]["evidence_paths"] = [str(outside), "../../../etc/passwd"]
    with TestClient(create_app(fb)) as c:
        assert c.get(f"/media/evidence/{alerts[0]['alert_id']}").status_code == 404


def test_real_backend_tolerates_missing_alerts(monkeypatch, tmp_path):
    from blue_lakehouse.web import backend
    monkeypatch.setenv("BLUE_LAKE_DB", str(tmp_path))
    assert backend.load_alerts_safe() == []
    (tmp_path / "alerts.json").write_text("")
    assert backend.load_alerts_safe() == []
