from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

STATIC = Path(__file__).parent / "static"
IMG_CACHE = {"Cache-Control": "public, max-age=31536000, immutable"}


class SearchReq(BaseModel):
    query: str = ""
    video_id: str | None = None
    min_rel: float = 0.0
    limit: int = 50
    verify: bool = False


class IngestReq(BaseModel):
    video_id: str


def create_app(backend=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if backend is not None:
            app.state.backend = backend
        else:
            from .backend import make_backend
            app.state.backend = await run_in_threadpool(make_backend)  # models load once
        app.state.jobs = {}
        yield

    app = FastAPI(title="VitaSense", lifespan=lifespan)

    def B():
        return app.state.backend

    @app.get("/api/videos")
    async def videos():
        return await run_in_threadpool(B().list_videos)

    @app.post("/api/videos")
    async def upload(file: UploadFile = File(...)):
        d = Path(os.environ.get("BLUE_WEB_UPLOADS", "uploaded_videos")).resolve()
        d.mkdir(parents=True, exist_ok=True)
        dest = d / Path(file.filename or "upload.mp4").name
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f, 1 << 20)
        vid = await run_in_threadpool(B().register_upload, str(dest))
        return {"video_id": vid, "path": str(dest)}

    @app.post("/api/ingest")
    async def ingest(req: IngestReq):
        path = B().video_path(req.video_id)
        if not path:
            raise HTTPException(404, "unknown video")
        job_id = uuid.uuid4().hex[:12]
        job = {"events": [], "done": False}
        app.state.jobs[job_id] = job

        def cb(frac, msg=""):
            job["events"].append({"type": "progress", "progress": round(float(frac), 3), "message": str(msg)})

        def run():
            try:
                B().ingest(path, cb)
                job["events"].append({"type": "done", "progress": 1.0})
            except Exception as e:  # noqa
                job["events"].append({"type": "error", "message": str(e)})
            job["done"] = True

        threading.Thread(target=run, daemon=True).start()
        return {"job": job_id}

    @app.get("/api/ingest/{job_id}/events")
    async def ingest_events(job_id: str):
        job = app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")

        async def gen():
            i = 0
            while True:
                while i < len(job["events"]):
                    yield f"data: {json.dumps(job['events'][i])}\n\n"
                    i += 1
                if job["done"] and i >= len(job["events"]):
                    return
                await asyncio.sleep(0.05)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/search")
    async def search(req: SearchReq):
        t = time.perf_counter()
        res = await run_in_threadpool(B().search, req.query, req.video_id, req.min_rel, req.limit, req.verify)
        return {"results": res, "took_ms": round((time.perf_counter() - t) * 1000, 1)}

    @app.get("/api/events/{event_id}")
    async def event(event_id: str):
        e = await run_in_threadpool(B().get_event, event_id)
        if not e:
            raise HTTPException(404, "unknown event")
        return e

    @app.post("/api/events/{event_id}/verify")
    async def verify(event_id: str):
        v = await run_in_threadpool(B().verify_event, event_id)
        if v is None:
            raise HTTPException(404, "unknown event")
        return v

    @app.get("/api/scenarios")
    async def scenarios():
        return await run_in_threadpool(B().list_scenarios)

    @app.get("/api/alerts")
    async def alerts(scenario_id: str | None = None, env: str | None = None, video_id: str | None = None):
        return await run_in_threadpool(B().list_alerts, scenario_id, env, video_id)

    @app.get("/api/alerts/summary")
    async def alerts_summary():
        return await run_in_threadpool(B().alerts_summary)

    @app.get("/media/evidence/{alert_id}")
    async def evidence(alert_id: str):
        p = await run_in_threadpool(B().evidence, alert_id)
        if not p:
            raise HTTPException(404)
        return FileResponse(p, headers={"Cache-Control": "public, max-age=300"})

    @app.get("/media/video/{video_id}")
    async def media_video(video_id: str):
        p = B().video_path(video_id)
        if not p or not os.path.exists(p):
            raise HTTPException(404)
        return FileResponse(p, media_type="video/mp4")  # Starlette handles Range -> 206

    async def _img(fn, key):
        p = await run_in_threadpool(fn, key)
        if not p:
            raise HTTPException(404)
        return FileResponse(p, media_type="image/jpeg", headers=IMG_CACHE)

    @app.get("/media/crop/{event_id}")
    async def crop(event_id: str):
        return await _img(B().crop, event_id)

    @app.get("/media/thumb/{key}")
    async def thumb(key: str):
        return await _img(B().thumb, key)

    @app.get("/healthz")
    async def health():
        return {"ok": True}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


app = create_app() if os.environ.get("BLUE_WEB_NO_APP") != "1" else None
