"""Single-process web service. Readers keep the last snapshot while RSS refreshes."""
import asyncio
import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager

from openai import OpenAI
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from episode_index import (BASE_DIR, CACHE_VERSION, DEFAULT_RSS_URL, OPENAI_CONFIGURED,
                           SearchEngine, get_logo_path)

WEB = BASE_DIR / "web"
FIELDS = ("episode_id", "title", "season", "episode_number", "published",
          "duration_seconds", "episode_url", "audio_url")


def public_episode(ep):
    return {**{k: ep.get(k) for k in FIELDS}, "transcript": bool(ep.get("transcript_text"))}


def snapshot():
    engine = SearchEngine.__new__(SearchEngine)
    engine.rss_url = DEFAULT_RSS_URL
    engine.client = OpenAI(timeout=25, max_retries=1) if OPENAI_CONFIGURED else None
    cache = engine._load_cache()
    manifest = cache.get("manifest", {})
    if manifest.get("cache_version") != CACHE_VERSION or manifest.get("rss_url") != DEFAULT_RSS_URL:
        return None
    engine.index_manifest = manifest
    engine.episodes = cache["episodes"]
    engine.chunks = [c for ep in engine.episodes for c in ep["chunks"]]
    engine.last_error = None
    return engine


async def sync(state):
    while True:
        try:
            fresh = await run_in_threadpool(state.engine.refreshed if state.engine else SearchEngine)
            if fresh.last_error:
                logging.warning("%s", fresh.last_error)
            if fresh.episodes and (not fresh.last_error or not state.engine):
                state.engine = fresh
            state.failed = bool(fresh.last_error)
        except Exception:
            state.failed = True
            logging.exception("Archive refresh failed")
        await asyncio.sleep(900 if state.engine else 60)


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.engine = snapshot()
    state.failed = False
    state.requests = deque()
    state.slots = asyncio.Semaphore(3)
    task = asyncio.create_task(sync(state))
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def archive(request):
    state = request.app.state
    engine = state.engine
    return JSONResponse(dict(episodes=[public_episode(e) for e in engine.episodes] if engine else [],
                             synced=engine.index_manifest.get("last_indexed_at") if engine else None,
                             failed=state.failed))


async def ask(request):
    state = request.app.state
    engine = state.engine
    if not engine:
        return JSONResponse({"error": "The archive is loading. Try again shortly."}, 503)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 8192:
            return JSONResponse({"error": "Please shorten the question."}, 413)
    try:
        payload = json.loads(body)
        q = payload["question"].strip()
        previous = payload.get("previous", "").strip()
        if not q or len(q) > 400 or len(previous) > 801:
            raise ValueError
    except (ValueError, AttributeError, KeyError, TypeError):
        return JSONResponse({"error": "Enter a question of up to 400 characters."}, 400)
    now = time.monotonic()
    while state.requests and now - state.requests[0] > 60:
        state.requests.popleft()
    if len(state.requests) >= 60 or state.slots.locked():
        return JSONResponse({"error": "Search is busy. Try again in a moment."}, 429)
    state.requests.append(now)
    async with state.slots:
        result = await run_in_threadpool(engine.search, q, previous)
    sources = [{k: c.get(k) for k in (*FIELDS, "source", "chunk_text")} for c in result["sources"]]
    return JSONResponse(dict(answer=result["answer"], sources=sources,
                             episodes=[public_episode(e) for e in result["matched_episodes"]]))


app = Starlette(lifespan=lifespan, routes=[
    Route("/", lambda r: FileResponse(WEB / "index.html")),
    Route("/logo.jpg", lambda r: FileResponse(get_logo_path())),
    Route("/health", lambda r: JSONResponse({"ok": True})),
    Route("/api/archive", archive),
    Route("/api/ask", ask, methods=["POST"]),
    Mount("/web", app=StaticFiles(directory=WEB)),
])
