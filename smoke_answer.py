"""Run .venv/bin/python smoke_answer.py from the checkout with an existing archive.

Uses OPENAI_API_KEY or a hidden terminal prompt. Sends a fixed question and public
podcast excerpts to OpenAI. No server startup, RSS sync, or archive indexing.
"""
import asyncio
from collections import deque
from getpass import GetPassWarning, getpass
import os
import re
import sys
import time
import warnings

import httpx
from openai import OpenAI

import episode_index
import server


async def check(engine):
    state = server.app.state
    state.engine = engine
    state.requests = deque()
    state.slots = asyncio.Semaphore(3)
    # ASGITransport does not run the lifespan that starts background sync.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),
                                 base_url="http://local") as site:
        reply = await site.post("/api/ask", json={
            "question": "What did we say about SUN Bucks?", "previous": ""})
        reply.raise_for_status()
        result = reply.json()
    return result["answer"], result["sources"]


def main():
    if episode_index.ANSWER_MODEL != "gpt-6-luna":
        sys.exit("Expected gpt-6-luna. Check OPENAI_RESPONSE_MODEL and the PR checkout.")
    engine = server.snapshot()
    if not engine:
        sys.exit("An existing HHM archive snapshot is required. Nothing rebuilt.")
    key = os.getenv("OPENAI_API_KEY")
    if not key and sys.stdin.isatty():
        warnings.simplefilter("error", GetPassWarning)
        key = getpass("OpenAI API key (hidden, for this run only): ")
    if not key:
        sys.exit("Missing OPENAI_API_KEY. Run from an interactive terminal.")

    completed = []
    failures = []
    with OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0,
                timeout=25) as client:
        engine.client = client
        create = client.responses.create

        def track(**options):
            try:
                response = create(**options)
            except Exception as exc:
                failures.append(f"OpenAI request failed: {type(exc).__name__} "
                                f"(HTTP {getattr(exc, 'status_code', 'unavailable')})")
                raise
            if response.status != "completed" or not re.fullmatch(
                    r"gpt-6-luna(?:-\d{4}-\d{2}-\d{2})?", response.model):
                failures.append("Incomplete response or unexpected model.")
                raise ValueError(failures[-1])
            completed.append(options["max_output_tokens"])
            return response

        client.responses.create = track
        start = time.monotonic()
        answer, sources = asyncio.run(check(engine))
    if failures:
        sys.exit(failures[0])
    if completed != [450, 80] or "[1]" not in answer or not sources or not any(
            "sun bucks" in s["chunk_text"].lower() for s in sources):
        sys.exit("No verified SUN Bucks answer. Check model output and snapshot.")
    print(f"PASS /api/ask: Luna answer and review in {time.monotonic() - start:.1f}s")
    print(answer)
    for i, source in enumerate(sources, 1):
        print(f"[{i}] {source['title']} — {source['episode_url']}")


if __name__ == "__main__":
    main()
