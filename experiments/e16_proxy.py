"""E16 recording proxy: sits between a client framework (Inspect, an agent SDK, ...) and the
model server, both on 127.0.0.1 inside the Modal container, and writes one JSON line per request.

    python e16_proxy.py --port 8001 --upstream http://127.0.0.1:8000 --log DIR/proxy.jsonl

The client's request is forwarded as sent, with one instrumentation field added for chat and text
completions (`return_token_ids: true`, a vLLM option that makes the server report the prompt ids
it built and the ids it sampled; it changes neither). The reply goes back to the client with those
extra fields removed, so the framework sees what it would see without the proxy. Streaming replies
are passed through chunk by chunk and recorded as raw text. A `X-E16-Tag` header, if present, is
stored with the record, as is the job label the runner sets through POST /e16/label. Stacks that do not know `return_token_ids` are run with `--no-inject`.
"""

from __future__ import annotations

import argparse
import json
import time

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

HOP = {"content-length", "transfer-encoding", "connection", "content-encoding", "host"}


def build(upstream: str, log_path: str, inject: bool) -> Starlette:
    client = httpx.AsyncClient(base_url=upstream, timeout=1800)
    logf = open(log_path, "a")  # noqa: SIM115
    seq = {"n": 0, "label": None}

    def write(rec):
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()

    async def handle(req: Request):
        raw = await req.body()
        path = req.url.path
        if path == "/e16/label":  # the runner names the job whose requests follow
            seq["label"] = json.loads(raw)["label"]
            return Response(b"ok")
        headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
        seq["n"] += 1
        rec = {"seq": seq["n"], "t": time.time(), "method": req.method, "path": path,
               "query": str(req.url.query), "tag": req.headers.get("x-e16-tag"), "label": seq["label"]}  # fmt: skip
        body = None
        if raw and "json" in req.headers.get("content-type", ""):
            body = json.loads(raw)
            rec["request"] = body
        gen = path.endswith(("/chat/completions", "/completions"))
        fwd = raw
        if gen and inject and isinstance(body, dict):
            fwd = json.dumps({**body, "return_token_ids": True}).encode()
        url = path + (f"?{req.url.query}" if req.url.query else "")
        if isinstance(body, dict) and body.get("stream"):
            up = client.build_request(req.method, url, content=fwd, headers=headers)
            r = await client.send(up, stream=True)
            chunks = []

            async def relay():
                async for c in r.aiter_raw():
                    chunks.append(c)
                    yield c
                await r.aclose()
                write({**rec, "status": r.status_code, "latency": time.time() - rec["t"],
                       "stream": b"".join(chunks).decode("utf-8", "replace")})  # fmt: skip

            return StreamingResponse(
                relay(), status_code=r.status_code,
                headers={k: v for k, v in r.headers.items() if k.lower() not in HOP},
            )  # fmt: skip
        try:
            r = await client.request(req.method, url, content=fwd, headers=headers)
        except (
            httpx.ReadError,
            httpx.RemoteProtocolError,
        ):  # stale keep-alive connection: once more
            rec["retried"] = True
            r = await client.request(req.method, url, content=fwd, headers=headers)
        out = r.content
        rec.update(status=r.status_code, latency=time.time() - rec["t"])
        if "json" in r.headers.get("content-type", ""):
            data = r.json()
            rec["response"] = data
            if gen and inject and isinstance(data, dict):
                data = {k: v for k, v in data.items() if k != "prompt_token_ids"}
                data["choices"] = [
                    {k: v for k, v in c.items() if k not in ("token_ids", "prompt_token_ids")}
                    for c in data.get("choices", [])
                ]
                out = json.dumps(data).encode()
        elif gen:
            rec["response_text"] = r.text[:2000]
        if gen or path.endswith(("/responses", "/messages", "/api/chat", "/api/generate")):
            write(rec)
        return Response(out, status_code=r.status_code,
                        headers={k: v for k, v in r.headers.items() if k.lower() not in HOP})  # fmt: skip

    return Starlette(routes=[Route("/{p:path}", handle, methods=["GET", "POST", "DELETE", "PUT"])])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--upstream", default="http://127.0.0.1:8000")
    p.add_argument("--log", required=True)
    p.add_argument("--no-inject", action="store_true")
    a = p.parse_args()
    uvicorn.run(build(a.upstream, a.log, not a.no_inject), host="127.0.0.1", port=a.port,
                log_level="warning")  # fmt: skip
