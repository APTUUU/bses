"""JSON-lines protocol shared by the benchmark servers (standard library only).

A server runs in its own environment (llm or jahs group), started by benchmarks/server_client.py
from the main environment. It writes one line {"ready": true, "info": {...}} once the benchmark is
loaded, then answers one request line with one response line:
    request  {"op": "evaluate", ...}      response {"ok": true, "result": {...}}
                                           or      {"ok": false, "error": "...", "traceback": "..."}
    request  {"op": "info"}               response {"ok": true, "result": <info>}
    request  {"op": "shutdown"}           response {"ok": true, "result": {}} and the server exits
If loading fails, the server writes {"ready": false, "error": ..., "traceback": ...} and exits 1.
Errors are reported, never hidden or retried (study rule 4).

Library output must not reach the protocol stream: protect_stdout() moves file descriptor 1 to
stderr and returns a private copy of the original stdout for the protocol.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Callable, TextIO


def protect_stdout() -> TextIO:
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def _send(out: TextIO, msg: dict) -> None:
    out.write(json.dumps(msg, allow_nan=True) + "\n")
    out.flush()


def fail_to_start(out: TextIO, exc: BaseException) -> int:
    _send(out, {"ready": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    return 1


def serve(handle: Callable[[dict], dict], info: dict, out: TextIO, inp: TextIO | None = None) -> int:
    inp = inp if inp is not None else sys.stdin
    _send(out, {"ready": True, "info": info})
    for line in inp:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "shutdown":
                _send(out, {"ok": True, "result": {}})
                return 0
            result = info if op == "info" else handle(req)
            _send(out, {"ok": True, "result": result})
        except Exception as e:  # reported to the client, which raises (rule 4)
            _send(out, {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
    return 0
