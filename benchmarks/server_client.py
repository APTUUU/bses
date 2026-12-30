"""Client for the benchmark servers (benchmarks/servers/), used from the main environment.

JAHS-Bench-201 and BoLT cannot share an environment with carps, so
each runs as a subprocess in its own environment (jahs or llm group) and is queried here with a
configuration and a fidelity. Protocol: benchmarks/servers/_protocol.py.

Any server error, a server that dies, or a timeout raises ServerError with the server's message and
the end of its stderr. Nothing is retried (study rule 4).
"""
from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any

SERVERS = Path(__file__).resolve().parent / "servers"


class ServerError(RuntimeError):
    """The benchmark server reported an error, died, or did not answer in time."""


class BenchmarkServer:
    """One server subprocess: start, call, close. Usable as a context manager."""

    def __init__(self, python: str | os.PathLike, script: str, args: list[str], *,
                 env: dict[str, str] | None = None, start_timeout: float = 900, call_timeout: float = 300):
        self.cmd = [str(python), "-I", str(SERVERS / script), *args]
        self.env = env
        self.start_timeout = start_timeout
        self.call_timeout = call_timeout
        self.info: dict | None = None
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._stderr: collections.deque = collections.deque(maxlen=200)

    # -- lifecycle ---------------------------------------------------------------------------
    def start(self) -> dict:
        if self._proc is not None:
            raise ServerError("server already started")
        if not Path(self.cmd[0]).exists():
            raise ServerError(f"server python not found: {self.cmd[0]}")
        self._proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, bufsize=1,
                                      env={**os.environ, **(self.env or {})})
        self._lines = queue.Queue()  # fresh per process, so a restart never reads the old one's lines
        threading.Thread(target=self._pump, args=(self._proc.stdout, self._lines), daemon=True).start()
        threading.Thread(target=self._drain, args=(self._proc.stderr,), daemon=True).start()
        msg = self._read(self.start_timeout, "start")
        if not msg.get("ready"):
            self.close()
            raise ServerError(f"server failed to start: {msg.get('error')}\n{msg.get('traceback', '')}"
                              f"{self._stderr_tail()}")
        self.info = msg["info"]
        return self.info

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=30)
        except Exception:
            pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def __enter__(self) -> BenchmarkServer:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- calls -------------------------------------------------------------------------------
    def call(self, op: str, **payload: Any) -> dict:
        if self._proc is None or self._proc.poll() is not None:
            raise ServerError(f"server is not running{self._stderr_tail()}")
        try:
            self._proc.stdin.write(json.dumps({"op": op, **payload}) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise ServerError(f"server stdin closed: {e}{self._stderr_tail()}") from e
        msg = self._read(self.call_timeout, op)
        if not msg.get("ok"):
            raise ServerError(f"server error in {op}: {msg.get('error')}\n{msg.get('traceback', '')}")
        return msg["result"]

    # -- internals ---------------------------------------------------------------------------
    @staticmethod
    def _pump(stream, q: queue.Queue) -> None:
        for line in stream:
            q.put(line)
        q.put(None)

    def _drain(self, stream) -> None:
        for line in stream:
            self._stderr.append(line.rstrip("\n"))

    def _read(self, timeout: float, what: str) -> dict:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise ServerError(f"no answer to {what} within {timeout} s{self._stderr_tail()}") from None
        if line is None:
            code = self._proc.wait() if self._proc else None
            raise ServerError(f"server exited (code {code}) during {what}{self._stderr_tail()}")
        try:
            return json.loads(line)
        except json.JSONDecodeError as e:
            raise ServerError(f"bad protocol line during {what}: {line!r}") from e

    def _stderr_tail(self, n: int = 30) -> str:
        tail = list(self._stderr)[-n:]
        return ("\n--- server stderr (last lines) ---\n" + "\n".join(tail)) if tail else ""
