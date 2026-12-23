"""HTTP/JSON API: plug relock into a harness written in any language.

    RELOCK_TOKEN=change-me relock serve --port 8765

Rust, TypeScript, Go, Java, C# or a shell script all use relock the same way. Open an episode,
recall into the prompt, report each tool call's real outcome, then close the episode. The OpenAPI
3.1 description is served at ``GET /v1/openapi.json``.

This API is for your *harness*: the code that runs tools and checks results. Each request's
signal is trusted according to the ``source`` it declares. Never expose it to the model. Give
models the MCP server, where nothing the agent writes is trusted.

The server has no dependencies (``http.server``). It handles requests on threads and closes
episodes left idle longer than ``idle_timeout``. It refuses to listen on a non-loopback address
without a token.
"""

from __future__ import annotations

import bisect
import hmac
import ipaddress
import json
import logging
import re
import signal as _signal
import sys
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .. import __version__
from ..episode import Episode
from ..memory import Memory
from ..policy import WritePolicy
from ..signals import _PROGRAMMATIC_STATUS, _TRANSIENT_STATUS, ErrorClass, Signal
from ..types import (
    ConflictError,
    EpisodeClosedError,
    Item,
    NotFoundError,
    NotLabileError,
    Observation,
    Recall,
    RelockError,
    StoreError,
    Verdict,
)
from .toolkit import _message

log = logging.getLogger("relock.http")

MAX_BODY = 1 << 20  # 1 MiB
SOCKET_TIMEOUT = 30.0  # seconds a connection may sit idle or stall mid-request
MAX_CONNECTIONS = 256  # connections served at once; more wait in the listen backlog


class ApiError(Exception):
    def __init__(self, status: int, message: str, code: str = "bad_request") -> None:
        super().__init__(message)
        self.status = status
        self.code = code


# --------------------------------------------------------------------------- service
class Service:
    """The API's logic, independent of HTTP (easy to test and to embed)."""

    def __init__(self, memory: Memory, *, idle_timeout: float | None = 1800.0, max_episodes: int = 10_000,
                 k: int = 3) -> None:
        self.memory = memory
        self.idle_timeout = idle_timeout
        self.max_episodes = max_episodes
        self.k = k
        self._eps: dict[str, list[Any]] = {}  # id -> [episode, last_used, busy]
        self._opening = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sweeper: threading.Thread | None = None

    # ---- episode registry
    def _expired(self, last: float, busy: int) -> bool:
        return bool(self.idle_timeout) and busy == 0 and last < time.monotonic() - (self.idle_timeout or 0)

    def _sweep(self) -> None:
        if not self.idle_timeout:
            return
        with self._lock:
            stale = [eid for eid, (_, last, busy) in self._eps.items() if self._expired(last, busy)]
            eps = [self._eps.pop(eid)[0] for eid in stale]
        for ep in eps:
            self._relock(ep)

    @staticmethod
    def _relock(ep: Episode) -> None:
        try:
            ep.close()
            log.info("re-locked idle episode %s", ep.id)
        except Exception:  # pragma: no cover - closing must never break a request
            ep.memory._log_failure("failed to close idle episode %s", ep.id)

    def start_sweeper(self) -> None:
        """Re-lock idle episodes in the background, even ones no request touches again."""
        if not self.idle_timeout or self._sweeper is not None:
            return
        interval = max(0.05, min(60.0, self.idle_timeout / 4))

        def loop() -> None:
            while not self._stop.wait(interval):
                self._sweep()
        self._sweeper = threading.Thread(target=loop, name="relock-sweeper", daemon=True)
        self._sweeper.start()

    def _use(self, eid: str) -> Episode:
        expired = None
        with self._lock:
            entry = self._eps.get(eid)
            if entry is not None and self._expired(entry[1], entry[2]):
                expired, entry = self._eps.pop(eid)[0], None
            if entry is not None:
                entry[1] = time.monotonic()
                entry[2] += 1
                return entry[0]
        if expired is not None:
            self._relock(expired)
        raise ApiError(404, f"no open episode {eid!r} (closed, idle-expired or unknown)", "episode_not_found")

    def _release(self, eid: str) -> None:
        with self._lock:
            entry = self._eps.get(eid)
            if entry is not None:
                entry[1] = time.monotonic()
                entry[2] = max(0, entry[2] - 1)

    def with_episode(self, eid: str, fn: Callable[[Episode], Any]) -> Any:
        ep = self._use(eid)
        try:
            return fn(ep)
        finally:
            self._release(eid)

    # ---- operations
    def health(self) -> dict[str, Any]:
        with self._lock:
            open_eps = len(self._eps)
        return {"ok": True, "version": __version__, "open_episodes": open_eps}

    def add_item(self, body: dict[str, Any]) -> dict[str, Any]:
        item = self.memory.add(
            _str(body, "title"), _str_list(body, "clauses"), key=_opt_str(body, "key"),
            kind=_opt_str(body, "kind") or "procedure", tags=_str_list(body, "tags", required=False),
            tools=_str_list(body, "tools", required=False), meta=_opt_dict(body, "meta"),
            exist_ok=_opt_bool(body, "exist_ok", False), author=_opt_str(body, "author") or "api")
        return item_json(item)

    def list_items(self, limit: int = 500, after: str | None = None) -> dict[str, Any]:
        """A page of active items ordered by id, starting after the item id ``after``.

        A cursor rather than an offset: archiving or adding items between pages never skips
        or repeats one that stays active."""
        items = self.memory._active_items()  # cached, ordered by id
        start = bisect.bisect_right(items, after, key=lambda i: i.id) if after else 0
        page = items[start:start + limit]
        more = start + limit < len(items)
        return {"items": [item_json(i) for i in self.memory._refresh_counters(page)], "total": len(items),
                "next_after": page[-1].id if more and page else None}

    def get_item(self, ref: str, version: int | None) -> dict[str, Any]:
        return item_json(self.memory.get(ref, version))

    def history(self, ref: str) -> dict[str, Any]:
        return {"versions": [item_json(i) for i in self.memory.history(ref)]}

    def begin(self, body: dict[str, Any]) -> dict[str, Any]:
        self._sweep()
        with self._lock:
            if len(self._eps) + self._opening >= self.max_episodes:
                raise ApiError(429, f"too many open episodes ({self.max_episodes}); close some first",
                               "too_many_episodes")
            self._opening += 1
        try:  # reserve capacity without holding the registry lock across I/O or event hooks
            ep = Episode(self.memory, _opt_str(body, "task") or "", dict(_opt_dict(body, "meta") or {}))
        except BaseException:
            with self._lock:
                self._opening -= 1
            raise
        with self._lock:
            self._opening -= 1
            if not self._stop.is_set():
                self._eps[ep.id] = [ep, time.monotonic(), 0]
                return {"episode_id": ep.id}
        self._relock(ep)
        raise ApiError(503, "server is stopping", "unavailable")

    def recall(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        query = _str(body, "query")
        k = _opt_int(body, "k") or self.k
        budget = _opt_int(body, "budget_tokens")

        def run(ep: Episode) -> dict[str, Any]:
            return recall_json(ep.recall(query, k=k), budget)
        return self.with_episode(eid, run)

    def refresh(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        budget = _opt_int(body, "budget_tokens")
        return self.with_episode(eid, lambda ep: recall_json(ep.refresh(), budget))

    def attention(self) -> dict[str, Any]:
        return {"items": self.memory.attention()}

    def use(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        ref = _str(body, "item")
        return self.with_episode(eid, lambda ep: item_json(ep.use(ref)))

    def expect(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        item, statement = _str(body, "item"), _opt_str(body, "prediction") or ""
        clauses, tool = _str_list(body, "clauses", required=False) or None, _opt_str(body, "tool")
        exp = self.with_episode(eid, lambda ep: ep.expect(item, statement, clauses=clauses, tool=tool))
        return {"expectation_id": exp.id}

    def observe(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        exp_id, signal = _str(body, "expectation_id"), signal_from(body)
        args = {"args": body["args"]} if body.get("args") is not None else {}

        def run(ep: Episode) -> Observation:
            try:
                return ep.observe(exp_id, signal=signal, **args)
            except (NotFoundError, NotLabileError, EpisodeClosedError, ConflictError, StoreError):
                raise  # mapped by the handler (a conflict or store error may follow the resolve)
            except RelockError:
                # The episode reports a second observation as a RelockError; the stored row
                # tells it apart from other failures without relying on the message.
                if self._resolved_in(ep, exp_id):
                    raise ApiError(409, f"expectation {exp_id} was already observed", "already_observed") from None
                raise
        return obs_json(self.with_episode(eid, run))

    def _resolved_in(self, ep: Episode, exp_id: str) -> bool:
        try:
            row = self.memory.store.get_expectation(exp_id)
        except RelockError:
            return False
        return row.get("episode_id") == ep.id and row.get("matched") is not None

    def tool_result(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        tool, signal = _str(body, "tool"), signal_from(body)
        items = _str_list(body, "items", required=False) or None
        result = body.get("result")
        args = {"args": body["args"]} if body.get("args") is not None else {}
        obs = self.with_episode(eid, lambda ep: ep.tool_result(tool, result, signal=signal, items=items, **args))
        return {"observations": [obs_json(o) for o in obs]}

    def correct(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        item, correction = _str(body, "item"), _str(body, "correction")
        clauses = _str_list(body, "clauses", required=False) or None
        authenticated = _opt_bool(body, "authenticated", False)
        principal = _opt_str(body, "principal")
        return obs_json(self.with_episode(eid, lambda ep: ep.correct(
            item, correction, principal=principal, authenticated=authenticated, clauses=clauses)))

    def close(self, eid: str) -> dict[str, Any]:
        with self._lock:
            entry = self._eps.pop(eid, None)
        if entry is None:
            raise ApiError(404, f"no open episode {eid!r}", "episode_not_found")
        return entry[0].close()

    def close_all(self) -> None:
        self._stop.set()
        with self._lock:
            eps = [e[0] for e in self._eps.values()]
            self._eps.clear()
        for ep in eps:
            ep.close()


# --------------------------------------------------------------------------- JSON helpers
def item_json(item: Item) -> dict[str, Any]:
    keep = ("id", "key", "version", "status", "title", "kind", "clauses", "tags", "tools", "meta", "confidence",
            "confirmations", "failures", "change_kind", "reason", "author", "created_at", "archived")
    d = item.to_dict()
    return {"ref": item.ref, **{k: d[k] for k in keep}}


def recall_json(rec: Recall, budget_tokens: int | None) -> dict[str, Any]:
    context = rec.render(budget_tokens=budget_tokens)
    shown = rec.last_rendered
    return {"context": context, "items": [{**item_json(h.item), "score": round(h.score, 6), "rank": h.rank,
                                           "in_context": n < shown} for n, h in enumerate(rec)]}


def obs_json(obs: Observation) -> dict[str, Any]:
    return {"expectation_id": obs.expectation_id, "matched": obs.matched, **obs.decision.to_dict()}


_SOURCES = ("tool", "verifier", "agent", "environment")


def signal_from(body: dict[str, Any]) -> Signal:
    """Build a trusted-harness signal from ``{"ok": bool, "error": {...}, "source": ...}``.

    A failure's ``error`` fields mean the same for every source: ``transient`` and a 408, 425,
    429 or 5xx ``status`` make it transient (never evidence), ``class`` sets its error class,
    and ``detail_trusted: false`` keeps its message and correction away from the rewriter.
    """
    ok = body.get("ok")
    if not isinstance(ok, bool):
        raise ApiError(400, "'ok' must be true or false")
    source = body.get("source", "tool")
    if not isinstance(source, str):
        raise ApiError(400, "'source' must be a string")
    source = source.lower()
    if source not in _SOURCES:
        raise ApiError(400, f"unknown source {source!r}; use tool, verifier, agent or environment "
                            "(user corrections go to /correct)")
    name = _opt_str(body, "verifier")
    if name is not None and source != "verifier":
        raise ApiError(400, f"'verifier' names the verifier of a source=verifier outcome; "
                            f"it does not apply to source={source}")
    err = body.get("error") or {}
    if isinstance(err, str):
        err = {"message": err}
    if not isinstance(err, dict):
        raise ApiError(400, "'error' must be an object or a string")
    message = _opt_str(err, "message", "error.message") or ""
    correction = _opt_str(err, "correction", "error.correction")
    status = err.get("status")
    if status is not None and (not isinstance(status, int) or isinstance(status, bool)
                               or not 100 <= status <= 599):
        raise ApiError(400, "'error.status' must be an integer HTTP status (100-599)")
    transient = _opt_bool(err, "transient", False, "error.transient")
    detail_trusted = _opt_bool(err, "detail_trusted", True, "error.detail_trusted")
    if ok:
        if source == "tool":
            return Signal.ok()
        if source == "verifier":
            return Signal.verifier(True, message, correction=correction, name=name)
        if source == "agent":
            return Signal.agent_report(True, message, correction=correction)
        return Signal.observation(message, passed=True, correction=correction)

    cls = _opt_str(err, "class", "error.class")
    try:
        error_class = ErrorClass(cls) if cls else None
    except ValueError:
        raise ApiError(400, f"unknown error class {cls!r}; use one of "
                            f"{[c.value for c in ErrorClass]}") from None
    if error_class is None and status in _PROGRAMMATIC_STATUS:
        error_class = ErrorClass.PROGRAMMATIC
    transient = transient or status in _TRANSIENT_STATUS
    if source == "tool":
        if transient:
            return Signal.transient(message or "transient failure", status=status)
        return Signal.tool_error(message or "tool failed", error_class=error_class, correction=correction,
                                 detail_trusted=detail_trusted, status=status)
    if transient:  # never evidence, so a correction has nothing to apply to (as for source=tool)
        error_class, correction = ErrorClass.TRANSIENT, None
    if source == "verifier":
        sig = Signal.verifier(False, message, correction=correction, name=name)  # semantic by default
    elif source == "agent":
        sig = Signal.agent_report(False, message, correction=correction)  # unknown by default
    else:
        sig = Signal.observation(message, passed=False, correction=correction)
    data = {**sig.data, "status": status} if status is not None else sig.data
    return sig.with_(error_class=error_class or sig.error_class, detail_trusted=detail_trusted, data=data)


def _str(body: dict[str, Any], name: str) -> str:
    v = body.get(name)
    if not isinstance(v, str) or not v.strip():
        raise ApiError(400, f"'{name}' is required and must be a non-empty string")
    return v


def _opt_str(body: dict[str, Any], name: str, label: str | None = None) -> str | None:
    v = body.get(name)
    if v is None:
        return None
    if not isinstance(v, str):
        raise ApiError(400, f"'{label or name}' must be a string")
    return v


def _opt_bool(body: dict[str, Any], name: str, default: bool, label: str | None = None) -> bool:
    """A JSON boolean, strictly: "false" or 0 is rejected, never read as truthy."""
    v = body.get(name)
    if v is None:
        return default
    if not isinstance(v, bool):
        raise ApiError(400, f"'{label or name}' must be true or false")
    return v


def _opt_int(body: dict[str, Any], name: str) -> int | None:
    v = body.get(name)
    if v is None:
        return None
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise ApiError(400, f"'{name}' must be a positive integer")
    return v


def _opt_dict(body: dict[str, Any], name: str) -> dict[str, Any] | None:
    v = body.get(name)
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ApiError(400, f"'{name}' must be an object")
    return v


def _str_list(body: dict[str, Any], name: str, *, required: bool = True) -> list[str]:
    v = body.get(name)
    if v is None and not required:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v) or (required and not v):
        raise ApiError(400, f"'{name}' must be a{' non-empty' if required else ''} list of non-empty strings")
    return v


# --------------------------------------------------------------------------- routing
_ID = r"(?P<eid>[A-Za-z0-9_\-]+)"
_REF = r"(?P<ref>[^/]+)"


def _routes(svc: Service) -> list[tuple[str, re.Pattern[str], Callable[..., Any]]]:
    r = [
        ("GET", r"/v1/health", lambda m, b, q: svc.health()),
        ("GET", r"/v1/openapi\.json", lambda m, b, q: openapi()),
        ("POST", r"/v1/items", lambda m, b, q: (201, svc.add_item(b))),
        ("GET", r"/v1/items", lambda m, b, q: svc.list_items(_int_q(q, "limit", 500, 1, 5000),
                                                               (q.get("after") or [None])[0])),
        ("GET", rf"/v1/items/{_REF}/history", lambda m, b, q: svc.history(unquote(m["ref"]))),
        ("GET", rf"/v1/items/{_REF}", lambda m, b, q: svc.get_item(unquote(m["ref"]), _version(q))),
        ("GET", r"/v1/attention", lambda m, b, q: svc.attention()),
        ("POST", r"/v1/episodes", lambda m, b, q: (201, svc.begin(b))),
        ("POST", rf"/v1/episodes/{_ID}/recall", lambda m, b, q: svc.recall(m["eid"], b)),
        ("POST", rf"/v1/episodes/{_ID}/refresh", lambda m, b, q: svc.refresh(m["eid"], b)),
        ("POST", rf"/v1/episodes/{_ID}/use", lambda m, b, q: svc.use(m["eid"], b)),
        ("POST", rf"/v1/episodes/{_ID}/expect", lambda m, b, q: (201, svc.expect(m["eid"], b))),
        ("POST", rf"/v1/episodes/{_ID}/observe", lambda m, b, q: svc.observe(m["eid"], b)),
        ("POST", rf"/v1/episodes/{_ID}/tool-result", lambda m, b, q: svc.tool_result(m["eid"], b)),
        ("POST", rf"/v1/episodes/{_ID}/correct", lambda m, b, q: svc.correct(m["eid"], b)),
        ("POST", rf"/v1/episodes/{_ID}/close", lambda m, b, q: svc.close(m["eid"])),
    ]
    return [(meth, re.compile(f"^{pat}$"), fn) for meth, pat, fn in r]


def _int_q(q: dict[str, list[str]], name: str, default: int, lo: int, hi: int | None) -> int:
    if name not in q:
        return default
    try:
        value = int(q[name][0])
    except ValueError:
        raise ApiError(400, f"'{name}' must be an integer") from None
    if value < lo or (hi is not None and value > hi):
        raise ApiError(400, f"'{name}' must be between {lo} and {hi}" if hi is not None else f"'{name}' must be >= {lo}")
    return value


def _version(q: dict[str, list[str]]) -> int | None:
    if "version" not in q:
        return None
    try:
        return int(q["version"][0])
    except ValueError:
        raise ApiError(400, "'version' must be an integer") from None


PUBLIC = {"/v1/health", "/v1/openapi.json"}


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook``: a repeated key is refused, never resolved to its last value."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ApiError(400, f"duplicate key {key!r} in the JSON body", "bad_json")
        out[key] = value
    return out


def make_handler(svc: Service, token: str | None) -> type[BaseHTTPRequestHandler]:
    routes = _routes(svc)

    class Handler(BaseHTTPRequestHandler):
        server_version = f"relock/{__version__}"
        protocol_version = "HTTP/1.1"
        timeout = SOCKET_TIMEOUT  # idle keep-alive and stalled clients are disconnected

        def log_message(self, fmt: str, *args: Any) -> None:  # route access logs to logging
            log.debug("%s - %s", self.address_string(), fmt % args)

        def _send(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
            data = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":  # a body after a HEAD response would desync keep-alive
                self.wfile.write(data)

        def _error(self, status: int, code: str, message: str, headers: dict[str, str] | None = None) -> None:
            self._send(status, {"error": {"code": code, "message": message}}, headers)

        def _fail(self, status: int, code: str, message: str) -> None:
            """Answer and drop the connection: the request's framing can't be trusted."""
            self.close_connection = True
            self._error(status, code, message)

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
            """Protocol errors the base class answers itself (bad request line, oversized
            headers, unknown method) are JSON too, and end the connection."""
            self.close_connection = True
            try:
                phrase = HTTPStatus(code).phrase
            except ValueError:
                phrase = "error"
            self._error(code, "not_implemented" if code == 501 else "bad_request", message or phrase)

        def _read_body(self) -> bytes | None:
            """The request body, or None after answering an error. Never reads past MAX_BODY."""
            te_all = self.headers.get_all("Transfer-Encoding") or []
            cl_all = self.headers.get_all("Content-Length") or []
            if len(cl_all) > 1 or len(te_all) > 1:  # which one counts is how requests get smuggled
                self._fail(400, "bad_request",
                           f"more than one {'Content-Length' if len(cl_all) > 1 else 'Transfer-Encoding'} header")
                return None
            te = te_all[0] if te_all else None
            cl = cl_all[0] if cl_all else None
            if te is not None:
                if cl is not None:
                    self._fail(400, "bad_request", "both Transfer-Encoding and Content-Length")
                    return None
                if te.strip().lower() != "chunked":
                    self._fail(501, "not_implemented", f"unsupported Transfer-Encoding {te!r}")
                    return None
                return self._read_chunked()
            if cl is None or not cl.strip():
                return b""
            cl = cl.strip()
            if not (cl.isascii() and cl.isdigit()):  # isdigit() alone accepts "²" and other digits
                self._fail(400, "bad_request", "invalid Content-Length")
                return None
            length = int(cl)
            if length > MAX_BODY:
                # Drain a moderately oversized body so the client reads the 413, not a reset.
                if length <= 8 * MAX_BODY:
                    while length > 0:
                        chunk = self.rfile.read(min(length, 1 << 16))
                        if not chunk:
                            break
                        length -= len(chunk)
                self._fail(413, "too_large", f"request body over {MAX_BODY} bytes")
                return None
            return self.rfile.read(length) if length else b""

        def _read_chunked(self) -> bytes | None:
            out = bytearray()
            while True:
                line = self.rfile.readline(1024)
                size_s = line.split(b";", 1)[0].strip()
                if not line.endswith(b"\n") or not size_s or any(c not in b"0123456789abcdefABCDEF" for c in size_s):
                    self._fail(400, "bad_request", "malformed chunked body")
                    return None
                size = int(size_s, 16)
                if size == 0:
                    for _ in range(64):  # trailer fields, then the blank line
                        if self.rfile.readline(1024) in (b"\r\n", b"\n", b""):
                            return bytes(out)
                    self._fail(400, "bad_request", "too many trailer fields")
                    return None
                if len(out) + size > MAX_BODY:
                    self._fail(413, "too_large", f"request body over {MAX_BODY} bytes")
                    return None
                data = self.rfile.read(size)
                if len(data) < size or self.rfile.readline(4) not in (b"\r\n", b"\n"):
                    self._fail(400, "bad_request", "malformed chunked body")
                    return None
                out += data

        def _dispatch(self, method: str) -> None:
            path = urlsplit(self.path)
            raw = self._read_body()
            if raw is None:
                return None
            if token and path.path not in PUBLIC:
                given = self.headers.get("Authorization", "")
                if not (given.startswith("Bearer ") and hmac.compare_digest(given[7:].encode(), token.encode())):
                    return self._error(401, "unauthorized", "missing or wrong bearer token")
            allowed = []
            for meth, rx, fn in routes:
                m = rx.match(path.path)
                if not m:
                    continue
                if meth != method:
                    allowed.append(meth)
                    continue
                try:
                    body = json.loads(raw, object_pairs_hook=_unique_keys) if raw.strip() else {}
                    if not isinstance(body, dict):
                        raise ApiError(400, "request body must be a JSON object")
                    out = fn(m.groupdict(), body, parse_qs(path.query))
                except json.JSONDecodeError as e:
                    return self._error(400, "bad_json", f"invalid JSON: {e}")
                except RecursionError:
                    return self._error(400, "bad_json", "JSON nested too deeply")
                except ApiError as e:
                    return self._error(e.status, e.code, _message(e))
                except NotFoundError as e:
                    return self._error(404, "not_found", _message(e))
                except (NotLabileError, EpisodeClosedError, ConflictError) as e:
                    return self._error(409, type(e).__name__, _message(e))
                except StoreError as e:  # the detail names the database: log it, don't send it
                    log.warning("database error on %s %s: %s", method, path.path, e)
                    return self._error(503, "unavailable", "the database is unavailable; try again later")
                except (RelockError, ValueError, TypeError) as e:
                    return self._error(400, "bad_request", _message(e))
                except Exception:
                    svc.memory._log_failure("unhandled error on %s %s", method, path.path)
                    return self._error(500, "internal", "internal server error")
                status, payload = out if isinstance(out, tuple) else (200, out)
                return self._send(status, payload)
            if allowed:
                methods = sorted(set(allowed))
                return self._error(405, "method_not_allowed", f"use {' or '.join(methods)}",
                                   {"Allow": ", ".join(methods)})
            return self._error(404, "no_route", f"no route for {method} {path.path}")

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        # No route takes these; they get a JSON 405 (with Allow) or 404, not the base class's
        # HTML 501 page. Going through _dispatch also drains any body they carry.
        def do_HEAD(self) -> None:
            self._dispatch("HEAD")

        def do_OPTIONS(self) -> None:
            self._dispatch("OPTIONS")

        def do_PUT(self) -> None:
            self._dispatch("PUT")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

        def do_PATCH(self) -> None:
            self._dispatch("PATCH")

    return Handler


class _Server(ThreadingHTTPServer):
    """A thread per connection, at most ``max_connections`` at once (the rest wait to be accepted)."""

    daemon_threads = True
    request_queue_size = 256  # connections waiting to be accepted; the default, 5, refuses bursts

    def __init__(self, addr: tuple[str, int], handler: type[BaseHTTPRequestHandler], *,
                 max_connections: int = MAX_CONNECTIONS) -> None:
        self._slots = threading.BoundedSemaphore(max_connections)
        super().__init__(addr, handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        self._slots.acquire()
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Log through ``logging`` instead of printing socketserver's traceback to stderr."""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):  # reset, broken pipe, aborted (WinError 10053)
            log.debug("client %s disconnected: %r", client_address, exc)
        else:
            log.exception("error serving %s", client_address)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_server(memory: Memory, host: str = "127.0.0.1", port: int = 8765, *, token: str | None = None,
                idle_timeout: float | None = 1800.0, k: int = 3, max_connections: int = MAX_CONNECTIONS,
                ) -> tuple[ThreadingHTTPServer, Service]:
    """Build (but don't start) the server; idle episodes are swept in the background.

    Refuses a non-loopback bind without a token.
    """
    if not token and not _is_loopback(host):
        raise ValueError(f"refusing to listen on {host!r} without a token: set RELOCK_TOKEN "
                         "(anyone who can reach this port could rewrite your agent's memory)")
    svc = Service(memory, idle_timeout=idle_timeout, k=k)
    server = _Server((host, port), make_handler(svc, token), max_connections=max_connections)
    svc.start_sweeper()
    return server, svc


def _warm(memory: Memory) -> None:
    try:
        started = time.monotonic()
        n = memory.warm()
        log.info("loaded %d item(s) in %.1fs", n, time.monotonic() - started)
    except Exception as e:  # the first recall loads them instead, and reports any lasting problem
        log.warning("could not load memory ahead of the first recall: %s", e)


def serve(db: str | None = None, *, host: str = "127.0.0.1", port: int = 8765, token: str | None = None,
          rewriter: Any = None, idle_timeout: float | None = 1800.0, k: int = 3,
          policy: WritePolicy | None = None, embed: Any = None, redact: Any = None) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    memory = Memory(db, rewriter=rewriter, policy=policy, embed=embed, redact=redact)
    server, svc = make_server(memory, host, port, token=token, idle_timeout=idle_timeout, k=k)
    # In the background, so health checks are answered at once; a recall that comes first waits for it.
    threading.Thread(target=_warm, args=(memory,), name="relock-warm", daemon=True).start()
    where = f"http://{host}:{server.server_address[1]}"
    print(f"relock {__version__} serving {where}/v1 (OpenAPI: {where}/v1/openapi.json)"
          f"{'' if token else ' - no token: loopback only'}", flush=True)

    def _terminate(*_: Any) -> None:  # docker stop / systemd: re-lock and close cleanly
        raise KeyboardInterrupt
    try:
        _signal.signal(_signal.SIGTERM, _terminate)
    except ValueError:  # pragma: no cover - not the main thread
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        svc.close_all()
        memory.close()


# --------------------------------------------------------------------------- OpenAPI
def openapi() -> dict[str, Any]:
    """OpenAPI 3.1 description of the API (also committed as ``docs/openapi.json``)."""
    S = {"type": "string"}
    strs = {"type": "array", "items": S}

    def ref(name: str) -> dict[str, str]:
        return {"$ref": f"#/components/schemas/{name}"}

    def body(schema: dict[str, Any]) -> dict[str, Any]:
        return {"required": True, "content": {"application/json": {"schema": schema}}}

    def ok(schema: dict[str, Any], code: str = "200", desc: str = "OK") -> dict[str, Any]:
        return {code: {"description": desc, "content": {"application/json": {"schema": schema}}},
                "default": {"description": "Error", "content": {"application/json": {"schema": ref("Error")}}}}

    eid = [{"name": "episode_id", "in": "path", "required": True, "schema": S}]
    iref = [{"name": "ref", "in": "path", "required": True, "schema": S, "description": "Item key or id."}]
    outcome = {
        "type": "object", "required": ["ok"],
        "properties": {
            "ok": {"type": "boolean", "description": "Did the call succeed / the prediction hold?"},
            "source": {"type": "string", "enum": ["tool", "verifier", "agent", "environment"], "default": "tool",
                       "description": "Who observed the outcome. tool and verifier are trusted; agent and "
                                      "environment are logged but never rewrite memory (by default)."},
            "error": {"oneOf": [S, ref("ErrorDetail")]},
            "verifier": {**S, "description": "Verifier name. Only with source=verifier; a 400 otherwise."},
            "args": {"description": "The call's arguments, any JSON. Send them: they tell a failure that went away by "
                                    "itself (the same call works later) from one the agent worked around (it changed "
                                    "the call). Compared within the episode only; never stored."},
        },
    }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "relock",
            "version": __version__,
            "summary": "Memory for AI agents that makes corrections stick: it fixes the outdated rule "
                       "instead of adding another note.",
            "description": (
                "Language-neutral API for relock. Call it from your harness, the code that runs tools "
                "and checks results, never from the model. Loop: POST /episodes, /recall (put "
                "`context` in the prompt), report each tool call with /tool-result, then /close. "
                "Authenticate with `Authorization: Bearer $RELOCK_TOKEN` when the server has a token."),
            "license": {"name": "Apache-2.0", "identifier": "Apache-2.0"},
        },
        "servers": [{"url": "http://127.0.0.1:8765"}],
        "components": {
            "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}},
            "schemas": {
                "Error": {"type": "object", "properties": {"error": {"type": "object", "properties": {
                    "code": S, "message": S}}}},
                "Clause": {"type": "object", "properties": {"id": S, "text": S}},
                "Item": {"type": "object", "properties": {
                    "ref": S, "id": S, "key": {"type": ["string", "null"]}, "version": {"type": "integer"},
                    "status": S, "title": S, "kind": S, "clauses": {"type": "array", "items": ref("Clause")},
                    "tags": strs, "tools": strs, "meta": {"type": "object"}, "confidence": {"type": "number"},
                    "confirmations": {"type": "integer"}, "failures": {"type": "integer"},
                    "change_kind": S, "reason": {"type": ["string", "null"]}, "author": {"type": ["string", "null"]},
                    "created_at": S, "archived": {"type": "boolean"}}},
                "Hit": {"allOf": [ref("Item"), {"type": "object", "properties": {
                    "score": {"type": "number", "description": "Retrieval score; higher is more relevant."},
                    "rank": {"type": "integer", "minimum": 0, "description": "Position in this recall, from 0."},
                    "in_context": {"type": "boolean", "description": "Whether `context` includes it. An item that "
                                   "budget_tokens cut off gets no tool outcomes."}}}]},
                "ErrorDetail": {"type": "object", "properties": {
                    "message": S,
                    "correction": {**S, "description": "The rule that would have been right, e.g. "
                                                        "'Pass dates as YYYY-MM-DD.' Drives the rewrite."},
                    "status": {"type": "integer", "minimum": 100, "maximum": 599,
                               "description": "HTTP status of the failed call, if any. "
                                              "408/425/429/5xx count as transient."},
                    "transient": {"type": "boolean", "description": "Timeouts, rate limits: never rewrite."},
                    "class": {"type": "string", "enum": [c.value for c in ErrorClass],
                              "description": "Default: programmatic for a 4xx status, else unknown "
                                             "(semantic for source=verifier)."},
                    "detail_trusted": {"type": "boolean", "default": True,
                                       "description": "false if message/correction echo remote content; "
                                                      "the failure still counts but its text never reaches "
                                                      "the rewriter."}},
                    "description": "How a failure is weighed. The fields mean the same for every source."},
                "Outcome": outcome,
                "Decision": {"type": "object", "properties": {
                    "expectation_id": S, "matched": {"type": "boolean"}, "reason": S,
                    "verdict": {"type": "string", "enum": [v.value for v in Verdict]},
                    "review_id": {**S, "description": "Pending proposal id, only for the review verdict."},
                    "item_id": S, "version": {"type": "integer"}, "new_version": {"type": ["integer", "null"]},
                    "evidence": {"type": "number"}, "required": {"type": "number"}, "delta": {}}},
                "EpisodeSummary": {"type": "object", "properties": {
                    "episode_id": S,
                    "recalled": {**strs, "description": "Refs of the items recalled or used in the episode."},
                    "expectations": {"type": "integer", "description": "Expectations recorded in the episode."},
                    "rewrites": {"type": "object", "additionalProperties": {"type": "integer"},
                                 "description": "Rewrites made in the episode, by item id."},
                    "close_decisions": {"type": "array", "items": ref("Decision"),
                                        "description": "Decisions taken at close (with rewrite_on=close); "
                                                       "these carry no expectation_id or matched."}}},
            },
        },
        "security": [{"bearer": []}],
        "paths": {
            "/v1/health": {"get": {"summary": "Liveness and version", "security": [], "responses": ok(
                {"type": "object", "properties": {"ok": {"type": "boolean"}, "version": S,
                                                  "open_episodes": {"type": "integer"}}})}},
            "/v1/openapi.json": {"get": {"summary": "This document", "security": [],
                                         "responses": ok({"type": "object"})}},
            "/v1/items": {
                "get": {"summary": "List active items, ordered by id, a page at a time", "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer", "default": 500, "minimum": 1,
                                                                "maximum": 5000}},
                    {"name": "after", "in": "query", "schema": S,
                     "description": "Return items after this item id: pass the previous page's next_after."}],
                    "responses": ok({"type": "object", "properties": {
                        "items": {"type": "array", "items": ref("Item")}, "total": {"type": "integer"},
                        "next_after": {"type": ["string", "null"], "description": "null on the last page"}}})},
                "post": {"summary": "Add a procedure", "requestBody": body({
                    "type": "object", "required": ["title", "clauses"], "properties": {
                        "title": S, "clauses": strs, "key": S, "kind": S, "tags": strs,
                        "tools": {**strs, "description": "Tools this item governs; their outcomes resolve it."},
                        "meta": {"type": "object"}, "exist_ok": {"type": "boolean", "default": False},
                        "author": {**S, "default": "api",
                                   "description": "Recorded as the version's author, for audit."}}}),
                    "responses": ok(ref("Item"), "201", "Created")},
            },
            "/v1/items/{ref}": {"get": {"summary": "Get the active (or a given) version", "parameters": [
                *iref, {"name": "version", "in": "query", "schema": {"type": "integer"}}], "responses": ok(ref("Item"))}},
            "/v1/items/{ref}/history": {"get": {"summary": "All versions, oldest first", "parameters": iref,
                                                "responses": ok({"type": "object", "properties": {
                                                    "versions": {"type": "array", "items": ref("Item")}}})}},
            "/v1/attention": {"get": {
                "summary": "Items that keep failing: stuck ones first, then fixes waiting for review",
                "responses": ok({"type": "object", "properties": {"items": {"type": "array", "items": {
                    "type": "object", "properties": {
                        "item": S, "item_id": S, "title": S, "version": {"type": "integer"},
                        "state": {"type": "string", "enum": ["stuck", "review", "watching"]},
                        "failures": {"type": "integer"}, "evidence": {"type": "number"},
                        "required": {"type": "number"}, "since": S, "last_at": S,
                        "tool": {"type": ["string", "null"]}, "last_error": {"type": ["string", "null"]},
                        "judged": {"type": ["string", "null"], "description":
                                   "Why the model left the rule as it is, if it was asked."},
                        "next": {**S, "description": "What to do about it."}}}}}})}},
            "/v1/episodes": {"post": {"summary": "Open an episode (a reconsolidation window)", "requestBody": body(
                {"type": "object", "properties": {"task": S, "meta": {"type": "object"}}}),
                "responses": ok({"type": "object", "properties": {"episode_id": S}}, "201", "Created")}},
            "/v1/episodes/{episode_id}/recall": {"post": {
                "summary": "Retrieve procedures; recalled items become editable in this episode",
                "parameters": eid, "requestBody": body({"type": "object", "required": ["query"], "properties": {
                    "query": S, "k": {"type": "integer", "minimum": 1},
                    "budget_tokens": {"type": "integer", "minimum": 1}}}),
                "responses": ok({"type": "object", "properties": {
                    "context": {**S, "description": "Prompt block to give the model."},
                    "items": {"type": "array", "items": ref("Hit")}}})}},
            "/v1/episodes/{episode_id}/refresh": {"post": {
                "summary": "Recalled items that changed since they were shown (for long tasks)",
                "description": "Call it between steps. If `context` isn't empty, add it to the prompt: it replaces the "
                               "versions recalled earlier in this episode.",
                "parameters": eid, "requestBody": body({"type": "object", "properties": {
                    "budget_tokens": {"type": "integer", "minimum": 1}}}),
                "responses": ok({"type": "object", "properties": {
                    "context": S, "items": {"type": "array", "items": ref("Hit")}}})}},
            "/v1/episodes/{episode_id}/use": {"post": {
                "summary": "Load an item by key (also makes it editable)", "parameters": eid,
                "requestBody": body({"type": "object", "required": ["item"], "properties": {"item": S}}),
                "responses": ok(ref("Item"))}},
            "/v1/episodes/{episode_id}/expect": {"post": {
                "summary": "Record a prediction before acting (optional; tool-result creates one if absent)",
                "parameters": eid, "requestBody": body({"type": "object", "required": ["item"], "properties": {
                    "item": S, "prediction": S, "clauses": {**strs, "description": "Clause ids relied on; "
                                                                               "limits what can be rewritten."},
                    "tool": {**S, "description": "Bind to a tool so /tool-result resolves it."}}}),
                "responses": ok({"type": "object", "properties": {"expectation_id": S}}, "201", "Created")}},
            "/v1/episodes/{episode_id}/observe": {"post": {
                "summary": "Resolve one expectation with an outcome", "parameters": eid,
                "requestBody": body({"allOf": [outcome, {"type": "object", "required": ["expectation_id"],
                                                         "properties": {"expectation_id": S}}]}),
                "responses": ok(ref("Decision"))}},
            "/v1/episodes/{episode_id}/tool-result": {"post": {
                "summary": "Report a tool call's real outcome (what @mem.wrap does in Python)",
                "parameters": eid,
                "requestBody": body({"allOf": [outcome, {"type": "object", "required": ["tool"], "properties": {
                    "tool": S, "result": {}, "items": {**strs, "description": "Attribute to these items "
                                                                         "instead of by tool name."}}}]}),
                "responses": ok({"type": "object", "properties": {
                    "observations": {"type": "array", "items": ref("Decision")}}})}},
            "/v1/episodes/{episode_id}/correct": {"post": {
                "summary": "A human correction (rewrites only with authenticated=true)", "parameters": eid,
                "requestBody": body({"type": "object", "required": ["item", "correction"], "properties": {
                    "item": S, "correction": S, "clauses": strs, "principal": S,
                    "authenticated": {"type": "boolean", "default": False,
                                      "description": "Set only after your app verified the user."}}}),
                "responses": ok(ref("Decision"))}},
            "/v1/episodes/{episode_id}/close": {"post": {
                "summary": "Re-lock: the episode's items are no longer editable", "parameters": eid,
                "responses": ok(ref("EpisodeSummary"))}},
        },
    }


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(openapi(), indent=2))
