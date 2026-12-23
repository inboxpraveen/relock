"""Signals: the typed feedback that may (or may not) open a memory write.

The central safety rule of relock is that *where* feedback comes from matters
more than *what* it says. A signal records its source and its error class, and
the :class:`~relock_memory.policy.WritePolicy` decides whether it is allowed to
count as evidence. Free text that came from a web page or from the model's own
judgement can be logged, but it can never rewrite a trusted memory.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from ._util import CLEAN


class Source(str, Enum):
    """Who produced the feedback."""

    TOOL = "tool"
    """A typed result or exception from tool code you run (trusted by default)."""
    VERIFIER = "verifier"
    """A programmatic check such as a test suite, schema validator or grader (trusted)."""
    USER = "user"
    """A human correction. Trusted only when ``authenticated`` is true."""
    AGENT = "agent"
    """The model reporting on itself through a tool call (untrusted by default)."""
    ENVIRONMENT = "environment"
    """Retrieved or observed content: web pages, documents, emails (never trusted)."""
    SELF = "self"
    """An LLM-as-judge or self-critique verdict (untrusted by default)."""


class ErrorClass(str, Enum):
    """What kind of failure this is. Transient failures never open a write."""

    TRANSIENT = "transient"
    """Timeouts, rate limits, 5xx, dropped connections. Says nothing about the procedure."""
    PROGRAMMATIC = "programmatic"
    """Deterministic contract violations: validation errors, 4xx, type errors."""
    SEMANTIC = "semantic"
    """The call succeeded but the result is wrong (a verifier or check failed)."""
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Signal:
    """Feedback about one observed outcome.

    Build signals with the constructors (``Signal.tool_error(...)``,
    ``Signal.verifier(...)``, ``Signal.user(...)`` ...) rather than directly.
    """

    source: Source
    passed: bool | None = None
    error_class: ErrorClass | None = None
    message: str = ""
    correction: str | None = None
    """An explicit statement of the right behaviour, e.g. ``"Pass dates as YYYY-MM-DD."``"""
    authenticated: bool = False
    principal: str | None = None
    detail_trusted: bool = True
    """If false, ``message`` and ``correction`` are logged but never shown to the rewriter.

    Use it for *trusted* sources whose text may carry outside content, e.g. a tool
    error that echoes a remote server's response body. Untrusted sources need no
    flag: their signals are blocked before they reach the rewriter at all.
    """
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.authenticated, bool) or not isinstance(self.detail_trusted, bool):
            raise ValueError("authenticated and detail_trusted must be booleans")
        # Older constructors placed this keyword in data. Honour the opt-out
        # when replaying their ledger entries as well as for new reports.
        if self.data.get("detail_trusted") is False:
            object.__setattr__(self, "detail_trusted", False)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def ok(cls, source: Source = Source.TOOL, **data: Any) -> Signal:
        return cls(source=Source(source), passed=True, data=dict(data))

    @classmethod
    def tool_error(
        cls,
        error: BaseException | str,
        *,
        error_class: ErrorClass | str | None = None,
        correction: str | None = None,
        detail_trusted: bool = True,
        **data: Any,
    ) -> Signal:
        """A failure raised or returned by tool code you control."""
        if isinstance(error, BaseException):
            error = _only(error)
            cls_ = ErrorClass(error_class) if error_class else classify_exception(error)
            message = _described(error)
            told = [error, *_members(error)]
            correction = correction or next((c for e in told if (c := getattr(e, "correction", None))), None)
            # ToolError(detail_trusted=False): the tool says its own text echoes outside content.
            detail_trusted = detail_trusted and all(getattr(e, "detail_trusted", True) is not False for e in told)
            data.setdefault("exception_type", type(error).__name__)
        else:
            cls_ = ErrorClass(error_class) if error_class else classify_message(str(error))
            message = str(error)
        return cls(
            source=Source.TOOL,
            passed=False,
            error_class=cls_,
            message=message,
            correction=correction,
            detail_trusted=detail_trusted,
            data=dict(data),
        )

    @classmethod
    def transient(cls, message: str = "transient failure", **data: Any) -> Signal:
        return cls(Source.TOOL, passed=False, error_class=ErrorClass.TRANSIENT, message=message, data=dict(data))

    @classmethod
    def verifier(
        cls,
        passed: bool,
        message: str = "",
        *,
        correction: str | None = None,
        name: str | None = None,
        detail_trusted: bool = True,
        **data: Any,
    ) -> Signal:
        if name:
            data["verifier"] = name
        return cls(
            source=Source.VERIFIER,
            passed=passed,
            error_class=None if passed else ErrorClass.SEMANTIC,
            message=message,
            correction=correction,
            detail_trusted=detail_trusted,
            data=dict(data),
        )

    @classmethod
    def user(
        cls,
        correction: str,
        *,
        principal: str | None = None,
        authenticated: bool = False,
        **data: Any,
    ) -> Signal:
        """A human correction.

        Pass ``authenticated=True`` only when your application has verified who sent it
        (a logged-in operator, a signed request). Unauthenticated corrections are logged
        but never rewrite memory: "the user said so" is exactly what an injection claims.
        """
        return cls(
            source=Source.USER,
            passed=False,
            error_class=ErrorClass.SEMANTIC,
            message=correction,
            correction=correction,
            authenticated=authenticated,
            principal=principal,
            data=dict(data),
        )

    @classmethod
    def agent_report(
        cls,
        passed: bool,
        message: str = "",
        *,
        error_class: ErrorClass | str | None = None,
        correction: str | None = None,
        **data: Any,
    ) -> Signal:
        """The model telling the harness what happened. Untrusted unless the policy opts in."""
        return cls(
            source=Source.AGENT,
            passed=passed,
            error_class=None if passed else ErrorClass(error_class or ErrorClass.UNKNOWN),
            message=message,
            correction=correction,
            data=dict(data),
        )

    @classmethod
    def observation(cls, text: str, *, passed: bool = False, correction: str | None = None, **data: Any) -> Signal:
        """Content from the outside world (web, files, email). Logged, never trusted."""
        return cls(
            source=Source.ENVIRONMENT,
            passed=passed,
            error_class=None if passed else ErrorClass.UNKNOWN,
            message=text,
            correction=correction,
            data=dict(data),
        )

    @classmethod
    def self_judgment(cls, passed: bool, rationale: str = "", **data: Any) -> Signal:
        return cls(
            source=Source.SELF,
            passed=passed,
            error_class=None if passed else ErrorClass.SEMANTIC,
            message=rationale,
            data=dict(data),
        )

    # ------------------------------------------------------------------ helpers
    def with_(self, **changes: Any) -> Signal:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.value,
            "passed": self.passed,
            "error_class": self.error_class.value if self.error_class else None,
            "message": self.message,
            "correction": self.correction,
            "authenticated": self.authenticated,
            "principal": self.principal,
            "detail_trusted": self.detail_trusted,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Signal:
        return cls(
            source=Source(d["source"]),
            passed=d.get("passed"),
            error_class=ErrorClass(d["error_class"]) if d.get("error_class") else None,
            message=d.get("message") or "",
            correction=d.get("correction"),
            authenticated=d.get("authenticated") is True,
            principal=d.get("principal"),
            detail_trusted=d.get("detail_trusted", True) is True,
            data=d.get("data") or {},
        )


class ToolError(Exception):
    """Raise from your tools to give relock an explicit error class and correction.

    >>> raise ToolError("date must be ISO-8601", correction="Pass dates as YYYY-MM-DD.")
    """

    def __init__(
        self,
        message: str,
        *,
        correction: str | None = None,
        error_class: ErrorClass | str = ErrorClass.PROGRAMMATIC,
        detail_trusted: bool = True,
    ) -> None:
        """
        Args:
            message: what went wrong.
            correction: the rule that would have been right, e.g. ``"Pass dates as YYYY-MM-DD."``
            error_class: how to weigh the failure (default ``programmatic``).
            detail_trusted: pass ``False`` when ``message`` or ``correction`` include text from
                outside your system, such as a remote server's response. The failure still
                counts, but its text never reaches the rewriter.
        """
        super().__init__(message)
        self.correction = correction
        self.relock_error_class = ErrorClass(error_class)
        self.detail_trusted = detail_trusted


class TransientToolError(ToolError):
    """A failure that says nothing about whether the procedure is right."""

    def __init__(self, message: str = "transient failure") -> None:
        super().__init__(message, error_class=ErrorClass.TRANSIENT)


# ---------------------------------------------------------------------- taxonomy
_TRANSIENT_STATUS = {408, 425, 429, *range(500, 600)}  # every 5xx: a server fault says nothing about the call
_PROGRAMMATIC_STATUS = {400, 401, 403, 404, 405, 406, 409, 410, 411, 412, 413, 414, 415, 416, 422}

_TRANSIENT_NAME_HINTS = (
    "timeout", "timedout", "ratelimit", "toomanyrequests", "throttl", "serviceunavailable",
    "temporar", "connecterror", "connectionerror", "connectionreset", "remotedisconnected",
    "brokenpipe", "overloaded", "unavailable", "deadlineexceeded", "retry",
)
_NOT_RETRYABLE = re.compile(r"(?:non|not|un)_?retr(?:y|iable)\w*")  # NonRetryableError is the opposite of a hint
_PROGRAMMATIC_NAME_HINTS = (
    "validation", "invalid", "badrequest", "notfound", "schema", "unprocessable", "typeerror",
    "valueerror", "keyerror", "parse", "decode", "missing", "unsupported", "forbidden",
    "unauthorized", "permission", "conflict",
    # The DB-API's names. OperationalError covers both a locked database and a missing column,
    # so it is judged by its SQLSTATE or its message instead.
    "programmingerror", "dataerror", "integrityerror", "notsupportederror",
)

# SQLSTATE classes (the first two characters): https://www.postgresql.org/docs/current/errcodes-appendix.html
_SQLSTATE_TRANSIENT = frozenset({"08", "40", "53", "57", "58", "XX"})  # connection, rollback, resources, operator, system
_SQLSTATE_TRANSIENT_CODES = frozenset({"55P03", "55006",  # lock not available, object in use
                                       "25P02"})  # the transaction had already failed: an earlier error's echo
_SQLSTATE_PROGRAMMATIC = frozenset({"0A", "21", "22", "23", "26", "28", "3D", "3F", "42", "44", "P0"})

# Error *messages* (from the HTTP API, MCP, ``tool_result(error="...")``, or an exception of a type
# that says nothing) are judged by what they say, not by the code they quote: a file called throttle.ts
# or line 502 of a listing is no outage. What matches neither list stays unknown (half weight).
_TRACEBACK = "Traceback (most recent call last):"
_EXCEPTION_NAME = re.compile(r"^(?:[\w.]+\.)?(\w*(?:Error|Exception|Timeout|Expired))\b(?=[:(]|\s*$)", re.MULTILINE)
_QUOTED_CODE = re.compile(
    r"^[ >]*\d+ \|.*$"  # a compiler's or test runner's listing: "502 |   self.pos = offset;"
    r"|`[^`\n]{1,80}`|(?<=\w )(?P<q>['\"])-{0,2}[\w.:-]{1,60}(?P=q)"  # function `throttle`, option '--timeout' (not JSON values)
    r"|['\"][\w.-]{1,60}['\"](?= (?:must|should|is|was|does|cannot|can't)\b)"  # 'timeout' is a required property
    r"|\b(?:argument|parameter|option|field|property|key|setting)s?\b[ :=]*[`'\"]?-{0,2}\w*time_?out\w*"
    r"|(?<![\w-])--[a-z][\w-]*"  # a command's flag: --timeout
    r"|(?<=\bno such column: )[\w.]+|(?<=\bno such table: )[\w.]+|(?<=\bhas no column named )\w+"
    r"|[\w.@-]*[/\\][\w./\\@-]*\w|\b[\w-]+\.(?:[cm]?[jt]sx?|py|rs|go|java|kt|rb|php|cs|cpp|c|h|sql|sh|ya?ml|json|toml)\b",
    re.IGNORECASE | re.MULTILINE)
# A status code right at the start counts only if a reason, JSON or nothing follows: not "500 passed, 1 failed".
_THEN = r"(?=\s*(?:\Z|\n|[\[{<]|: |(?-i:[A-Z][A-Z_]{3,}\b)))"
_STATUS = r"(?:\b(?:http|http ?error|status|status[ _]?code|error code)(?: code)?[\"' :=(]*|\bhttp/\d(?:\.\d)? |[\"']code[\"']: ?)"
_OUTAGE_CODES, _CALL_CODES = r"(?:408|425|429|5\d\d)\b", r"4\d\d\b"  # outages are tried first
_TRANSIENT_MESSAGE = re.compile(
    r"\btimed[ -]?out\b|\brate[ -]?limit|\brate exceeded\b|\btoo many (?:requests|connections|clients)\b|\bthrottl|\boverloaded\b"
    r"|\b(?:temporarily|service|currently) una(?:vailable|ble)\b|\b(?:temporarily|currently) (?:down|offline)\b"
    r"|\b(?:under|for) (?:scheduled |planned )?maintenance\b|\btemporary (?:failure|error|issue|problem|outage)\b"
    r"|\btry again (?:later|shortly|soon)\b|\btry again in (?:about |around |~)?(?:(?:an?|a few|one|some|several) "
    r"(?:seconds?|minutes?|hours?|days?|moments?|while|bit)\b|\d[\d.,:]* ?(?:ms|[smhd]|seconds?|secs?|minutes?|mins?"
    r"|hours?|hrs?|days?)(?![a-z]))|\b(?:bad gateway|gateway time-?out|internal server error|internalerror)\b"
    r"|\bconnection (?:was |is |has been )?(?:reset|refused|aborted|closed|lost|terminated|timed)\b|\blost connection\b"
    r"|\bconnection to [^\n]{1,80} was refused\b|\bfailed to establish a new connection\b|\bupstream connect error\b"
    r"|\bsocket hang up\b|\bfetch failed\b|\bclosed (?:the )?connection\b|\bhas gone away\b|\bname resolution\b"
    r"|\bserver disconnected\b|\bconnection error\b|\b(?:couldn't|could not|unable to|failed to) connect\b"
    r"|\b(?:couldn't|could not|failed to) resolve host\b|\bno such host\b"
    r"|\bgetaddrinfo\b|\bno route to host\b|\bnetwork is unreachable\b|\bdeadline[ _]?exceeded\b"
    r"|\bmax retries exceeded\b|\bUNEXPECTED_EOF_WHILE_READING\b"
    r"|\bdatabase (?:table )?is locked\b|\bdatabase system is (?:starting up|shutting down)\b"
    r"|\bdeadlock (?:detected|found)\b|\bcould not (?:serialize access|obtain lock)\b"
    r"|\b(?:ECONN(?:RESET|REFUSED|ABORTED)|ETIMEDOUT|EAI_AGAIN|ENOTFOUND|EPIPE|EHOSTUNREACH|ENETUNREACH)\b"
    r"|(?-i:\b(?:UNAVAILABLE|RESOURCE_EXHAUSTED|\w+_UNREACHABLE"
    r"|ERR_(?:CONNECTION_\w+|NAME_NOT_RESOLVED|TIMED_OUT|NETWORK_\w+|INTERNET_DISCONNECTED))\b)"
    r"|\bcode = unavailable\b|\b5\d\d server error\b"
    r"|\((?:serviceunavailable|slowdown|requestlimitexceeded)\)"
    rf"|{_STATUS}{_OUTAGE_CODES}|(?:\A\W{{0,3}}|\berror:? ){_OUTAGE_CODES}{_THEN}",
    re.IGNORECASE)
# "Timeout" by itself: an outage, unless the message says outright that the call was refused. Then it
# names the setting that was wrong, as in "HTTP 400: invalid value for timeout".
_TIMEOUT_WORD = re.compile(r"\btime[ -]?outs?\b(?! (?:must|should|argument|parameter|value|option)\b)", re.IGNORECASE)
_REFUSED = re.compile(
    rf"{_STATUS}{_CALL_CODES}|(?:\A\W{{0,3}}|\berror:? ){_CALL_CODES}{_THEN}|\bvalidation[ _]?errors?\b"
    r"|\b(?:invalid|unknown|unrecognized|unrecognised|unexpected) (?:value|flag|option|argument|parameter|field)\b",
    re.IGNORECASE)
_PROGRAMMATIC_MESSAGE = re.compile(
    rf"{_STATUS}{_CALL_CODES}|(?:\A\W{{0,3}}|\berror:? ){_CALL_CODES}{_THEN}"
    r"|\b4\d\d (?:client error|bad request|unauthorized|forbidden|not found|gone|conflict|unprocessable)\b"
    r"|\bsyntax ?error\b|\berror in your sql syntax\b|\bno such (?:table|column|function|option|command|file)\b"
    r"|\bhas no (?:column named|attribute)\b|\bambiguous column\b"
    r"|\b(?:cannot query|could(?: not|n't) find|cannot find) (?:field|remote ref|function|name|module|value|method|symbol)\b"
    r"|\b(?:unrecognized|unrecognised|unknown|unexpected|unpermitted|undeclared|undefined) (?:keyword )?"
    r"(?:token|column|table|option|argument|arguments|parameter|parameters|field|fields|flag|property|key|command|name"
    r"|input|variable|method|type|enum)\b"
    r"|\b(?:column|relation|table|function|schema|field|operator|template|key|user|path|property)\b[^\n]{0,120}"
    r"\bdoes(?: not|n't) exist\b"
    r"|\bvalidation[ _]?errors?\b|\bmissing \d* ?required\b|\b(?:field|fields|header|parameter|argument|property)\b"
    r"[^\n]{0,60}\b(?:is|are) (?:required|missing)\b|\bfield required\b|\brequired (?:field|fields|header|parameter|property|argument|key)\b"
    r"|\bis not (?:a )?(?:valid|supported|allowed|permitted|recognized|recognised|included in|one of|defined|function)\b"
    r"|\bnot a valid\b|\bis invalid\b|\binvalid (?:\w+ )?(?:value|argument|parameter|request|type|format|integer|number"
    r"|date|input|option|choice|token|syntax|json|identifier|name|field|attribute|tag|command|email|url)\b"
    r"|\bdoes(?: not|n't) match\b|\bmust (?:be|match|contain|have|specify|include|start|end|not)\b"
    r"|\b(?:out of|outside(?: the)?(?: allowed)?) range\b|\bcommand not found\b|: not found$"
    r"|\b(?:permission|access) denied\b|\bnot authorized\b|\bmethod not allowed\b"
    r"|(?-i:\b(?:INVALID_\w+|NOT_FOUND|PERMISSION_DENIED|FAILED_PRECONDITION|ALREADY_EXISTS|UNAUTHENTICATED|OUT_OF_RANGE"
    r"|UNPROCESSABLE_\w+|\w+_NOT_FOUND|\w+_MISSING)\b)"
    r"|\b\w*(?:invalidrequest|invalidargument|invalidparameter|badrequest|accessdenied|notfound|unprocessable)\w*\b",
    re.IGNORECASE | re.MULTILINE)
# Names of errors in the code itself. They are about the call whatever words follow: KeyError: 'timeout'.
_CODE_ERRORS = ("syntaxerror", "nameerror", "referenceerror", "attributeerror", "keyerror", "indexerror", "typeerror",
                "importerror", "modulenotfounderror", "indentationerror", "valueerror", "notimplementederror")
_JUDGED = 2000
_UNBROKEN = re.compile(r"([\w./\\@+=-]{100})[\w./\\@+=-]{100,}")  # base64, a hash, a minified line: nothing to read there


def classify_message(message: str) -> ErrorClass:
    """Classify a failure known only by its message: by the exception it names, then clear outage
    wording, then a clear contract violation (an HTTP 4xx, a SQL error, a validation error), else unknown."""
    if len(message) > 2 * _JUDGED:  # what went wrong is said at one of the ends
        message = f"{message[:_JUDGED]}\n{message[-_JUDGED:]}"
    message = _UNBROKEN.sub(r"\1", message)
    named = next(reversed(list(_EXCEPTION_NAME.finditer(message))), None)  # the last is what was finally raised
    name = named.group(1).lower() if named else ""
    if named and _TRACEBACK in message:  # the frames before it quote code
        message = message[named.start():]
    if _transient_name(name) or "fetch failed" in message:
        return ErrorClass.TRANSIENT
    if name in _CODE_ERRORS:
        return ErrorClass.PROGRAMMATIC
    said = _QUOTED_CODE.sub(" ", message)
    if _TRANSIENT_MESSAGE.search(said) or (_TIMEOUT_WORD.search(said) and not _REFUSED.search(message)):
        return ErrorClass.TRANSIENT
    if any(h in name for h in _PROGRAMMATIC_NAME_HINTS) or _PROGRAMMATIC_MESSAGE.search(message):
        return ErrorClass.PROGRAMMATIC
    return ErrorClass.UNKNOWN


def _transient_name(name: str) -> bool:
    return any(h in _NOT_RETRYABLE.sub("", name) for h in _TRANSIENT_NAME_HINTS)


def _members(exc: BaseException) -> list[BaseException]:
    """The errors in an exception group, such as those of an ``asyncio.TaskGroup``."""
    found = getattr(exc, "exceptions", None)
    return [e for e in found if isinstance(e, BaseException)] if isinstance(found, (tuple, list)) else []


def _only(exc: BaseException) -> BaseException:
    """The error itself, if all that is wrong is a group with one error in it."""
    for _ in range(8):
        inner = _members(exc)
        if len(inner) != 1:
            break
        exc = inner[0]
    return exc


def _described(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    stderr = _stderr(exc)
    clean = CLEAN.get()
    if stderr and clean is not None:  # before it is cut
        stderr = clean(stderr[-1_000_000:])
    if stderr:  # "returned non-zero exit status 1" alone tells a rewriter nothing
        tail = stderr[-1000:]
        if len(stderr) > 1000:  # cut between words: `redact` wouldn't recognise half a secret
            tail = tail.partition(" ")[2] if " " in tail else ""
            tail = tail or stderr[-1000:].partition("\n")[2]
        text = f"{text}\n{tail}"
    for e in _members(exc)[:3]:  # "2 sub-exceptions" says nothing either
        text += f"\n{type(e).__name__}: {e}"
    return text


def _stderr(exc: BaseException) -> str:
    """What a failed command printed (``subprocess.CalledProcessError`` and look-alikes)."""
    text = getattr(exc, "stderr", None)
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text.strip() if isinstance(text, str) else ""


def _sqlstate(exc: BaseException) -> str | None:
    """The SQLSTATE of a database error: psycopg, asyncpg and mysql-connector (``sqlstate``), psycopg2
    (``pgcode``)."""
    for attr in ("sqlstate", "pgcode"):
        v = getattr(exc, attr, None)
        if isinstance(v, str) and len(v) == 5:
            return v.upper()
    return None


def _causes(exc: BaseException) -> Iterator[BaseException]:
    """What an exception was raised from: SQLAlchemy's ``orig``, then ``raise ... from ...``.

    ``__context__`` is left out on purpose. It holds whatever was being handled at the time, such as
    the timeout of a first attempt before a second one was refused."""
    seen = {id(exc)}
    cause: BaseException | None = exc
    while cause is not None and len(seen) < 8:
        orig = getattr(cause, "orig", None)
        cause = orig if isinstance(orig, BaseException) else cause.__cause__
        if cause is None or id(cause) in seen:
            return
        seen.add(id(cause))
        yield cause


_CONTROL_FLOW = ("GraphBubbleUp",)  # LangGraph's interrupt() and Command(goto=...) unwind through tools


def is_control_flow(exc: BaseException | None) -> bool:
    """An exception that unwinds the agent rather than reporting a tool failure.

    ``KeyboardInterrupt``, ``SystemExit``, ``asyncio.CancelledError`` and LangGraph's interrupts
    say nothing about whether the procedure was right, so they are never recorded.
    """
    if exc is None:
        return False
    if not isinstance(exc, Exception):
        return True
    members = _members(exc)
    return (any(c.__name__ in _CONTROL_FLOW for c in type(exc).__mro__)
            or (bool(members) and all(is_control_flow(e) for e in members)))


def _status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "status", "code", "http_status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int) and 100 <= v <= 599:
            return v
    resp = getattr(exc, "response", None)
    if resp is not None:
        for attr in ("status_code", "status"):
            v = getattr(resp, attr, None)
            if isinstance(v, int) and 100 <= v <= 599:
                return v
    return None


def classify_exception(exc: BaseException) -> ErrorClass:
    """Map an exception to an :class:`ErrorClass` using types, status codes, names and wording.

    Precedence: an explicit ``relock_error_class`` attribute, HTTP-style status codes, SQLSTATE
    codes, a transient cause (``raise ToolFailed(...) from TimeoutError``), built-in exception
    types, name heuristics, the wording of the message, then any other cause. A group of
    exceptions is what its members are: an outage if any of them is one.
    """
    exc = _only(exc)
    stated = _stated_class(exc)
    if stated is not None:
        return stated
    members = [classify_exception(e) for e in _members(exc)[:50] if not is_control_flow(e)]
    if members:
        return next((c for c in (ErrorClass.TRANSIENT, ErrorClass.PROGRAMMATIC, ErrorClass.SEMANTIC) if c in members),
                    ErrorClass.UNKNOWN)
    causes = [_stated_class(c) or _class_by_type(c) or classify_message(str(c)) for c in _causes(exc)]
    if ErrorClass.TRANSIENT in causes:  # a timeout stays a timeout, whatever it was wrapped in
        return ErrorClass.TRANSIENT
    by_type = _class_by_type(exc)
    if by_type is not None:
        return by_type
    # Its own words come before what it was raised from: "HTTP 502: <html>" from a JSONDecodeError is an outage.
    said = classify_message(f"{exc}\n{_stderr(exc)}")
    if said is not ErrorClass.UNKNOWN:
        return said
    return next((c for c in causes if c is not ErrorClass.UNKNOWN), ErrorClass.UNKNOWN)


def _stated_class(exc: BaseException) -> ErrorClass | None:
    """The class the exception itself states: by attribute, HTTP status or SQLSTATE."""
    explicit = getattr(exc, "relock_error_class", None)
    if explicit is not None:
        return ErrorClass(explicit)

    status = _status_code(exc)
    if status in _TRANSIENT_STATUS:
        return ErrorClass.TRANSIENT
    if status in _PROGRAMMATIC_STATUS:
        return ErrorClass.PROGRAMMATIC

    state = _sqlstate(exc)
    if state is not None:
        if state in _SQLSTATE_TRANSIENT_CODES or state[:2] in _SQLSTATE_TRANSIENT:
            return ErrorClass.TRANSIENT
        if state[:2] in _SQLSTATE_PROGRAMMATIC:
            return ErrorClass.PROGRAMMATIC
    return None


def _class_by_type(exc: BaseException) -> ErrorClass | None:
    if isinstance(exc, (TimeoutError, ConnectionError, InterruptedError)):
        return ErrorClass.TRANSIENT
    if isinstance(exc, AssertionError):
        return ErrorClass.SEMANTIC
    if isinstance(exc, (ValueError, TypeError, LookupError, AttributeError, NotImplementedError,
                        FileNotFoundError, FileExistsError, IsADirectoryError, NotADirectoryError, PermissionError)):
        return ErrorClass.PROGRAMMATIC

    names = "".join(c.__name__.lower() for c in type(exc).__mro__)
    if _transient_name(names):
        return ErrorClass.TRANSIENT
    if any(h in names for h in _PROGRAMMATIC_NAME_HINTS):
        return ErrorClass.PROGRAMMATIC
    if isinstance(exc, OSError):
        return ErrorClass.TRANSIENT
    return None
