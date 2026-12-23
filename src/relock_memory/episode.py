"""Episodes: the reconsolidation window.

    recall  ->  items become labile (editable) for this episode only
    expect  ->  the agent states what a recalled item predicts
    observe ->  outcome vs. prediction; a trusted mismatch is a prediction error
    rewrite ->  enough evidence -> the item that fired is edited in place
    close   ->  re-lock: the labile set is gone, late writes raise
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from ._util import CLEAN, Call, call_key, new_id, same_call, short_repr, truncate
from .checks import as_check, returned_error, succeeds
from .delta import DeltaError, apply, validate
from .delta import diff as clause_diff
from .policy import WritePolicy
from .rewriters import LLM_CALL_FAILED, Evidence, Proposal, RewriteRequest
from .signals import (
    ErrorClass,
    Signal,
    Source,
    classify_exception,
    classify_message,
    is_control_flow,
)
from .types import (
    ConflictError,
    Decision,
    EpisodeClosedError,
    Expectation,
    Hit,
    Item,
    NotFoundError,
    NotLabileError,
    Observation,
    Recall,
    RelockError,
    Verdict,
)

if TYPE_CHECKING:
    from .memory import Memory

log = logging.getLogger("relock_memory")

MAX_TEXT = 2000
"""Longest error message, reason or query text stored in the ledger; longer text is cut."""

REWRITER_EVIDENCE = 20
"""Most pending errors shown to the rewriter for one rewrite: authoritative ones, then the newest."""

EVIDENCE_PAGE = 50
"""Pending errors read at a time. One page is normally all a decision needs, so a procedure that
keeps failing without a known fix doesn't cost more with every failure."""

RETRY_DECLINED_S = 3600.0
RETRY_UNREACHABLE_S = 60.0
"""How long a rewriter that declined (or could not be reached) is not asked about the same item
version again, unless a new correction arrives or the evidence has doubled. The ledger holds the
last answer, so the wait covers every episode and process. See :meth:`Episode._recently_declined`."""

_MISSING: Any = object()
# The check of a tool nobody described, compared by identity: only here is a returned error a question.
# With an explicit check=succeeds() the caller has said that such a result is a normal one.
_UNJUDGED = succeeds()
_CORRECT_ATTEMPTS = 3  # versions a human correction is tried against when others keep rewriting the item


@dataclass(frozen=True)
class _Plan:
    """A rewrite the evidence justifies: what the rewriter is asked, and what its answer will settle."""

    request: RewriteRequest
    pending: list[dict[str, Any]]
    authoritative: bool
    explained: tuple[str, ...]  # other items' expectations about the same failed calls
    base: dict[str, Any]
    asked: dict[str, Any]


@dataclass
class Claim:
    """A tool call that a framework callback (LangChain's) records. A tool wrapped with a check of its
    own takes it over, because the callback only sees the result as text."""

    episode: Episode
    tool: str
    expectations: list[Expectation]
    args: Any = None
    here: Callable[[], bool | None] = lambda: None
    """Whether the running code belongs to this call: ``None`` if the framework doesn't say."""
    certain: bool = False  # the framework always says so inside its own calls
    taken: bool = False  # by the wrapper, or by the callback itself once the call has ended


CLAIM: ContextVar[Claim | None] = ContextVar("relock_claim", default=None)


class Episode:
    """One task attempt. Use as a context manager so it always re-locks."""

    def __init__(self, memory: Memory, task: str = "", meta: dict[str, Any] | None = None, *,
                 policy: WritePolicy | None = None) -> None:
        if policy is not None and not isinstance(policy, WritePolicy):
            raise TypeError(f"policy must be a WritePolicy, not {type(policy).__name__}")
        self.memory = memory
        self.store = memory.store
        self.policy = policy or memory.policy  # fixed for the episode's lifetime
        self.id = new_id("ep")
        self.task = task = memory._redacted(task)
        self.meta = memory._redacted(dict(meta or {}))
        self.closed = False
        self._lock = threading.RLock()
        self._labile: dict[str, Item] = {}
        self._shown: dict[str, Item] = {}  # item id -> the version the model last saw
        self._unseen: set[str] = set()  # recalled, but cut from the prompt by a token budget
        self._expectations: dict[str, Expectation] = {}  # open ones only; resolved ones are dropped
        self._explicit: dict[tuple[str, str], list[str]] = {}  # (item id, tool) -> open explicit expectation ids
        self._in_flight: set[str] = set()  # explicit predictions reserved by a running tool
        self._n_expectations = 0
        self._rewrites: Counter[str] = Counter()
        self._claims: dict[str, list[Claim]] = {}  # tool -> its calls that a framework callback is recording
        self._siblings: dict[str, list[Expectation]] = {}  # expectation id -> all that one tool call resolves
        # What this task's own calls say about its failures. Argument digests stay in memory only.
        self._failed_calls: dict[str, Call | None] = {}  # error id -> the call that failed
        self._damped: dict[tuple[str, int, tuple[str, str | None]], list[str]] = {}  # other tasks' errors cancelled here
        self._token: Any = None
        self._owner: Any = None  # the Toolkit that opened this episode for itself, if any
        self._titles_listed = False  # by a Toolkit, which lists what else is in memory once per task
        self.summary: dict[str, Any] = {}
        event = self.store.make_event("episode_open", episode_id=self.id, data={"task": task, "meta": self.meta})
        self.store.create_episode(self.id, task, self.meta, event=event)
        memory._register(self)
        memory._publish(event)

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> Episode:
        self._token = self.memory._ctx.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.close()
        finally:
            self._deactivate()

    def _deactivate(self) -> None:
        if self._token is not None:
            try:
                self.memory._ctx.reset(self._token)
            except ValueError:  # exited in a different context (e.g. another task)
                self.memory._ctx.set(None)
            self._token = None

    async def __aenter__(self) -> Episode:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Like leaving a plain ``with``, but the store (and a rewrite at close) never holds up the loop."""
        try:
            await self.aclose()
        except BaseException:  # cancelled, perhaps before a thread got to it: it is closed all the same
            self.memory._in_background(self.close)
            raise
        finally:
            self._deactivate()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return f"Episode({self.id}, {state}, labile={sorted(i.ref for i in self._labile.values())})"

    @contextlib.contextmanager
    def activate(self) -> Iterator[Episode]:
        """Make this the active episode in the current thread or task, without closing it on exit.

        Wrapped tools find their episode through a context variable. Asyncio tasks inherit it,
        but plain worker threads (``ThreadPoolExecutor``, ``threading.Thread``) start without it.
        Wrap the work in ``with ep.activate():`` there, or submit it with :meth:`run`.
        """
        token = self.memory._ctx.set(self)
        try:
            yield self
        finally:
            try:
                self.memory._ctx.reset(token)
            except ValueError:  # reset from a different context
                self.memory._ctx.set(None)

    def run(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Call ``fn(*args, **kwargs)`` with this episode active: ``pool.submit(ep.run, tool, x)``."""
        with self.activate():
            return fn(*args, **kwargs)

    def _ensure_open(self) -> None:
        if self.closed:
            raise EpisodeClosedError(f"episode {self.id} has re-locked; open a new episode to write")

    @property
    def labile(self) -> dict[str, Item]:
        """Items that may be edited in this episode (id -> version as recalled or last rewritten)."""
        return dict(self._labile)

    # ------------------------------------------------------------------ reactivation
    def recall(self, query: str, k: int = 3, *, kinds: list[str] | None = None,
               tags: list[str] | None = None) -> Recall:
        """Retrieve the top-``k`` active items. Every returned item becomes labile."""
        self._ensure_open()
        clean = self.memory._redacted(query)  # it may go to an embeddings endpoint, too
        hits = self.memory._ranked_hits(clean, k, kinds=kinds, tags=tags)
        stored_query = truncate(clean, MAX_TEXT)
        event = self.store.make_event("recall", episode_id=self.id, data={
            "query": stored_query, "hits": [{"ref": h.item.ref, "version": h.item.version, "score": round(h.score, 4)}
                                     for h in hits]})
        with self._lock:
            self._ensure_open()
            self.store.add_retrievals(self.id, stored_query,
                                      [(h.item.id, h.item.version, h.rank, h.score) for h in hits], event=event)
            on_render = self._show([h.item for h in hits])
        self.memory._publish(event)
        return Recall(query, hits, on_render=on_render)

    def _show(self, items: list[Item]) -> Callable[[list[str], list[str]], None]:
        """The model is given these versions: outcomes from now on speak for them. Returns what to call
        when they are rendered, since a token budget can keep some of them from the model after all."""
        given = {i.id: i for i in items}
        before = {i: self._shown[i] for i in given if i in self._shown and i not in self._unseen}
        self._labile.update(given)
        self._shown.update(given)
        self._unseen.difference_update(given)

        def rendered(shown: list[str], dropped: list[str]) -> None:
            with self._lock:
                for i in shown:
                    before[i] = given[i]
                    if i in self._unseen or self._shown[i].version < given[i].version:
                        self._shown[i] = given[i]
                    self._unseen.discard(i)
                for i in dropped:
                    if self._shown.get(i) is not given[i]:
                        continue  # a later recall has shown it since
                    if i in before:  # the model still has the version it read earlier
                        self._shown[i] = before[i]
                    else:
                        self._unseen.add(i)

        return rendered

    def refresh(self) -> Recall:
        """The recalled items that have changed since the model last saw them.

        In a long task the prompt still holds the version recalled at the start, while this task's
        own failures, another agent or a person may have replaced it. Call this between steps and,
        if the result isn't empty, add ``render()`` to the prompt. Until then, outcomes keep counting
        for the version the model was shown.
        """
        self._ensure_open()
        with self._lock:
            shown = {i: item for i, item in self._shown.items() if i not in self._unseen}
        current = self.memory.store.get_many(list(shown)) if shown else []
        changed = [i for i in current if i.version != shown[i.id].version and not i.archived]
        hits = [Hit(item, 1.0, rank) for rank, item in enumerate(changed)]
        on_render = None
        if hits:
            event = self.store.make_event("recall", episode_id=self.id, data={
                "query": "refresh", "hits": [{"ref": i.ref, "version": i.version} for i in changed]})
            with self._lock:
                self._ensure_open()
                self.store.add_retrievals(self.id, "refresh", [(i.id, i.version, n, 1.0) for n, i in
                                                               enumerate(changed)], event=event)
                on_render = self._show(changed)
            self.memory._publish(event)
        return Recall("refresh", hits, header="Updated procedures (they replace the versions shown earlier)",
                      on_render=on_render)

    def use(self, ref: str | Item) -> Item:
        """Load one item by key or id (e.g. a named skill). It becomes labile like a recalled item."""
        self._ensure_open()
        item = self.memory.get(ref.id if isinstance(ref, Item) else ref)
        if item.archived:
            raise NotFoundError(f"{item.ref} is archived")
        event = self.store.make_event(
            "recall", episode_id=self.id, item_id=item.id, version=item.version,
            data={"query": f"use:{item.ref}", "hits": [{"ref": item.ref, "version": item.version}]})
        with self._lock:
            self._ensure_open()
            self.store.add_retrievals(self.id, f"use:{item.ref}", [(item.id, item.version, 0, 1.0)], event=event)
            self._show([item])
        self.memory._publish(event)
        return item

    def get(self, ref: str | Item | Hit) -> Item:
        """Current version of a labile item (re-read it after a rewrite to retry with the fix)."""
        item_id = self._item_id(ref)
        with self._lock:
            if item_id in self._labile:
                item = self._labile[item_id]
                self._show([item])
                return item
        return self.memory.get(item_id)

    def _item_id(self, target: str | Item | Hit) -> str:
        if isinstance(target, Hit):
            return target.item.id
        if isinstance(target, Item):
            return target.id
        with self._lock:
            for item in self._labile.values():
                if target in (item.id, item.key):
                    return item.id
        return self.store.resolve(target)

    # ------------------------------------------------------------------ prediction
    def expect(
        self,
        target: str | Item | Hit,
        statement: str = "",
        *,
        check: Any = None,
        clauses: list[str] | tuple[str, ...] | None = None,
        tool: str | None = None,
        author: str = "harness",
        _auto: bool = False,
    ) -> Expectation:
        """Record what acting on a recalled item should produce.

        ``check`` is a :mod:`relock_memory.checks` check (or any ``(result, error)``
        callable). ``clauses`` cites the clause ids the action relies on: with the
        default ``edit_scope="cited"`` only those clauses can be rewritten.
        ``tool`` binds the expectation to a wrapped tool so the tool's real
        outcome resolves it. ``author="agent"`` marks a prediction the model wrote
        (via the toolkit or MCP); its text is withheld from the rewriter unless the
        policy trusts agent reports, so the model cannot smuggle text into memory
        through the prediction it states.
        """
        self._ensure_open()
        item_id = self._item_id(target)
        with self._lock:
            self._ensure_open()
            if item_id not in self._labile:
                raise NotLabileError(
                    f"{target!r} was not recalled in episode {self.id}; call recall() or use() first. "
                    "Only reactivated memories can be reconsolidated."
                )
            item = self._labile[item_id]
            given = target.item if isinstance(target, Hit) else target
            if not (isinstance(given, Item) and given.version == item.version):
                # A fix made during this task reaches the model only when it is read again. Until
                # then the model acts on the version it was shown, and so do its predictions.
                item = self._shown.get(item_id, item)
            cited = tuple(clauses or ())
            known = {c.id for c in item.clauses}
            unknown = [c for c in cited if c not in known]
            if unknown:
                raise ValueError(f"{item.ref} v{item.version} has no clause(s) {unknown}; known: {sorted(known)}")
            exp = Expectation(
                id=new_id("exp"),
                episode_id=self.id,
                item_id=item.id,
                version=item.version,
                statement=(self.memory._redacted(statement)
                           or (f"{tool} succeeds" if tool else f"'{item.title}' works as described")),
                clause_ids=cited,
                tool=tool,
                check=as_check(check),
                auto=_auto,
                author=author,
            )
            event = self.store.make_event(
                "expect", episode_id=self.id, item_id=item.id, version=item.version,
                data={"expectation_id": exp.id, "statement": exp.statement, "clauses": list(cited),
                      "tool": tool, "auto": _auto, "author": author})
            self.store.add_expectation({
                "id": exp.id, "episode_id": self.id, "item_id": item.id, "version": item.version,
                "statement": exp.statement, "clause_ids": cited, "tool": tool,
                "check_spec": self.memory._redacted(getattr(exp.check, "spec", None)), "auto": _auto,
            }, event=event)
            self._expectations[exp.id] = exp
            self._n_expectations += 1
            if tool and not _auto:
                self._explicit.setdefault((item.id, tool), []).append(exp.id)
        self.memory._publish(event)
        return exp

    def observe(
        self,
        expectation: Expectation | str,
        result: Any = _MISSING,
        *,
        error: BaseException | str | None = None,
        signal: Signal | None = None,
        matched: bool | None = None,
        args: Any = _MISSING,
    ) -> Observation:
        """Compare an outcome with its expectation and apply the write gates.

        If no ``signal`` is given the caller is assumed to be trusted harness
        code: an exception becomes ``Signal.tool_error(error)`` (classified as
        transient / programmatic / semantic) and success becomes ``Signal.ok()``.

        ``args`` are the call's arguments, in any form. They tell a retry of the same call (its
        success makes the failure a fluke) from a corrected call (whose success says nothing for
        the stored rule). They are only compared within this episode, and never stored or shown
        to a rewriter.
        """
        return self._decide([self._take(expectation, result, error=error, signal=signal, matched=matched, args=args)])[0]

    def _take(self, expectation: Expectation | str, result: Any = _MISSING, *,
              error: BaseException | str | None = None, signal: Signal | None = None, matched: bool | None = None,
              **call: Any) -> tuple[Observation, str | None]:
        """Record an outcome. The second value is the item that still needs a decision, if any."""
        if signal is None and matched is None and isinstance(error, BaseException) and is_control_flow(error):
            self._ensure_open()
            exp = self._expectation(expectation)
            why = f"{type(error).__name__} is not an outcome; the prediction stays open"
            return Observation(exp.id, False, why, Decision(Verdict.IGNORED, why, exp.item_id, exp.version)), None
        token = CLEAN.set(None if self.memory.redact is None else self.memory._redacted)
        try:
            return self._record(expectation, result, error=error, signal=signal, matched=matched, **call)
        finally:
            CLEAN.reset(token)

    def _record(self, expectation: Expectation | str, result: Any, *, error: BaseException | str | None,
                signal: Signal | None, matched: bool | None, args: Any = _MISSING,
                _call: Callable[[], Call | None] | None = None) -> tuple[Observation, str | None]:
        if _call is None and args is not _MISSING:
            _call = functools.partial(call_key, args)
        self._ensure_open()
        with self._lock:
            # Re-checked under the lock close() takes: a close that lands between the check
            # above and here must win, or a rewrite could commit after the episode re-locked.
            self._ensure_open()
            exp = self._expectation(expectation)

            exc = error if isinstance(error, BaseException) else None
            # A failure the caller states explicitly is never overridden by the expectation's
            # check: succeeds() would otherwise see "no exception" and call it a success.
            explicit_failure = signal is not None and signal.passed is False
            value = None if result is _MISSING else result
            returned = None
            if signal is None and error is None and matched is None and (exp.check is None or exp.check is _UNJUDGED):
                returned = returned_error(value)
                if returned is not None:
                    returned = (truncate(self.memory._redacted(returned[0]), 400), returned[1])
                    if returned[1]:
                        error = f"tool returned an error: {returned[0]}"
            if signal is None:
                signal = Signal.tool_error(error) if error is not None else Signal.ok()
            signal = self.memory._redacted_signal(signal)
            if len(signal.message) > MAX_TEXT or len(signal.correction or "") > MAX_TEXT:
                signal = signal.with_(message=truncate(signal.message, MAX_TEXT),
                                      correction=truncate(signal.correction, MAX_TEXT) if signal.correction else None)
            # What a check sees as the error: the exception, or one standing in for an error message.
            failure = exc if exc is not None else (RuntimeError(str(error)) if error is not None else None)

            if matched is not None:
                is_match, reason = bool(matched), "reported by caller"
            elif exp.check is not None and (signal.passed is None or (
                    signal.source is Source.TOOL and not explicit_failure
                    and signal.error_class is not ErrorClass.TRANSIENT)):
                # The tool's own outcome, judged by the expectation's check (fails() expects a raise).
                is_match, reason = _run_check(exp, value, failure)
                if failure is not None and not is_match:
                    reason = signal.message or reason
            elif signal.passed is not None:
                is_match = bool(signal.passed)
                reason = signal.message or ("passed" if is_match else "failed")
            else:
                is_match, reason = failure is None, ("completed" if failure is None else str(error))

            reason = truncate(self.memory._redacted(str(reason)), MAX_TEXT)
            err_text = f"{type(exc).__name__}: {exc}" if exc is not None else (str(error) if error else None)
            # Cut long results before the redaction (it may be slow) but well after what is stored.
            stored = self.memory._redacted(short_repr(value, 2000)) if result is not _MISSING else None
            outcome = {"result": truncate(stored, 400) if stored is not None else None,
                       "error": truncate(self.memory._redacted(err_text), MAX_TEXT) if err_text else None}
            self._ensure_open()
            if is_match:
                if returned is not None:
                    self.memory._note_returned_error(exp.tool or "", returned[0])
                    return self._ignore_success(exp, signal, reason, outcome, "the tool returned what looks like an "
                                                "error; not counted either way (say which with check=)"), None
                return self._on_confirm(exp, signal, reason, outcome, _call), None
            error_id, decision = self._on_error(exp, signal, reason, outcome, exc, _call)
        if decision is None:
            open_ = Decision(Verdict.PENDING, "", exp.item_id, exp.version)
            return Observation(exp.id, False, reason, open_, error_id), exp.item_id
        return Observation(exp.id, False, reason, decision, error_id), None

    def _decide(self, taken: list[tuple[Observation, str | None]], *, quiet: bool = False) -> list[Observation]:
        """Make the decisions that the failures of one tool call leave open.

        All of them are recorded by now, so that a fix of the item at fault settles the call for the
        others too. No lock is held: writing a fix can mean waiting for a model. One call waits for no
        more than one time limit, however many items it concerns.
        """
        out = []
        limit = getattr(self.memory.rewriter, "timeout", None)
        started: float | None = None
        left: float | None = None  # of the limit, once the first item has used some of it
        down = False
        for obs, item_id in taken:
            if item_id is not None:
                if started is None:
                    started = time.monotonic()
                elif isinstance(limit, (int, float)):
                    left = limit - (time.monotonic() - started)
                    down = down or left < limit / 10  # not worth asking a model for
                try:
                    decision = self._postpone(item_id) if down else self._reconsolidate(item_id, left)
                    obs = replace(obs, decision=decision)
                    down = down or (decision.verdict is Verdict.DECLINED and (
                        LLM_CALL_FAILED in decision.reason or decision.reason.startswith(_RAISED)))
                except Exception:
                    if not quiet:
                        raise
                    self.memory._log_failure("relock failed to act on a tool outcome")
            out.append(obs)
        return out

    def _postpone(self, item_id: str) -> Decision:
        """Leave the evidence for the next failure: this call has waited for the rewriter long enough."""
        version = self._labile[item_id].version
        evidence, required = self._evidence_level(item_id, version)
        why = "the rewriter had no time left for this item, or could not be reached; the evidence waits"
        if evidence + 1e-9 >= required:
            self.memory._emit("rewrite_deferred", episode_id=self.id, item_id=item_id, version=version,
                              data={"reason": why, "evidence": round(evidence, 4), "required": round(required, 4)})
        return Decision(Verdict.PENDING, why, item_id, version, None, evidence, required)

    def _record_outcome(self, exp: Expectation, signal: Signal, outcome: dict[str, Any],
                        kind: str, data: dict[str, Any], *, error: dict[str, Any] | None = None,
                        cancel: list[str] | None = None, restore: list[str] | None = None) -> list[str]:
        """Only retire the prediction and notify hooks once its outcome has committed."""
        event = self.store.make_event(kind, episode_id=self.id, item_id=exp.item_id, version=exp.version, data=data)
        self.store.resolve_expectation(exp.id, matched=error is None, outcome=outcome, signal=signal.to_dict(),
                                       event=event, error=error, cancel=cancel or (), restore=restore or ())
        self._expectations.pop(exp.id, None)
        self._siblings.pop(exp.id, None)
        if exp.tool and not exp.auto:
            open_ids = self._explicit.get((exp.item_id, exp.tool), [])
            if exp.id in open_ids:
                open_ids.remove(exp.id)
            if not open_ids:
                self._explicit.pop((exp.item_id, exp.tool), None)
        cancelled = list(event["data"].get("cancelled", ()))
        self.memory._publish(event)
        return cancelled

    def _expectation(self, expectation: Expectation | str) -> Expectation:
        exp_id = expectation.id if isinstance(expectation, Expectation) else expectation
        exp = self._expectations.get(exp_id)  # open expectations only
        if exp is None:
            try:
                stored = self.store.get_expectation(exp_id)
            except NotFoundError:
                stored = None
            if stored is not None and stored["episode_id"] == self.id:
                raise RelockError(f"expectation {exp_id} was already observed")
            raise NotFoundError(f"expectation {exp_id!r} does not belong to episode {self.id}")
        return exp

    def _ignore_success(self, exp: Expectation, signal: Signal, reason: str, outcome: dict[str, Any],
                        why: str, flukes: list[str] | None = None) -> Observation:
        self._record_outcome(exp, signal, outcome, "confirm_ignored",
                             {"expectation_id": exp.id, "source": signal.source.value, "reason": why,
                              **({"cancelled": flukes} if flukes else {})})
        if flukes:
            self.store.set_error_status(flukes, "cancelled", "the same call worked later in the task",
                                        only_from="pending")
        return Observation(exp.id, True, reason, Decision(Verdict.IGNORED, why, exp.item_id, exp.version))

    def _on_confirm(self, exp: Expectation, signal: Signal, reason: str, outcome: dict[str, Any],
                    call: Callable[[], Call | None] | None) -> Observation:
        if not self.policy.trusts_confirmation(signal):
            return self._ignore_success(exp, signal, reason, outcome, "confirmation from untrusted source "
                                        f"'{signal.source.value}' does not change confidence")
        if self._superseded(exp):
            return self._ignore_success(exp, signal, reason, outcome, f"the model was shown v{exp.version}, which "
                                        "has been replaced since; not counted for either version")
        rows = self.store.recent_pending(exp.item_id, exp.version, EVIDENCE_PAGE)
        own = [e for e in rows if e["episode_id"] == self.id]
        if len(rows) == EVIDENCE_PAGE:  # other episodes' newer errors can push this one's off the page
            own = self.store.recent_pending(exp.item_id, exp.version, EVIDENCE_PAGE, episode_id=self.id)
        channel = _channel(exp.tool, signal.data)
        retried, fixed, changed = self._judge_success(
            [e for e in eligible_evidence(own[::-1], self.policy, for_confirmation=True) if _heard_on(e, channel)], call)
        if changed:
            # This task already failed here, and it now works because the agent changed the call.
            # Counting that for the stored procedure would cancel the evidence and raise the
            # threshold, so a rule that every task has to work around would never be corrected.
            # If the changed call itself failed at first, that was a fluke.
            return self._ignore_success(exp, signal, reason, outcome, "success after a corrected failure in this "
                                        f"episode ({fixed[-1]}); not counted as a confirmation", retried)
        cancel = list(retried)
        if not fixed:
            own_ids = {e["id"] for e in own}
            pending = [e for e in eligible_evidence(rows[::-1], self.policy, for_confirmation=True)
                       if e["id"] not in cancel]
            others = self._cancellation_candidates(channel, pending)
            foreign = [i for i in others if i not in own_ids]
            if foreign:
                self._damped.setdefault((exp.item_id, exp.version, channel), []).extend(foreign)
            cancel += others
        cancelled = self._record_outcome(exp, signal, outcome, "confirm", {"expectation_id": exp.id}, cancel=cancel)
        d = Decision(Verdict.CONFIRMED, "prediction held" + (f"; cancelled {len(cancelled)} pending error(s)"
                     if cancelled else ""), exp.item_id, exp.version)
        return Observation(exp.id, True, reason, d)

    def _judge_success(self, own: list[dict[str, Any]], call: Callable[[], Call | None] | None,
                       ) -> tuple[list[str], list[str], bool]:
        """What a success says about this task's own earlier failures of the same tool.

        Returns the ids of those it shows to be flukes (the very same call works now), and of
        those the agent got past by changing the call. A failure that is in neither list may be
        either, and is damped like any other task's. The third value says whether the call that
        works is a changed one: the one that failed first is taken to be what the rule led to.
        """
        retried: list[str] = []
        fixed: list[str] = []
        # Worked out only for the few successes that follow a failure.
        now = call() if own and call is not None else None
        for e in own:
            same = same_call(self._failed_calls.get(e["id"]), now)
            if same:
                retried.append(e["id"])
            elif (same is False or evidence_for_rewriter(e, self.policy).correction
                  # A definite error fails the same way every time, so the call must have changed.
                  or e["error_class"] in (ErrorClass.PROGRAMMATIC.value, ErrorClass.SEMANTIC.value)):
                fixed.append(e["id"])
        changed = bool(fixed) and next(e["id"] for e in own if e["id"] in (*retried, *fixed)) in fixed
        return retried, fixed, changed

    def _superseded(self, exp: Expectation) -> bool:
        """Whether this episode already knows a newer version than the one the prediction was for."""
        item = self._labile.get(exp.item_id)
        return item is not None and item.version != exp.version

    def _cancellation_candidates(self, channel: tuple[str, str | None], pending: list[dict[str, Any]]) -> list[str]:
        """Flake damping: a confirmed prediction cancels earlier pending errors of the same tool."""
        budget = self.policy.confirmation_cancels
        if budget <= 0:
            return []
        chosen: list[str] = []
        for e in pending:
            if e["authoritative"] or not _heard_on(e, channel) or e["weight"] > budget + 1e-9:
                continue
            chosen.append(e["id"])
            budget -= e["weight"]
            if budget <= 1e-9:
                break
        return chosen

    def _on_error(self, exp: Expectation, signal: Signal, reason: str, outcome: dict[str, Any],
                  exc: BaseException | None, call: Callable[[], Call | None] | None,
                  ) -> tuple[str, Decision | None]:
        """Record a failure. No decision means :meth:`_reconsolidate` has to make it."""
        if signal.error_class is None:
            # A value that failed its check: wrong, unless it reports a timeout or the like.
            cls = (classify_exception(exc) if exc is not None else
                   ErrorClass.TRANSIENT if classify_message(reason) is ErrorClass.TRANSIENT else ErrorClass.SEMANTIC)
            signal = signal.with_(passed=False, error_class=cls)
        if (signal.source is Source.VERIFIER and signal.correction and exp.author == "agent"
                and "correction_by" not in signal.data):
            # Distinguish a harness-supplied fix from old MCP rows without provenance.
            signal = signal.with_(data={**signal.data, "correction_by": "verifier"})
        adm = self.policy.admit(signal)
        error_id = new_id("err")
        diff = {
            "expected": exp.statement,
            "expected_by": exp.author,
            "require_review": self.policy.require_review,
            "check": self.memory._redacted(getattr(exp.check, "spec", None)),
            "observed": reason,
            "outcome": outcome,
            "clause_ids": list(exp.clause_ids),
            "tool": exp.tool,
            "signal": signal.to_dict(),
        }
        shared = [{"item": s.item_id, "expectation": s.id} for s in self._siblings.get(exp.id, ()) if s.id != exp.id]
        if shared:
            diff["shared"] = shared
        superseded = self._superseded(exp)
        error = {
            "id": error_id, "expectation_id": exp.id, "episode_id": self.id, "item_id": exp.item_id,
            "version": exp.version, "source": signal.source.value,
            "error_class": (signal.error_class or ErrorClass.UNKNOWN).value, "weight": adm.weight,
            "authoritative": adm.authoritative, "diff": diff,
            "status": "blocked" if not adm.counts else "stale" if superseded else "pending", "reason": adm.reason,
        }
        if not adm.counts:
            d = Decision(Verdict.BLOCKED, adm.reason, exp.item_id, exp.version)
            self._record_outcome(exp, signal, outcome, "blocked",
                                 {"error_id": error_id, "reason": adm.reason, "source": signal.source.value}, error=error)
            return error_id, d

        self._failed_calls[error_id] = call() if call is not None else None
        # This task's earlier successes had cancelled other tasks' failures as flukes. Now that the
        # tool fails here too, they weren't: a tool that serves many purposes works most of the time.
        restore = [] if superseded else self._damped.pop(
            (exp.item_id, exp.version, _channel(exp.tool, signal.data)), [])
        self._record_outcome(exp, signal, outcome, "prediction_error",
                             {"error_id": error_id, "weight": adm.weight, "source": signal.source.value,
                              "error_class": error["error_class"], "observed": reason,
                              **({"restored": restore} if restore else {})}, error=error, restore=restore)
        self._ensure_open()  # an event hook may have closed this episode
        recalled = self._labile[exp.item_id]
        if recalled.version != exp.version:
            # A later use()/recall() or an earlier fix already moved this episode on.
            why = f"prediction was for v{exp.version}, now recalled at v{recalled.version}; evidence is stale"
            self.memory._emit("conflict", episode_id=self.id, item_id=exp.item_id, version=exp.version,
                              data={"current_version": recalled.version, "reason": why})
            return error_id, Decision(Verdict.CONFLICT, why, exp.item_id, exp.version)
        if self.policy.rewrite_on == "observe" or adm.authoritative:
            return error_id, None
        ev, req = self._evidence_level(exp.item_id, exp.version)
        return error_id, Decision(Verdict.PENDING, "deferred to episode close", exp.item_id, exp.version, None, ev, req)

    # ------------------------------------------------------------------ reconsolidation
    def _evidence_level(self, item_id: str, version: int) -> tuple[float, float]:
        required = self.policy.required_evidence(self.memory.get(item_id, version).confirmations)
        return sum(e["weight"] for e in self._pending_evidence(item_id, version, required)), required

    def _pending_evidence(self, item_id: str, version: int, required: float) -> list[dict[str, Any]]:
        """Evidence this policy admits, oldest first: the newest errors, as many as reach ``required``
        (in whole pages), and every authoritative correction. A commit retires the rest as stale."""
        found = {e["id"]: e for e in eligible_evidence(
            self.store.authoritative_pending(item_id, version), self.policy)}
        page: list[dict[str, Any]] = []
        while True:
            page = self.store.recent_pending(item_id, version, EVIDENCE_PAGE, before=page[-1] if page else None)
            found.update((e["id"], e) for e in eligible_evidence(page, self.policy))
            if len(page) < EVIDENCE_PAGE or sum(e["weight"] for e in found.values()) >= required:
                return sorted(found.values(), key=lambda e: (e["created_at"], e["id"]))

    def _recently_declined(self, item: Item, pending: list[dict[str, Any]], evidence: float,
                           corrections: list[str]) -> str | None:
        """Why the rewriter should not be asked yet, if it has just declined much the same evidence.

        Otherwise each failure past the threshold would be another model call (or another
        timeout, when the endpoint is down) for the same answer.
        """
        if any(e["authoritative"] for e in pending):
            return None
        now = datetime.now(timezone.utc)
        last = self.store.last_decline(item.id, item.version, since=_iso(now, RETRY_DECLINED_S))
        data = last["data"] if last else {}
        if last is None or data.get("rewriter") != _rewriter_name(self.memory.rewriter) or "weight" not in data:
            return None
        if data.get("unreachable") and last["at"] < _iso(now, RETRY_UNREACHABLE_S):
            return None
        if evidence + 1e-9 >= 2 * data["weight"] or set(corrections) - set(data.get("corrections") or ()):
            return None
        return (f"the rewriter declined this evidence at {last['at'][:19]}; it is asked again after a new "
                f"correction, at evidence {2 * data['weight']:.2f}, or in a while")

    def _reconsolidate(self, item_id: str, time_left: float | None = None) -> Decision:
        """Decide whether the evidence justifies a rewrite, and make it, in ``time_left`` seconds.

        The episode's lock is held to decide and to commit, never while the rewriter works: a model
        can take a minute, and other tool calls of this episode must not wait for it.
        """
        with self._lock:
            plan = self._plan_rewrite(item_id)
        if isinstance(plan, Decision):
            return plan
        if time_left is not None:
            plan = replace(plan, request=replace(plan.request, time_left=time_left))
        claim = (item_id, plan.base["version"])
        # One fix at a time per version in this process: when an API changes, every agent fails at
        # once, and each would ask the model the same question. A person's correction never waits.
        if not plan.authoritative and not self.memory._claim_rewrite(claim):
            return Decision(Verdict.PENDING, "another call is already writing a fix for this version", **plan.base)
        try:
            return self._write_rewrite(plan)
        finally:
            if not plan.authoritative:
                self.memory._release_rewrite(claim)

    def _plan_rewrite(self, item_id: str) -> Decision | _Plan:
        recalled = self._labile.get(item_id)
        if recalled is None:
            return Decision(Verdict.BLOCKED, "item is not labile in this episode", item_id)
        current = self.memory.get(item_id)
        if current.archived or current.version != recalled.version:
            why = ("item was archived after recall" if current.archived else
                   f"item moved to v{current.version} after it was recalled (v{recalled.version}); evidence is stale")
            self.memory._emit("conflict", episode_id=self.id, item_id=item_id, version=recalled.version,
                              data={"current_version": current.version, "reason": why})
            return Decision(Verdict.CONFLICT, why, item_id, recalled.version)
        required = self.policy.required_evidence(current.confirmations)
        pending = self._pending_evidence(item_id, current.version, required)
        evidence = sum(e["weight"] for e in pending)
        authoritative = any(e["authoritative"] for e in pending)
        base = {"item_id": item_id, "version": current.version, "evidence": evidence, "required": required}
        queued = self.store.open_review(item_id, current.version)
        if queued:
            return Decision(Verdict.REVIEW, "existing proposal awaits review; later evidence is separate",
                            review_id=queued, **base)
        if not pending:
            return Decision(Verdict.PENDING, "no pending evidence", **base)
        if not authoritative and evidence + 1e-9 < required:
            return Decision(Verdict.PENDING, f"evidence {evidence:.2f} < required {required:.2f}", **base)
        if self._budget_spent(item_id, authoritative):
            why = (f"rewrite budget for this item in this episode is spent "
                   f"({self.policy.max_rewrites_per_item_per_episode}); the evidence waits for a later episode")
            self.memory._emit("rewrite_deferred", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"reason": why, "evidence": round(evidence, 4), "required": round(required, 4)})
            return Decision(Verdict.PENDING, why, **base)
        ids = tuple(e["id"] for e in pending)
        shown = tuple(evidence_for_rewriter(e, self.policy) for e in pending)
        corrections = sorted({_digest(e.correction) for e in shown if e.correction})
        wait = self._recently_declined(current, pending, evidence, corrections)
        if wait:
            self.memory._emit("rewrite_deferred", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"reason": wait, "evidence": round(evidence, 4), "required": round(required, 4)})
            return Decision(Verdict.DECLINED, wait, **base)

        editable: frozenset[str] | None = None
        if self.policy.edit_scope == "cited":
            # Citations narrow the edit only when a trusted author made them: an untrusted agent
            # could otherwise point a genuine failure's fix at a clause it wants gone.
            cited = {c for e in pending for c in _trusted_citations(e, self.policy)}
            editable = frozenset(cited) if cited else None
        # When every failure was attributed to other items as well, the fault may be theirs.
        others: tuple[Item, ...] = ()
        siblings = [e["diff"].get("shared") or [] for e in pending]
        shared_with = [i for i in dict.fromkeys(s["item"] for group in siblings for s in group) if i != item_id]
        known = {i.id: i for i in self.store.get_many(shared_with)} if shared_with else {}
        trusts_agent = Source.AGENT in self.policy.trusted_sources
        if editable is None and not authoritative and all(siblings):
            # What an agent wrote must not word, or draw to itself, the fix of a rule that a person wrote.
            others = tuple(i for i in known.values() if not i.archived
                           and (trusts_agent or _by_agent(current) or not _by_agent(i)))
        # Nor does fixing an agent's own item settle the failures of the others.
        settles = {i.id for i in known.values() if trusts_agent or not _by_agent(current) or _by_agent(i)}
        if authoritative or not all(siblings):
            settles = set()  # this evidence is about this item: it explains nothing about the others
        request = RewriteRequest(
            others=others,
            item=current,
            evidence=_for_prompt(shown),
            editable=editable,
            task=trusted_task(self.task, self.meta, self.policy),
            max_ops=self.policy.max_ops,
            max_clause_chars=self.policy.max_clause_chars,
        )
        return _Plan(request=request, pending=pending, authoritative=authoritative, base=base,
                     explained=tuple(s["expectation"] for group in siblings for s in group if s["item"] in settles),
                     # Stored with a refusal, for _recently_declined.
                     asked={"evidence": list(ids), "weight": evidence, "corrections": corrections,
                            "rewriter": _rewriter_name(self.memory.rewriter)})

    def _write_rewrite(self, plan: _Plan) -> Decision:
        rewriter = self.memory.rewriter
        request, pending, base, asked = plan.request, plan.pending, plan.base, plan.asked
        current, editable, item_id = request.item, request.editable, request.item.id
        try:
            proposal = rewriter.propose(request)
        except Exception as e:  # never let a rewriter crash the agent
            said = truncate(self.memory._redacted(f"{type(e).__name__}: {e}"), MAX_TEXT)
            self.memory._log_failure("relock rewriter %s raised on item %s v%d (episode %s); the item is unchanged",
                                     _rewriter_name(rewriter), item_id, current.version, self.id, level=logging.WARNING)
            self._drop_authoritative(pending, f"the rewriter raised {type(e).__name__}")
            self.memory._emit("rewriter_error", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"error": said, "unreachable": True, **asked})
            return Decision(Verdict.DECLINED, f"{_RAISED} {said}", **base)
        if proposal is None or not proposal.ops:
            failure = self.memory._redacted(getattr(rewriter, "last_error", None))
            judged = None if failure else self.memory._redacted(getattr(rewriter, "last_reason", None))
            why = "rewriter proposed no change" + (f" ({failure})" if failure else f": {judged}" if judged else "")
            self._drop_authoritative(pending, why)
            self.memory._emit("declined", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"reason": why, "unreachable": str(failure).startswith(LLM_CALL_FAILED),
                                    **({"judged": judged} if judged else {}), **asked})
            self.memory._note_stuck(current, len(pending), rewriter, bool(asked["corrections"]))
            return Decision(Verdict.DECLINED, why, **base)
        try:
            validate(current.clauses, proposal.ops, editable=set(editable) if editable is not None else None,
                     max_ops=self.policy.max_ops, max_clause_chars=self.policy.max_clause_chars)
        except DeltaError as e:
            self._drop_authoritative(pending, f"the rewriter's edit was invalid: {e}")
            self.memory._emit("invalid_edit", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"error": str(e), "ops": [o.to_dict() for o in proposal.ops], **asked})
            return Decision(Verdict.INVALID_EDIT, str(e), **base)

        with self._lock:
            return self._commit_plan(plan, proposal)

    def _commit_plan(self, plan: _Plan, proposal: Proposal) -> Decision:
        base, item_id, current, editable = plan.base, plan.request.item.id, plan.request.item, plan.request.editable
        why = None  # what may have changed while the rewriter was working; the evidence is kept
        if self.closed:
            why = "the episode re-locked before the fix was ready; the evidence waits for a later episode"
        elif self._labile[item_id].version != current.version:
            # Another call of this task fixed the item while this fix was being written. Say so, rather
            # than call the budget spent: a person's correction is then applied to the new version.
            moved = f"item moved to v{self._labile[item_id].version} while this fix was written; evidence is stale"
            self.memory._emit("conflict", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"current_version": self._labile[item_id].version, "reason": moved})
            return Decision(Verdict.CONFLICT, moved, **base)
        elif self._budget_spent(item_id, plan.authoritative):
            why = (f"rewrite budget for this item in this episode is spent "
                   f"({self.policy.max_rewrites_per_item_per_episode}); the evidence waits for a later episode")
        if why:
            self.memory._emit("rewrite_deferred", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"reason": why, "evidence": round(base["evidence"], 4),
                                    "required": round(base["required"], 4)})
            return Decision(Verdict.PENDING, why, **base)
        new_clauses, seq = apply(current.clauses, proposal.ops, current.clause_seq)
        data = {"delta": [o.to_dict() for o in proposal.ops], "changes": clause_diff(current.clauses, new_clauses),
                "evidence": plan.asked["evidence"], "author": proposal.author, "rationale": proposal.rationale,
                "prior": list(self.policy.new_version_prior),
                # What the prompt said besides the item and its evidence, to rebuild it for an export.
                **({"others": [[o.id, o.version] for o in plan.request.others]} if plan.request.others else {}),
                **({"explained": list(plan.explained)} if plan.explained else {})}
        try:
            if self.policy.require_review:
                event = self.store.make_event("review_requested", episode_id=self.id, item_id=item_id,
                                              version=current.version, data={
                    **data, "ref": current.ref, "editable": sorted(editable) if editable else None,
                    "max_ops": self.policy.max_ops, "max_clause_chars": self.policy.max_clause_chars,
                    "weight": base["evidence"], "required": base["required"], "authoritative": plan.authoritative})
                self.store.request_review(event)
                self.memory._publish(event)
                return Decision(Verdict.REVIEW, "awaiting operator review", review_id=event["id"], **base)
            new, event = self.memory._commit_rewrite(current, new_clauses, seq, self.id, data)
        except ConflictError as e:
            self.memory._emit("conflict", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"reason": str(e)})
            return Decision(Verdict.CONFLICT, str(e), **base)
        self._labile[item_id] = new  # but not _shown: the model has yet to read it
        self._rewrites[item_id] += 1
        self.memory._publish(event)
        return Decision(Verdict.REWRITTEN, f"v{current.version} -> v{new.version} ({proposal.author})",
                        item_id, current.version, new.version, base["evidence"], base["required"], new.delta)

    def _budget_spent(self, item_id: str, authoritative: bool) -> bool:
        """The budget keeps automatic fixes from going back and forth. A person who corrects the agent
        twice in one task is not held to it, except that a budget of 0 allows no rewrite at all."""
        budget = self.policy.max_rewrites_per_item_per_episode
        return budget == 0 or (not authoritative and self._rewrites[item_id] >= budget)

    def _drop_authoritative(self, pending: list[dict[str, Any]], why: str) -> None:
        """An authenticated correction the rewriter could not apply is closed, not left pending:
        otherwise every later failure of the item would skip the evidence threshold with it."""
        ids = [e["id"] for e in pending if e["authoritative"]]
        if ids:
            self.store.set_error_status(ids, "cancelled", truncate(f"not applied: {why}", MAX_TEXT),
                                        only_from="pending")

    @staticmethod
    def _to_evidence(e: dict[str, Any], policy: WritePolicy | None = None) -> Evidence:
        return evidence_for_rewriter(e, policy or WritePolicy())

    # ------------------------------------------------------------------ conveniences
    def correct(self, target: str | Item | Hit, correction: str, *, principal: str | None = None,
                authenticated: bool = False, clauses: list[str] | None = None) -> Observation:
        """Apply a human correction to a recalled item.

        Pass ``authenticated=True`` once your application has verified the user; the
        default policy then treats the correction as authoritative. In review mode
        it still needs approval. Without authentication the default policy blocks it.

        If another agent rewrote the item meanwhile, the correction is applied to its current
        version instead of being lost.
        """
        signal = Signal.user(correction, principal=principal, authenticated=authenticated)
        item_id = self._item_id(target)
        for attempt in range(1, _CORRECT_ATTEMPTS + 1):
            with self._lock:  # a person corrects the rule itself, not the version a prompt still shows
                exp = self.expect(self._labile.get(item_id, target), "behaviour matches the user's instructions",
                                  clauses=clauses)
            obs = self.observe(exp, signal=signal)
            if obs.verdict is not Verdict.CONFLICT or attempt == _CORRECT_ATTEMPTS:
                return obs
            current = self.memory.get(item_id)
            known = {c.id for c in current.clauses}
            if current.archived or not known.issuperset(clauses or ()):
                return obs  # what it was about is gone: the caller has to look again
            with self._lock:  # it may be corrected at its new version, which the model hasn't read
                seen = self._shown.get(item_id)
                self.use(item_id)
                if seen is not None:
                    self._shown[item_id] = seen
        raise AssertionError("unreachable")  # pragma: no cover

    def check(self, target: str | Item | Hit, passed: bool, message: str = "", *,
              correction: str | None = None, clauses: list[str] | None = None,
              statement: str = "", verifier: str | None = None) -> Observation:
        """Shorthand for a verifier verdict on a recalled item: expect + observe in one call."""
        exp = self.expect(target, statement or "verifier passes", clauses=clauses)
        return self.observe(exp, signal=Signal.verifier(passed, message, correction=correction, name=verifier))

    def tool_result(self, tool: str, result: Any = None, *, error: BaseException | str | None = None,
                    signal: Signal | None = None, items: list[str] | tuple[str, ...] | None = None,
                    args: Any = _MISSING, check: Any = None) -> list[Observation]:
        """Report a tool call's real outcome, exactly as ``@mem.wrap`` would, for tools you can't wrap.

        It resolves the open expectations bound to ``tool``. Without any, it creates an automatic
        ``succeeds()`` expectation for each recalled item that lists the tool, or for ``items``.
        Report a failure with ``error`` (an exception or message) or a ready-made ``signal``.
        Returns one observation per resolved expectation, or none if no recalled item governs
        the tool.

        Pass the call's ``args`` too, in any form. With them relock can tell a failure that went
        away by itself from one the agent worked around by changing the call. They are compared
        within the episode and never stored. ``check`` judges ``result`` as ``mem.wrap(check=...)`` does.
        """
        refs = [items] if isinstance(items, str) else (list(items) if items else None)
        with self._lock:
            self._ensure_open()
            # Reserved, so that a concurrent report of the same tool never resolves the same prediction.
            exps = self._bind_tool(tool, refs, warn_unrecalled=True, check=check)
        kwargs: dict[str, Any] = {} if args is _MISSING else {"args": args}
        if signal is not None:
            kwargs["signal"] = signal
        elif error is not None:
            kwargs["error"] = error
        if result is not None or not (signal is not None or error is not None):
            kwargs["result"] = result
        try:
            return self._decide([self._take(e, **kwargs) for e in exps])
        finally:
            self._release_bindings(exps)

    # Asyncio versions of the calls that may wait for a database, an embedding or a model. They run
    # in relock's own threads, so the event loop keeps serving other tasks meanwhile.
    async def arecall(self, query: str, k: int = 3, *, kinds: list[str] | None = None,
                      tags: list[str] | None = None) -> Recall:
        """:meth:`recall` for async code."""
        return await self.memory._in_thread(self.recall, query, k, kinds=kinds, tags=tags)

    async def arefresh(self) -> Recall:
        """:meth:`refresh` for async code."""
        return await self.memory._in_thread(self.refresh)

    async def aobserve(self, *args: Any, **kwargs: Any) -> Observation:
        """:meth:`observe` for async code."""
        return await self.memory._in_waiting_thread(self.observe, *args, **kwargs)

    async def atool_result(self, *args: Any, **kwargs: Any) -> list[Observation]:
        """:meth:`tool_result` for async code."""
        return await self.memory._in_waiting_thread(self.tool_result, *args, **kwargs)

    async def acorrect(self, *args: Any, **kwargs: Any) -> Observation:
        """:meth:`correct` for async code."""
        return await self.memory._in_waiting_thread(self.correct, *args, **kwargs)

    async def aclose(self) -> dict[str, Any]:
        """:meth:`close` for async code; ``async with`` calls it."""
        return await self.memory._in_waiting_thread(self.close)

    def _bind_tool(self, tool: str, refs: list[str] | None, *, warn_unrecalled: bool = False,
                   reserve: bool = True, check: Any = None) -> list[Expectation]:
        """Expectations a tool call should resolve: for each target item, its oldest open explicit
        expectation bound to ``tool``, else a new automatic ``succeeds()`` one.

        Targets are the recalled items in ``refs``, or else every recalled item that lists the
        tool, or holds an explicit expectation bound to it, or (with ``attribute_undeclared``)
        lists no tools at all. An item that a token budget kept out of the prompt can't have led to
        the call, so it isn't one.
        """
        if self.closed:
            return []
        with self._lock:
            if refs:
                ids = [self._item_id(r) for r in refs]
                missing = [r for r, i in zip(refs, ids) if i not in self._labile]
                if missing and warn_unrecalled:
                    log.warning("relock: tool_result(%r, items=%r): %s not recalled in episode %s, so the "
                                "outcome is not recorded for them. Recall or use() an item first.",
                                tool, refs, ", ".join(map(repr, missing)), self.id)
                targets = [self._labile[i] for i in dict.fromkeys(ids) if i in self._labile]
            else:
                undeclared = self.policy.attribute_undeclared
                targets = [i for i in self._labile.values() if (i.id, tool) in self._explicit or (
                    i.id not in self._unseen and (tool in i.tools or (undeclared and not i.tools)))]
            out: list[Expectation] = []
            for item in targets:
                open_ids = self._explicit.get((item.id, tool), ())
                available = next((eid for eid in open_ids if eid not in self._in_flight), None)
                if available:
                    # A stated prediction says what will happen in words. The tool's own check judges it.
                    out.append(self._judge_by([self._expectations[available]], check)[0])
                elif refs or tool in item.tools or (self.policy.attribute_undeclared and not item.tools):
                    out.append(self.expect(self._shown.get(item.id, item), f"{tool} succeeds",
                                           check=check or _UNJUDGED, tool=tool, _auto=True))
            if len(out) > 1:
                self._siblings.update((exp.id, out) for exp in out)
            if reserve:
                self._in_flight.update(exp.id for exp in out if not exp.auto)
            return out

    def _judge_by(self, exps: list[Expectation], check: Any) -> list[Expectation]:
        """These predictions, judged by ``check`` unless they came with a check of their own."""
        check = as_check(check)
        if check is None:
            return exps
        with self._lock:
            for e in exps:
                if e.id in self._expectations and (e.check is None or e.check is _UNJUDGED):
                    self._expectations[e.id] = replace(e, check=check)
            return [self._expectations.get(e.id, e) for e in exps]

    def _claimed(self, tool: str, given: Callable[[], dict[str, Any]]) -> tuple[bool, Claim | None]:
        """Whether the running call of ``tool``, with the arguments ``given()``, is one that a framework
        callback records, and which one, as far as that can be told."""
        with self._lock:
            claims = list(self._claims.get(tool, ()))
        if not claims:
            return False, None
        own = CLAIM.get()  # not set when the framework ran the callback in a context of its own
        here = [c is own or c.here() for c in claims]
        if True in here:
            return True, claims[here.index(True)]
        if len(claims) == 1 and not claims[0].certain:
            return True, claims[0]
        # Go by the arguments. Another of the calls may have been refused before it got here, and its
        # failure is the callback's to record.
        args = given()
        claim = next((c for c in claims if not c.taken and _same_arguments(c.args, args)), None)
        # Outside every run of the framework, this is a direct call beside them. Inside another run, it
        # may be a step of the tool itself: better to miss a direct call than to count a failure twice.
        direct = all(h is None and c.certain for c, h in zip(claims, here))
        return claim is not None or not direct, claim

    def _take_over(self, claim: Claim) -> list[Expectation]:
        """What the framework's callback bound for this call. The caller records the outcome instead."""
        with self._lock:
            if claim.taken:
                return []
            claim.taken = True
            return claim.expectations

    def _rebind(self, exps: list[Expectation]) -> list[Expectation]:
        """Reserve these predictions again for work that starts only now, as far as they are still free."""
        with self._lock:
            still = [self._expectations[e.id] for e in exps if e.id in self._expectations
                     and e.id not in self._in_flight]
            self._in_flight.update(e.id for e in still if not e.auto)
            return still

    def _release_bindings(self, exps: list[Expectation]) -> None:
        # Without the lock: a cancelled task calls this on the event loop, while another thread may hold
        # the lock for as long as a model takes. Removing ids from a set is one step anyway.
        self._in_flight.difference_update([exp.id for exp in exps])

    # A framework callback that records a tool's outcome itself (LangChain's handler) claims the
    # tool for the duration of the call, so a @mem.wrap inside the same tool doesn't record it again.
    def _claim_tool(self, claim: Claim) -> None:
        with self._lock:
            self._claims.setdefault(claim.tool, []).append(claim)

    def _release_tool(self, claim: Claim) -> bool:
        """The call has ended. Returns whether the wrapped tool took it over, and so has recorded it."""
        with self._lock:
            left = [c for c in self._claims.get(claim.tool, ()) if c is not claim]
            if left:
                self._claims[claim.tool] = left
            else:
                self._claims.pop(claim.tool, None)
            taken, claim.taken = claim.taken, True
            return taken

    def _observe_quietly(self, exps: list[Expectation], **kwargs: Any) -> list[Observation]:
        taken = []
        try:
            for exp in exps:
                try:
                    taken.append(self._take(exp, **kwargs))
                except Exception:  # instrumentation must never break the tool call
                    self.memory._log_failure("relock failed to observe a tool outcome")
            return self._decide(taken, quiet=True)
        finally:
            self._release_bindings(exps)

    def close(self) -> dict[str, Any]:
        """Re-lock. Optionally reconsolidates first (``rewrite_on="close"``). Idempotent."""
        try:
            with self._lock:
                if self.closed:
                    return self.summary
                decisions: list[Decision] = []
                try:
                    if self.policy.rewrite_on == "close":
                        for item_id in list(self._labile):
                            decisions.append(self._reconsolidate(item_id))
                    event = self.store.make_event("relock", episode_id=self.id, data=self._summarize(decisions))
                    self.store.close_episode(self.id, event=event)
                finally:
                    # Re-locked even when the store failed: nothing may write through it any more.
                    # (A row left open is marked abandoned by a later `relock prune`.)
                    self.closed = True
                    self._expectations.clear()
                    self._in_flight.clear()
                    self._explicit.clear()
                    self._siblings.clear()
                    self._failed_calls.clear()
                    self._damped.clear()
                    self.summary = self._summarize(decisions)
        finally:
            self.memory._unregister(self)
        self.memory._publish(event)
        return self.summary

    def _summarize(self, decisions: list[Decision]) -> dict[str, Any]:
        return {
            "episode_id": self.id,
            "recalled": sorted(i.ref for i in self._labile.values()),
            "expectations": self._n_expectations,
            "rewrites": dict(self._rewrites),
            "close_decisions": [d.to_dict() for d in decisions if d.verdict is not Verdict.PENDING or d.evidence > 0],
        }


def _channel(tool: str | None, data: dict[str, Any]) -> tuple[str, str | None]:
    """What a result speaks for: a named verifier, or a tool. A test suite that passes says nothing
    about what the linter rejected."""
    verifier = data.get("verifier")
    return ("verifier", str(verifier)) if verifier else ("tool", tool)


_RAISED = "rewriter raised"


def _same_arguments(asked: Any, given: dict[str, Any]) -> bool:
    """Whether a tool got what a framework was asked to call it with. It may have added defaults."""
    try:
        # The framework may also have converted them: "2026-03-01" to a date.
        return isinstance(asked, dict) and all(k in given and (bool(given[k] == v) or str(given[k]) == str(v))
                                               for k, v in asked.items())
    except Exception:  # arguments that can't be compared
        return False


def _by_agent(item: Item) -> bool:
    """Whether an agent wrote this item: it may have been corrected since, but not all of it."""
    return item.author == "agent" or item.meta.get("origin") == "agent"


def _heard_on(e: dict[str, Any], channel: tuple[str, str | None]) -> bool:
    return _channel(e["diff"].get("tool"), e["diff"]["signal"].get("data") or {}) == channel


def _rewriter_name(rewriter: Any) -> str:
    return str(getattr(rewriter, "name", None) or type(rewriter).__name__)


def _for_prompt(shown: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
    """The evidence a rewriter sees: the most recent, but never at the cost of an authoritative
    correction, which would otherwise be consumed without anyone having read it."""
    if len(shown) <= REWRITER_EVIDENCE:
        return shown
    first = [i for i, e in enumerate(shown) if e.authoritative][-REWRITER_EVIDENCE:]
    rest = [i for i, e in enumerate(shown) if not e.authoritative]
    room = REWRITER_EVIDENCE - len(first)
    return tuple(shown[i] for i in sorted(first + (rest[-room:] if room else [])))


def _digest(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", "replace")).hexdigest()[:16]


def _iso(at: datetime, seconds_before: float) -> str:
    return (at - timedelta(seconds=seconds_before)).isoformat(timespec="microseconds")


AGENT_TEXT_WITHHELD = "(prediction stated by the agent; withheld because agent text is untrusted)"
DETAIL_WITHHELD = "(detail withheld: may contain untrusted content)"


def _agent_untrusted(diff: dict[str, Any], policy: WritePolicy) -> bool:
    return diff.get("expected_by") == "agent" and Source.AGENT not in policy.trusted_sources


def _run_check(exp: Expectation, value: Any, failure: BaseException | None) -> tuple[bool, str]:
    """Run an expectation's check. A check that raises is a mismatch, never a crash."""
    try:
        ok, why = exp.check(value, failure)  # type: ignore[misc]
    except Exception as e:
        return False, truncate(f"check {getattr(exp.check, 'spec', 'check')} raised {type(e).__name__}: {e}",
                               MAX_TEXT)
    return bool(ok), str(why)


def trusted_task(task: str, meta: dict[str, Any], policy: WritePolicy) -> str:
    if meta.get("_relock_task_source") == "agent" and Source.AGENT not in policy.trusted_sources:
        return ""
    return task


def eligible_evidence(rows: list[dict[str, Any]], policy: WritePolicy, *,
                      for_confirmation: bool = False) -> list[dict[str, Any]]:
    """Shared ledger, local policy. An older episode cannot lend this one trust or extra weight."""
    out = []
    for e in rows:
        if not for_confirmation and not policy.require_review and (e["diff"].get("require_review") or e["resolved_ref"]):
            continue
        admission = policy.admit(Signal.from_dict(e["diff"]["signal"]))
        if admission.counts and for_confirmation:
            # Flake damping spends the original weight and can never cancel an
            # authoritative correction, even under a less trusting policy.
            out.append(e)
        elif admission.counts:
            out.append({**e, "weight": min(e["weight"], admission.weight),
                        "authoritative": e["authoritative"] and admission.authoritative})
    return out


def _trusted_citations(e: dict[str, Any], policy: WritePolicy) -> tuple[str, ...]:
    d = e["diff"]
    return () if _agent_untrusted(d, policy) else tuple(d.get("clause_ids") or ())


def evidence_for_rewriter(e: dict[str, Any], policy: WritePolicy) -> Evidence:
    """Sanitise one admitted prediction error for the rewriter.

    Only trusted authors steer the rewriter. A signal's message and correction are
    dropped when ``detail_trusted`` is false. A prediction the *agent* stated, and the
    clause ids it cited, are dropped unless the policy trusts agent reports: the
    failure still counts as evidence, but the agent neither words the fix nor picks
    which clause receives it.
    """
    d = e["diff"]
    sig = Signal.from_dict(d["signal"])
    cls = (sig.error_class or ErrorClass.UNKNOWN).value
    visible = sig.detail_trusted and policy.admit(sig).counts
    # Before provenance was recorded, MCP attached agent suggestions directly
    # to named verifiers. Keep the verdict but withhold that ambiguous fix.
    origin = sig.data.get("correction_by")
    legacy_mcp = (origin is None and sig.source is Source.VERIFIER and "verifier" in sig.data
                  and d.get("expected_by") == "agent")
    agent_fix = (origin == "agent" or legacy_mcp) and Source.AGENT not in policy.trusted_sources
    expected = d.get("expected", "")
    if _agent_untrusted(d, policy):
        expected = AGENT_TEXT_WITHHELD
    return Evidence(
        error_id=e["id"],
        expectation=expected,
        clause_ids=_trusted_citations(e, policy),
        tool=None if _agent_untrusted(d, policy) else d.get("tool"),
        observed=str(d.get("observed", "")) if visible else f"{cls} failure {DETAIL_WITHHELD}",
        source=sig.source.value,
        error_class=cls,
        message=sig.message if visible else DETAIL_WITHHELD,
        correction=sig.correction if visible and not agent_fix else None,
        authoritative=bool(e["authoritative"]),
    )
