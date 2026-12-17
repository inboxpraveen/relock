"""Episodes: the reconsolidation window.

    recall  ->  items become labile (editable) for this episode only
    expect  ->  the agent states what a recalled item predicts
    observe ->  outcome vs. prediction; a trusted mismatch is a prediction error
    rewrite ->  enough evidence -> the item that fired is edited in place
    close   ->  re-lock: the labile set is gone, late writes raise
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from ._util import new_id, short_repr, truncate
from .checks import as_check, succeeds
from .delta import DeltaError, apply, validate
from .delta import diff as clause_diff
from .policy import WritePolicy
from .rewriters import LLM_CALL_FAILED, Evidence, RewriteRequest
from .signals import ErrorClass, Signal, Source, classify_exception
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
        self.task = task
        self.meta = dict(meta or {})
        self.closed = False
        self._lock = threading.RLock()
        self._labile: dict[str, Item] = {}
        self._expectations: dict[str, Expectation] = {}  # open ones only; resolved ones are dropped
        self._explicit: dict[tuple[str, str], list[str]] = {}  # (item id, tool) -> open explicit expectation ids
        self._in_flight: set[str] = set()  # explicit predictions reserved by a running tool
        self._n_expectations = 0
        self._rewrites: Counter[str] = Counter()
        self._claims: Counter[str] = Counter()  # tools whose outcome a framework callback is recording
        self._token: Any = None
        self._owner: Any = None  # the Toolkit that opened this episode for itself, if any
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
            if self._token is not None:
                try:
                    self.memory._ctx.reset(self._token)
                except ValueError:  # exited in a different context (e.g. another task)
                    self.memory._ctx.set(None)
                self._token = None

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
        hits = self.memory._ranked_hits(query, k, kinds=kinds, tags=tags)
        stored_query = truncate(query, MAX_TEXT)
        event = self.store.make_event("recall", episode_id=self.id, data={
            "query": stored_query, "hits": [{"ref": h.item.ref, "version": h.item.version, "score": round(h.score, 4)}
                                     for h in hits]})
        with self._lock:
            self._ensure_open()
            self.store.add_retrievals(self.id, stored_query,
                                      [(h.item.id, h.item.version, h.rank, h.score) for h in hits], event=event)
            for h in hits:
                self._labile[h.item.id] = h.item
        self.memory._publish(event)
        return Recall(query, hits)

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
            self._labile[item.id] = item
        self.memory._publish(event)
        return item

    def get(self, ref: str | Item | Hit) -> Item:
        """Current version of a labile item (re-read it after a rewrite to retry with the fix)."""
        item_id = self._item_id(ref)
        with self._lock:
            if item_id in self._labile:
                return self._labile[item_id]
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
                statement=statement or (f"{tool} succeeds" if tool else f"'{item.title}' works as described"),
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
                "check_spec": getattr(exp.check, "spec", None), "auto": _auto,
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
    ) -> Observation:
        """Compare an outcome with its expectation and apply the write gates.

        If no ``signal`` is given the caller is assumed to be trusted harness
        code: an exception becomes ``Signal.tool_error(error)`` (classified as
        transient / programmatic / semantic) and success becomes ``Signal.ok()``.
        """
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
            if signal is None:
                signal = Signal.tool_error(error) if error is not None else Signal.ok()
            if len(signal.message) > MAX_TEXT or len(signal.correction or "") > MAX_TEXT:
                signal = signal.with_(message=truncate(signal.message, MAX_TEXT),
                                      correction=truncate(signal.correction, MAX_TEXT) if signal.correction else None)
            value = None if result is _MISSING else result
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

            reason = truncate(str(reason), MAX_TEXT)
            err_text = f"{type(exc).__name__}: {exc}" if exc is not None else (str(error) if error else None)
            outcome = {"result": short_repr(value, 400) if result is not _MISSING else None,
                       "error": truncate(err_text, MAX_TEXT) if err_text else None}
            self._ensure_open()
            if is_match:
                return self._on_confirm(exp, signal, reason, outcome)
            return self._on_error(exp, signal, reason, outcome, exc)

    def _record_outcome(self, exp: Expectation, signal: Signal, outcome: dict[str, Any],
                        kind: str, data: dict[str, Any], *, error: dict[str, Any] | None = None,
                        cancel: list[str] | None = None) -> list[str]:
        """Only retire the prediction and notify hooks once its outcome has committed."""
        event = self.store.make_event(kind, episode_id=self.id, item_id=exp.item_id, version=exp.version, data=data)
        self.store.resolve_expectation(exp.id, matched=error is None, outcome=outcome, signal=signal.to_dict(),
                                       event=event, error=error, cancel=cancel or ())
        self._expectations.pop(exp.id, None)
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

    def _on_confirm(self, exp: Expectation, signal: Signal, reason: str, outcome: dict[str, Any]) -> Observation:
        if not self.policy.trusts_confirmation(signal):
            d = Decision(Verdict.IGNORED, f"confirmation from untrusted source '{signal.source.value}' "
                         "does not change confidence", exp.item_id, exp.version)
            self._record_outcome(exp, signal, outcome, "confirm_ignored",
                                 {"expectation_id": exp.id, "source": signal.source.value})
            return Observation(exp.id, True, reason, d)
        rows = self.store.recent_pending(exp.item_id, exp.version, EVIDENCE_PAGE)
        own = [e for e in rows if e["episode_id"] == self.id]
        if len(rows) == EVIDENCE_PAGE:  # other episodes' newer errors can push this one's off the page
            own = self.store.recent_pending(exp.item_id, exp.version, EVIDENCE_PAGE, episode_id=self.id)
        pending = eligible_evidence(rows[::-1], self.policy, for_confirmation=True)
        corrected = [e for e in eligible_evidence(own[::-1], self.policy, for_confirmation=True)
                     if e["diff"].get("tool") == exp.tool
                     and evidence_for_rewriter(e, self.policy).correction]
        if corrected:
            # This task already failed here with a stated fix: a success now most likely followed
            # that fix, not the stored procedure. Counting it would cancel the evidence and raise
            # the threshold, so the procedure would never be corrected.
            why = (f"success after a corrected failure in this episode ({corrected[-1]['id']}); "
                   "not counted as a confirmation")
            d = Decision(Verdict.IGNORED, why, exp.item_id, exp.version)
            self._record_outcome(exp, signal, outcome, "confirm_ignored",
                                 {"expectation_id": exp.id, "source": signal.source.value, "reason": why})
            return Observation(exp.id, True, reason, d)
        cancelled = self._record_outcome(exp, signal, outcome, "confirm", {"expectation_id": exp.id},
                                         cancel=self._cancellation_candidates(exp, pending))
        d = Decision(Verdict.CONFIRMED, "prediction held" + (f"; cancelled {len(cancelled)} pending error(s)"
                     if cancelled else ""), exp.item_id, exp.version)
        return Observation(exp.id, True, reason, d)

    def _cancellation_candidates(self, exp: Expectation, pending: list[dict[str, Any]]) -> list[str]:
        """Flake damping: a confirmed prediction cancels earlier pending errors of the same tool."""
        budget = self.policy.confirmation_cancels
        if budget <= 0:
            return []
        chosen: list[str] = []
        for e in pending:
            if e["authoritative"] or e["diff"].get("tool") != exp.tool or e["weight"] > budget + 1e-9:
                continue
            chosen.append(e["id"])
            budget -= e["weight"]
            if budget <= 1e-9:
                break
        return chosen

    def _on_error(self, exp: Expectation, signal: Signal, reason: str, outcome: dict[str, Any],
                  exc: BaseException | None) -> Observation:
        if signal.error_class is None:
            cls = classify_exception(exc) if exc is not None else ErrorClass.SEMANTIC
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
            "check": getattr(exp.check, "spec", None),
            "observed": reason,
            "outcome": outcome,
            "clause_ids": list(exp.clause_ids),
            "tool": exp.tool,
            "signal": signal.to_dict(),
        }
        error = {
            "id": error_id, "expectation_id": exp.id, "episode_id": self.id, "item_id": exp.item_id,
            "version": exp.version, "source": signal.source.value,
            "error_class": (signal.error_class or ErrorClass.UNKNOWN).value, "weight": adm.weight,
            "authoritative": adm.authoritative, "diff": diff,
            "status": "pending" if adm.counts else "blocked", "reason": adm.reason,
        }
        if not adm.counts:
            d = Decision(Verdict.BLOCKED, adm.reason, exp.item_id, exp.version)
            self._record_outcome(exp, signal, outcome, "blocked",
                                 {"error_id": error_id, "reason": adm.reason, "source": signal.source.value}, error=error)
            return Observation(exp.id, False, reason, d, error_id)

        self._record_outcome(exp, signal, outcome, "prediction_error",
                             {"error_id": error_id, "weight": adm.weight, "source": signal.source.value,
                              "error_class": error["error_class"], "observed": reason}, error=error)
        self._ensure_open()  # an event hook may have closed this episode
        recalled = self._labile[exp.item_id]
        if recalled.version != exp.version:
            # A later use()/recall() or an earlier tool already refreshed this episode.
            why = f"prediction was for v{exp.version}, now recalled at v{recalled.version}; evidence is stale"
            self.memory._emit("conflict", episode_id=self.id, item_id=exp.item_id, version=exp.version,
                              data={"current_version": recalled.version, "reason": why})
            d = Decision(Verdict.CONFLICT, why, exp.item_id, exp.version)
        elif self.policy.rewrite_on == "observe" or adm.authoritative:
            d = self._reconsolidate(exp.item_id)
        else:
            ev, req = self._evidence_level(exp.item_id, exp.version)
            d = Decision(Verdict.PENDING, "deferred to episode close", exp.item_id, exp.version, None, ev, req)
        return Observation(exp.id, False, reason, d, error_id)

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

    def _reconsolidate(self, item_id: str) -> Decision:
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
        if self._rewrites[item_id] >= self.policy.max_rewrites_per_item_per_episode:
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
        request = RewriteRequest(
            item=current,
            evidence=_for_prompt(shown),
            editable=editable,
            task=trusted_task(self.task, self.meta, self.policy),
            max_ops=self.policy.max_ops,
            max_clause_chars=self.policy.max_clause_chars,
        )
        rewriter = self.memory.rewriter
        # Stored with a refusal, for _recently_declined.
        asked = {"evidence": list(ids), "weight": evidence, "corrections": corrections,
                 "rewriter": _rewriter_name(rewriter)}
        try:
            proposal = rewriter.propose(request)
        except Exception as e:  # never let a rewriter crash the agent
            log.warning("relock rewriter %s raised on item %s v%d (episode %s); the item is unchanged",
                        _rewriter_name(rewriter), item_id, current.version, self.id, exc_info=True)
            self._drop_authoritative(pending, f"the rewriter raised {type(e).__name__}")
            self.memory._emit("rewriter_error", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"error": f"{type(e).__name__}: {e}", "unreachable": True, **asked})
            return Decision(Verdict.DECLINED, f"rewriter raised {type(e).__name__}: {e}", **base)
        if proposal is None or not proposal.ops:
            failure = getattr(rewriter, "last_error", None)
            why = f"rewriter proposed no change ({failure})" if failure else "rewriter proposed no change"
            self._drop_authoritative(pending, why)
            self.memory._emit("declined", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"reason": why, "unreachable": str(failure).startswith(LLM_CALL_FAILED), **asked})
            return Decision(Verdict.DECLINED, why, **base)
        try:
            validate(current.clauses, proposal.ops, editable=set(editable) if editable is not None else None,
                     max_ops=self.policy.max_ops, max_clause_chars=self.policy.max_clause_chars)
        except DeltaError as e:
            self._drop_authoritative(pending, f"the rewriter's edit was invalid: {e}")
            self.memory._emit("invalid_edit", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"error": str(e), "ops": [o.to_dict() for o in proposal.ops], **asked})
            return Decision(Verdict.INVALID_EDIT, str(e), **base)

        new_clauses, seq = apply(current.clauses, proposal.ops, current.clause_seq)
        self._ensure_open()  # custom rewriters may re-enter the episode and close it
        data = {"delta": [o.to_dict() for o in proposal.ops], "changes": clause_diff(current.clauses, new_clauses),
                "evidence": list(ids), "author": proposal.author, "rationale": proposal.rationale,
                "prior": list(self.policy.new_version_prior)}
        try:
            if self.policy.require_review:
                event = self.store.make_event("review_requested", episode_id=self.id, item_id=item_id,
                                              version=current.version, data={
                    **data, "ref": current.ref, "editable": sorted(editable) if editable else None,
                    "max_ops": self.policy.max_ops, "max_clause_chars": self.policy.max_clause_chars,
                    "weight": evidence, "required": required, "authoritative": authoritative})
                self.store.request_review(event)
                self.memory._publish(event)
                return Decision(Verdict.REVIEW, "awaiting operator review", review_id=event["id"], **base)
            new, event = self.memory._commit_rewrite(current, new_clauses, seq, self.id, data)
        except ConflictError as e:
            self.memory._emit("conflict", episode_id=self.id, item_id=item_id, version=current.version,
                              data={"reason": str(e)})
            return Decision(Verdict.CONFLICT, str(e), **base)
        with self._lock:
            self._labile[item_id] = new
            self._rewrites[item_id] += 1
        self.memory._publish(event)
        return Decision(Verdict.REWRITTEN, f"v{current.version} -> v{new.version} ({proposal.author})",
                        item_id, current.version, new.version, evidence, required, new.delta)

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
        """
        exp = self.expect(target, "behaviour matches the user's instructions", clauses=clauses)
        return self.observe(exp, signal=Signal.user(correction, principal=principal, authenticated=authenticated))

    def check(self, target: str | Item | Hit, passed: bool, message: str = "", *,
              correction: str | None = None, clauses: list[str] | None = None,
              statement: str = "", verifier: str | None = None) -> Observation:
        """Shorthand for a verifier verdict on a recalled item: expect + observe in one call."""
        exp = self.expect(target, statement or "verifier passes", clauses=clauses)
        return self.observe(exp, signal=Signal.verifier(passed, message, correction=correction, name=verifier))

    def tool_result(self, tool: str, result: Any = None, *, error: BaseException | str | None = None,
                    signal: Signal | None = None, items: list[str] | tuple[str, ...] | None = None,
                    ) -> list[Observation]:
        """Report a tool call's real outcome, exactly as ``@mem.wrap`` would, for tools you can't wrap.

        It resolves the open expectations bound to ``tool``. Without any, it creates an automatic
        ``succeeds()`` expectation for each recalled item that lists the tool, or for ``items``.
        Report a failure with ``error`` (an exception or message) or a ready-made ``signal``.
        Returns one observation per resolved expectation, or none if no recalled item governs
        the tool.
        """
        refs = [items] if isinstance(items, str) else (list(items) if items else None)
        with self._lock:  # bind and resolve atomically, so concurrent reports never collide
            self._ensure_open()
            exps = self._bind_tool(tool, refs, warn_unrecalled=True, reserve=False)
            args = () if result is None else (result,)
            if signal is not None:
                return [self.observe(e, *args, signal=signal) for e in exps]
            if error is not None:
                return [self.observe(e, *args, error=error) for e in exps]
            return [self.observe(e, result) for e in exps]

    def _bind_tool(self, tool: str, refs: list[str] | None, *, warn_unrecalled: bool = False,
                   reserve: bool = True) -> list[Expectation]:
        """Expectations a tool call should resolve: for each target item, its oldest open explicit
        expectation bound to ``tool``, else a new automatic ``succeeds()`` one.

        Targets are the recalled items in ``refs``, or else every recalled item that lists the
        tool, or holds an explicit expectation bound to it, or (with ``attribute_undeclared``)
        lists no tools at all.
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
                targets = [i for i in self._labile.values()
                           if tool in i.tools or (i.id, tool) in self._explicit or (undeclared and not i.tools)]
            out: list[Expectation] = []
            for item in targets:
                open_ids = self._explicit.get((item.id, tool), ())
                available = next((eid for eid in open_ids if eid not in self._in_flight), None)
                if available:
                    out.append(self._expectations[available])
                elif refs or tool in item.tools or (self.policy.attribute_undeclared and not item.tools):
                    out.append(self.expect(item, f"{tool} succeeds", check=succeeds(), tool=tool, _auto=True))
            if reserve:
                self._in_flight.update(exp.id for exp in out if not exp.auto)
            return out

    def _release_bindings(self, exps: list[Expectation]) -> None:
        with self._lock:
            self._in_flight.difference_update(exp.id for exp in exps)

    # A framework callback that records a tool's outcome itself (LangChain's handler) claims the
    # tool for the duration of the call, so a @mem.wrap inside the same tool doesn't record it again.
    def _claim_tool(self, tool: str) -> None:
        with self._lock:
            self._claims[tool] += 1

    def _release_tool(self, tool: str) -> None:
        with self._lock:
            self._claims[tool] -= 1
            if self._claims[tool] <= 0:
                del self._claims[tool]

    def _tool_claimed(self, tool: str) -> bool:
        with self._lock:
            return self._claims.get(tool, 0) > 0

    def _observe_quietly(self, exps: list[Expectation], **kwargs: Any) -> list[Observation]:
        out = []
        try:
            for exp in exps:
                try:
                    out.append(self.observe(exp, **kwargs))
                except Exception:  # instrumentation must never break the tool call
                    log.exception("relock failed to observe a tool outcome")
        finally:
            self._release_bindings(exps)
        return out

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
