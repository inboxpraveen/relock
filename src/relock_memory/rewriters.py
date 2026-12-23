"""Rewriters turn trusted prediction errors into a small clause-level delta.

Credit assignment is done by the harness (retrieval trace + expectation diff),
so a rewriter only has to make a *local* edit: "here is the item, here is what
it predicted, here is what happened, fix the clause". That is a task a ~30B
open-weight model handles reliably, and the prompt below is written for that
size class: one item, explicit clause ids, strict JSON, one worked example.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from ._util import truncate
from ._words import tokenize
from .delta import DeltaError, Op, _clause_ref, _norm, parse_ops, validate
from .llm import ReplyCutOff, extract_json
from .types import Item

log = logging.getLogger("relock_memory")


@dataclass(frozen=True)
class Evidence:
    """One admitted prediction error, sanitised for the rewriter."""

    error_id: str
    expectation: str
    clause_ids: tuple[str, ...]
    tool: str | None
    observed: str
    source: str
    error_class: str
    message: str
    correction: str | None
    authoritative: bool = False


@dataclass(frozen=True)
class RewriteRequest:
    item: Item
    evidence: tuple[Evidence, ...]
    editable: frozenset[str] | None
    """Clause ids that may be replaced/removed (``None`` means the whole item)."""
    task: str = ""
    max_ops: int = 4
    max_clause_chars: int = 600
    others: tuple[Item, ...] = ()
    """Other items the same failed calls were attributed to (they list the same tool), when none of
    the failures points at ``item`` alone. The fault may be theirs."""
    time_left: float | None = None
    """Seconds left for this answer, when the tool call has already waited for another item's fix."""


@dataclass(frozen=True)
class Proposal:
    ops: list[Op]
    rationale: str = ""
    author: str = "unknown"
    raw: str | None = field(default=None, repr=False)


@runtime_checkable
class Rewriter(Protocol):
    def propose(self, request: RewriteRequest) -> Proposal | None:
        """Return a delta, or ``None`` if no change is justified."""
        ...


def _overlap(ta: set[str], tb: set[str]) -> float:
    """Jaccard similarity of two sets of words."""
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


class HintRewriter:
    """Deterministic rewriter that applies explicit ``correction`` text from trusted signals.

    It replaces the cited clause (or, when nothing was cited, the clause most
    similar to the correction), and adds a new clause when nothing is similar.
    If a clause *outside* the cited set resembles the correction more than the
    cited one, the citation is treated as suspect and the correction is added
    rather than overwriting an unrelated clause. When the failed calls were
    attributed to other items too, only the item the correction fits best is edited.
    It needs no model, which makes it the default for tests, CI and the
    offline benchmark, and the fallback when an LLM rewriter fails.
    """

    name = "hint"

    def __init__(self, min_overlap: float = 0.12) -> None:
        self.min_overlap = min_overlap

    def propose(self, request: RewriteRequest) -> Proposal | None:
        corrections = [e for e in request.evidence if e.correction]
        if not corrections:
            return None
        stated = list(dict.fromkeys((e.correction or "").strip() for e in corrections if e.authoritative))
        if len(stated) > 1:
            return self._apply_all(request, stated)
        if stated:
            chosen = stated[0]
        else:
            counts = Counter(e.correction for e in corrections)
            best = max(counts.values())
            chosen = next(e.correction for e in reversed(corrections) if counts[e.correction] == best) or ""
        chosen = chosen.strip()
        if len(chosen) > request.max_clause_chars:  # cut short, it would be a broken instruction
            return None
        clauses = request.item.clauses
        if any(_norm(c.text) == _norm(chosen) for c in clauses):  # memory already says this
            return None
        pool = [c for c in clauses if request.editable is None or c.id in request.editable]
        if not pool:
            return Proposal([Op("add", text=chosen)], "no editable clause; adding correction", self.name)
        words = set(tokenize(chosen))
        similar = {c.id: _overlap(set(tokenize(c.text)), words) for c in clauses}
        if request.others and self._fits_another(request, chosen, words, max(similar.values())):
            return None
        target = max(pool, key=lambda c: similar[c.id])  # the first of equals
        sim = similar[target.id]
        best_overall = max(similar.values())
        if best_overall > sim + 1e-9:
            return Proposal([Op("add", text=chosen)],
                            f"correction resembles a clause outside the editable set more than {target.id}; "
                            "adding instead of overwriting", self.name)
        if request.editable is not None or sim >= self.min_overlap:  # a trusted citation names the clause
            return Proposal([Op("replace", id=target.id, text=chosen)],
                            f"replace {target.id} with trusted correction", self.name)
        return Proposal([Op("add", text=chosen)], "no similar clause; adding correction", self.name)

    def _apply_all(self, request: RewriteRequest, stated: list[str]) -> Proposal | None:
        """Several things a person said, oldest first. Each is applied, except that a later one takes
        the place of an earlier one that says much the same."""
        ops: list[Op] = []
        for text in stated:
            told = tuple(e for e in request.evidence if e.authoritative and (e.correction or "").strip() == text)
            one = self.propose(replace(request, evidence=told))
            if one is None:  # memory says it already, or it is too long to be a clause
                continue
            op, words = one.ops[0], set(tokenize(text))
            ops = [o for o in ops if _overlap(set(tokenize(o.text or "")), words) < 0.5]
            if op.op == "replace" and any(o.id == op.id for o in ops):
                op = Op("add", text=text)
            ops.append(op)
        ops = ops[-request.max_ops:]
        return Proposal(ops, f"apply {len(ops)} trusted corrections", self.name) if ops else None

    def _fits_another(self, request: RewriteRequest, chosen: str, words: set[str], here: float) -> bool:
        """Whether the correction belongs to another item the same calls were attributed to."""
        stated = False
        best = 0.0
        for other in request.others:
            for c in other.clauses:
                if _norm(c.text) == _norm(chosen):
                    stated = True  # already corrected there; a similar stale clause here still needs it
                else:
                    best = max(best, _overlap(set(tokenize(c.text)), words))
        if here >= self.min_overlap:
            return best > here + 1e-9
        if stated or best >= self.min_overlap:
            return True
        # No clause anywhere is similar, so the correction becomes a new clause of one item only.
        fit = _overlap(set(tokenize(request.item.search_text())), words)
        fits = [(_overlap(set(tokenize(o.search_text())), words), o.id) for o in request.others]
        return any(f > fit + 1e-9 or (abs(f - fit) <= 1e-9 and oid < request.item.id) for f, oid in fits)


REWRITE_PROMPT = """You maintain the procedural memory of a software agent.
A memory item was used, the agent predicted an outcome, and a TRUSTED check showed the prediction was wrong.
Repair the item IN PLACE with the smallest possible edit so the same failure does not happen again.

Rules:
- Replace the wrong instruction. Never keep it and add "don't do X" next to it.
- Only these clauses may be replaced or removed: {editable}. You may also add a clause.
- Leave every clause that is still correct untouched.
- Each clause is one short imperative sentence. At most {max_ops} operations.
- If the evidence does not justify any change, return {{"ops": [], "rationale": "..."}}.

Example
ITEM "Fetch invoices" (version 1)
[c1] Authenticate with the billing API key.
[c2] Call list_invoices with month as a name, e.g. "March".
EXPECTED: list_invoices returns invoices
WHAT HAPPENED: ValidationError: month must be an integer 1-12
TRUSTED CORRECTION: none
Reply:
{{"ops": [{{"op": "replace", "id": "c2", "text": "Call list_invoices with month as an integer 1-12, e.g. 3 for March."}}], "rationale": "API requires numeric months"}}

Now the real item.
ITEM "{title}" (version {version})
{clauses}
{task}EVIDENCE ({n} trusted prediction error{plural}):
{evidence}

Reply with one JSON object only, using ops of the form
{{"op": "replace", "id": "<clause id>", "text": "..."}}, {{"op": "add", "text": "...", "after": "<clause id or null>"}}, {{"op": "remove", "id": "<clause id>"}}."""


# Without a stated correction the first question is whether the rule is at fault at all. Asked with the
# prompt above, models "repaired" most rules that were right (docs/results/unstated).
BLAME_PROMPT = """You maintain the procedures of a software agent.
An agent used the procedure below, and a tool or a check rejected some of its work. Nobody has said what would have been right.
Find out what is to blame. Change the procedure only if it is.

cause "clause": one clause tells the agent to do the very thing that is rejected. Every agent that follows it to the letter fails this way, whatever it is working on.
cause "missing": every clause is right, and every error below asks for the same one thing, which is needed every time and no clause mentions, such as a new required field.
cause "call": the procedure is right and these calls went wrong for their own reasons: an unknown or mistyped id or name, an empty, impossible or oversized value, a file that isn't there, a duplicate, a limit of that one object, a test that fails. Following the same procedure with more care would have worked. Errors that have nothing to do with each other are always "call". Advice to be careful, such as "make sure the title is not empty" or "check that the id exists", does not belong in a procedure.

Most failures are "call". If you are not sure, answer "call".

Example 1
PROCEDURE "Fetch invoices"
[c1] Authenticate with the billing API key.
[c2] Call list_invoices with month as a name, e.g. "March".
ERRORS
1. ValidationError: month must be an integer 1-12, got 'March'
2. ValidationError: month must be an integer 1-12, got 'June'
Reply: {{"why": "c2 says to pass a month name, and the tool only takes numbers.", "cause": "clause", "clause": "c2", "ops": [{{"op": "replace", "id": "c2", "text": "Call list_invoices with month as an integer 1-12, e.g. 3 for March."}}]}}

Example 2
PROCEDURE "Fetch invoices"
[c1] Authenticate with the billing API key.
[c2] Call list_invoices with month as an integer 1-12, e.g. 3 for March.
ERRORS
1. ValidationError: month must be an integer 1-12, got 15
2. NotFound: no customer 'acme-crop'
Reply: {{"why": "c2 already says 1-12, and the customer name was mistyped. Nothing in the procedure led to this.", "cause": "call", "clause": null, "ops": []}}

Now the real one.
{task}PROCEDURE "{title}"
{clauses}
ERRORS
{errors}

Reply with one JSON object only: first "why" in one sentence, then "cause", "clause" and "ops". An op is {{"op": "replace", "id": "<clause id>", "text": "..."}} or, only for "missing", {{"op": "add", "text": "..."}}. Say what is right, not only what is wrong. Write a clause as one short imperative sentence.{scope}"""


def corrected(request: RewriteRequest) -> bool:
    """Whether any of the evidence says what would have been right."""
    return any(e.correction for e in request.evidence)


def _blame_prompt(request: RewriteRequest) -> str:
    errors = []
    for i, e in enumerate(request.evidence, 1):
        line = truncate(e.observed, 400)
        if e.message and e.message not in e.observed:
            line += f" ({truncate(e.message, 400)})"
        if e.tool and e.expectation == f"{e.tool} succeeds":
            line = f"{e.tool}: {line}"
        elif e.expectation:
            line += f"\n   expected instead: {truncate(e.expectation, 300)}"
        errors.append(f"{i}. {line}")
    return BLAME_PROMPT.format(
        title=request.item.title, clauses="\n".join(f"[{c.id}] {c.text}" for c in request.item.clauses),
        task=_task_lines(request), errors="\n".join(errors),
        scope=f" Only {', '.join(sorted(request.editable))} may be replaced." if request.editable else "")


def _blamed(reply: dict[str, Any], ops: list[Op]) -> list[Op]:
    """The one edit that fits the cause the model named. A reply that names none is taken as it is."""
    cause = _cause(reply)
    if not cause:
        return ops
    if cause == "clause":
        fits = [o for o in ops if o.op == "replace" and o.id == _clause_ref(reply.get("clause"))]
    elif cause == "missing":
        fits = [o for o in ops if o.op == "add"]
    elif cause == "call":
        return []
    else:
        raise DeltaError(f'"cause" must be "clause", "missing" or "call", not {cause!r}')
    if ops and not fits:
        raise DeltaError(f"cause is {cause!r}, but no op fits it: \"clause\" needs a replace of that clause, "
                         "\"missing\" needs an add")
    return fits[:1]


def _cause(reply: dict[str, Any]) -> str:
    return str(reply.get("cause") or "").strip().lower()


def _task_lines(request: RewriteRequest) -> str:
    task = f"TASK CONTEXT: {truncate(request.task, 300)}\n" if request.task else ""
    if request.others:
        listed = "\n".join(f'- "{o.title}": {truncate(" ".join(c.text for c in o.clauses), 300)}'
                           for o in request.others[:3])
        task += ("The same tool also serves these other items, and the fault may be theirs:\n" + listed
                 + "\nIf nothing in the item above caused the failure, return {\"ops\": []} and leave it as it is.\n")
    return task


def build_prompt(request: RewriteRequest) -> str:
    if not corrected(request):
        return _blame_prompt(request)
    item = request.item
    clauses = "\n".join(f"[{c.id}] {c.text}" for c in item.clauses)
    editable = ", ".join(sorted(request.editable)) if request.editable else "any clause"
    ev_lines = []
    for i, e in enumerate(request.evidence, 1):
        parts = [f"{i}. EXPECTED: {truncate(e.expectation, 300)}"]
        if e.clause_ids:
            parts.append(f"   RELIED ON: {', '.join(e.clause_ids)}")
        if e.tool:
            parts.append(f"   TOOL: {e.tool}")
        parts.append(f"   WHAT HAPPENED: {truncate(e.observed, 400)}")
        if e.message:
            parts.append(f"   ERROR ({e.source}/{e.error_class}): {truncate(e.message, 400)}")
        parts.append(f"   TRUSTED CORRECTION: {truncate(e.correction, 300) if e.correction else 'none'}")
        ev_lines.append("\n".join(parts))
    n = len(request.evidence)
    return REWRITE_PROMPT.format(
        editable=editable, max_ops=request.max_ops, title=item.title, version=item.version,
        clauses=clauses, task=_task_lines(request), n=n, plural="" if n == 1 else "s", evidence="\n".join(ev_lines),
    )


_DEFAULT_FALLBACK: Any = object()
LLM_CALL_FAILED = "llm call failed"


class LLMRewriter:
    """Rewriter backed by any text-completion callable (local or hosted).

    ``llm`` is any ``Callable[[str], str]``: :class:`~relock_memory.llm.OpenAICompatible`,
    a LiteLLM wrapper, an Anthropic or OpenAI SDK lambda, a vLLM engine...
    Invalid JSON or an illegal delta is fed back to the model for another
    attempt; after ``max_attempts`` the ``fallback`` rewriter is used
    (:class:`HintRewriter` by default; pass ``fallback=None`` for none).

    ``timeout`` bounds the whole proposal in seconds, all attempts and the client's own retries
    included, since a tool call is waiting for it. A call still running then is abandoned: it goes on
    in its own thread and its answer is dropped. ``None`` waits for as long as ``llm`` does.
    """

    def __init__(
        self,
        llm: Callable[[str], str],
        *,
        max_attempts: int = 3,
        fallback: Rewriter | None = _DEFAULT_FALLBACK,
        name: str | None = None,
        timeout: float | None = 120.0,
    ) -> None:
        if not callable(llm):
            raise TypeError(f"LLMRewriter needs a callable llm(prompt) -> str, not {type(llm).__name__}")
        if fallback is not None and fallback is not _DEFAULT_FALLBACK and not callable(
                getattr(fallback, "propose", None)):
            raise TypeError(f"fallback must be a rewriter with propose(request), not {type(fallback).__name__}")
        self.llm = llm
        if timeout is not None and not timeout > 0:
            raise ValueError("timeout must be a positive number of seconds, or None")
        self.timeout = timeout
        self.max_attempts = max(1, int(max_attempts))
        self.fallback: Rewriter | None = HintRewriter() if fallback is _DEFAULT_FALLBACK else fallback
        self.name = name or f"llm:{getattr(llm, 'model', getattr(llm, '__name__', 'callable'))}"
        self._local = threading.local()

    @property
    def last_error(self) -> str | None:
        """What went wrong in this thread's last :meth:`propose`. Episodes in other threads share
        the rewriter, and one's failure must not be reported as another's."""
        return getattr(self._local, "error", None)

    @last_error.setter
    def last_error(self, value: str | None) -> None:
        self._local.error = value

    @property
    def last_reason(self) -> str | None:
        """Why the model left the item as it is, in its own words, if this thread's last
        :meth:`propose` ended that way."""
        return getattr(self._local, "reason", None)

    def _ask(self, prompt: str, limit: float | None, deadline: float | None) -> Any:
        """Call the model, for no longer than is left of ``timeout``."""
        if limit is None or deadline is None:
            return self.llm(prompt)
        done = threading.Event()
        box: dict[str, Any] = {}

        def call() -> None:
            try:
                box["reply"] = self.llm(prompt)
            except BaseException as e:
                box["error"] = e
            finally:
                done.set()

        left = deadline - time.monotonic()
        if left > 0:
            # Tracing and similar context follows the call into its thread.
            threading.Thread(target=contextvars.copy_context().run, args=(call,), name="relock-llm",
                             daemon=True).start()
        if left <= 0 or not done.wait(left):
            raise TimeoutError(f"no answer within {limit:.3g}s")
        if "error" in box:
            raise box["error"]
        return box["reply"]

    def propose(self, request: RewriteRequest) -> Proposal | None:
        self.last_error = self._local.reason = None
        limits = [t for t in (self.timeout, request.time_left) if t is not None]
        limit = min(limits) if limits else None
        deadline = None if limit is None else time.monotonic() + limit
        prompt = build_prompt(request)
        editable = set(request.editable) if request.editable is not None else None
        feedback = ""
        raw = ""
        for _ in range(self.max_attempts):
            try:
                raw = self._ask(prompt + feedback, limit, deadline)
            except ReplyCutOff as e:  # the endpoint works, but another attempt would end the same way
                self.last_error = str(e)
                log.warning("relock rewriter %s: no edit for item %s v%d: %s", self.name, request.item.ref,
                            request.item.version, e)
                return self._fall_back(request)
            except Exception as e:  # endpoint down, auth error...: don't crash the agent's episode
                self.last_error = f"{LLM_CALL_FAILED}: {type(e).__name__}: {e}"
                log.warning("relock rewriter %s: the LLM call failed on item %s v%d (%s: %s)", self.name,
                            request.item.ref, request.item.version, type(e).__name__, e)
                break
            try:
                if not isinstance(raw, str):
                    raise DeltaError(f"the model returned {type(raw).__name__}, not text")
                data: Any = extract_json(raw, prefer_key="ops")
                if isinstance(data, list):
                    data = {"ops": data}
                if not isinstance(data, dict) or not ("ops" in data or _cause(data) == "call"):
                    raise DeltaError("reply must be a JSON object with an 'ops' list")
                found = data.get("ops")
                ops = parse_ops([found] if isinstance(found, dict) else (found or []))
                if not corrected(request):
                    ops = _blamed(data, ops)
                rationale = str(data.get("rationale") or data.get("why") or "")
                if not ops:
                    self.last_error = None  # an earlier invalid attempt is not why
                    self._local.reason = truncate(rationale, 400) or None
                    return None
                validate(request.item.clauses, ops, editable=editable,
                         max_ops=request.max_ops, max_clause_chars=request.max_clause_chars)
                return Proposal(ops, rationale, self.name, raw)
            except (ValueError, DeltaError, KeyError, TypeError) as e:
                self.last_error = str(e)
                feedback = (
                    f"\n\nYour previous reply was rejected: {e}.\n"
                    f"Previous reply: {truncate(raw, 400)}\nReply again with one valid JSON object only."
                )
        if self.last_error and not self.last_error.startswith(LLM_CALL_FAILED):
            log.warning("relock rewriter %s: no valid edit for item %s v%d after %d attempt(s); last problem: %s",
                        self.name, request.item.ref, request.item.version, self.max_attempts, self.last_error)
        return self._fall_back(request)

    def _fall_back(self, request: RewriteRequest) -> Proposal | None:
        if self.fallback is None:
            return None
        log.info("relock rewriter %s: falling back to %s for item %s v%d", self.name,
                 getattr(self.fallback, "name", type(self.fallback).__name__), request.item.ref, request.item.version)
        proposal = self.fallback.propose(request)
        if proposal is None:
            return None
        return Proposal(proposal.ops, f"fallback after LLM failure ({self.last_error}): {proposal.rationale}",
                        f"{self.name}+{getattr(self.fallback, 'name', 'fallback')}")


class CallableRewriter:
    """Adapt a plain function ``(RewriteRequest) -> list[dict] | None`` into a :class:`Rewriter`."""

    def __init__(self, fn: Callable[[RewriteRequest], Any], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def propose(self, request: RewriteRequest) -> Proposal | None:
        out = self.fn(request)
        if out is None:
            return None
        if isinstance(out, Proposal):
            return out
        if isinstance(out, dict):
            ops = parse_ops(out.get("ops") or [])
            return Proposal(ops, str(out.get("rationale", "")), self.name) if ops else None
        ops = parse_ops(out)
        return Proposal(ops, "", self.name) if ops else None
