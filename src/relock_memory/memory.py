"""The :class:`Memory` facade: authoring, episodes, tool instrumentation, audit."""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import contextvars
import datetime as _dt
import functools
import inspect
import logging
import os
import re
import sys
import threading
import weakref
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Any, TypeVar

from ._util import Call, call_key, dumps, loads, new_id, now, parse_age, truncate
from .checks import as_check, succeeds
from .delta import DeltaError, Op, apply, parse_ops, validate
from .delta import diff as clause_diff
from .episode import Episode, eligible_evidence
from .policy import WritePolicy
from .retrieval import EmbedFn, Retriever, Snapshot, default_retriever, rank_items
from .rewriters import HintRewriter, Rewriter
from .signals import Signal, is_control_flow
from .stores import SQLStore, open_store
from .types import Clause, ConflictError, Hit, Item, NotFoundError

F = TypeVar("F", bound=Callable[..., Any])

log = logging.getLogger("relock_memory")

EVENT_LOG_LEVELS: dict[str, int] = {
    # memory content changed
    "create": logging.INFO, "rewrite": logging.INFO, "manual": logging.INFO, "rollback": logging.INFO,
    "archive": logging.INFO, "unarchive": logging.INFO, "prune": logging.INFO,
    "review_requested": logging.INFO, "review_rejected": logging.INFO,
    # something went wrong, or a gate held a write back
    "prediction_error": logging.INFO, "blocked": logging.INFO, "declined": logging.INFO,
    "conflict": logging.INFO, "rewrite_deferred": logging.INFO, "invalid_edit": logging.WARNING,
}
"""Level at which each ledger event is logged on the ``relock_memory`` logger; others log at DEBUG.

Every event is logged once it is stored. Lines name the event, episode, item and version, plus a
short reason for failures. The full event (with payloads such as clause text and tool errors) is
attached as ``record.relock_event`` only when DEBUG is enabled, since payloads can carry user data.
"""

_REASON_KEYS = ("reason", "error", "observed")

KEEP_EVENTS = ("create", "rewrite", "manual", "rollback", "archive", "unarchive", "prune",
               "review_requested", "review_rejected")
"""Event types :meth:`Memory.prune` keeps by default: every change to memory content."""

_CHANGE_WINDOW_S = 120.0
"""On a cache refresh, items updated this long before the previous refresh are re-read too.

Writers from relock < 0.3 don't stamp the revision on the item they change, so during a rolling
upgrade their changes are found by time instead. The margin covers clock skew between hosts and
slow transactions; re-reading an unchanged item is harmless."""

_ITEM_FIELDS = frozenset({"title", "clauses", "key", "kind", "tags", "tools", "meta", "author"})

_OWN_KEYS = frozenset({"_relock_task_source", "correction_by", "detail_trusted"})
"""What relock itself notes in an episode's metadata and a signal's data: ``redact`` leaves it alone."""

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def _names(value: str | Iterable[str] | None, what: str) -> tuple[str, ...]:
    """Tool or tag names. A bare string is one name, never split into characters."""
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    given = [str(v).strip() for v in value]
    names = tuple(dict.fromkeys(n for n in given if n))
    if "" in given:
        log.warning("relock: ignoring empty names in %s=%r", what, list(value))
    return names


def _is_wrapper(wrappers: weakref.WeakSet[Callable[..., Any]], fn: Any) -> bool:
    try:
        return fn in wrappers
    except TypeError:  # unhashable or not weak-referenceable: never one of ours
        return False


def _tool_name(fn: Callable[..., Any]) -> str:
    """The name a wrapped tool is recorded under: its ``__name__``, a partial's function name,
    or a callable object's class name."""
    for obj in (fn, getattr(fn, "func", None)):  # functools.partial keeps the function in .func
        name = getattr(obj, "__name__", None)
        if isinstance(name, str) and name and name != "<lambda>":
            return name
    name = "<lambda>" if getattr(fn, "__name__", None) == "<lambda>" else type(fn).__name__
    log.warning("relock: %r has no name of its own; its outcomes are recorded as tool %r, which an item's "
                "tools=[...] must name. Pass mem.wrap(fn, name=...) to choose it.", fn, name)
    return name


def _still_to_come(result: Any) -> bool:
    """Whether a function returned at once with something that has yet to run."""
    return (inspect.isawaitable(result) or inspect.isgenerator(result) or inspect.isasyncgen(result)
            or isinstance(result, Future))


def _wrapped_inside(wrappers: weakref.WeakSet[Callable[..., Any]], fn: Any) -> Any:
    """The wrapped tool that ``fn`` is, or calls: as a method, or through ``functools.partial`` or
    decorators that use ``functools.wraps``."""
    for _ in range(20):
        if fn is None or _is_wrapper(wrappers, fn):
            return fn
        fn = (fn.__func__ if inspect.ismethod(fn) else fn.func if isinstance(fn, functools.partial)
              else getattr(fn, "__wrapped__", None))
    return None


def _given(signature: inspect.Signature | None, args: Any, kwargs: Any) -> dict[str, Any]:
    """A call's arguments by name, as far as they can be told."""
    try:
        return dict(signature.bind(*args, **kwargs).arguments) if signature is not None else dict(kwargs)
    except TypeError:
        return dict(kwargs)


def _call_of(signature: inspect.Signature | None, args: Any, kwargs: Any, *, plain: bool = False) -> Call | None:
    """Identify a call by its arguments, whether they were passed by position, name or default."""
    given: Any = (args, kwargs)
    if signature is not None:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:  # the call itself was wrong
            return call_key(given, plain=plain)
        bound.apply_defaults()
        given = {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
    return call_key(given, plain=plain)


def _clauses(value: str | Iterable[str]) -> list[str]:
    if isinstance(value, str):
        lines = [ln for ln in value.splitlines() if ln.strip()]
        parts = [_BULLET.sub("", ln).strip() for ln in lines]
    else:
        # One clause per entry. A line break inside one would read as a separate, unnumbered
        # line once the item is rendered into a prompt.
        parts = [" ".join(str(v).split()) for v in value]
    parts = [p for p in parts if p]
    if not parts:
        raise ValueError("an item needs at least one clause")
    return parts


def _log_event(ev: dict[str, Any]) -> None:
    level = EVENT_LOG_LEVELS.get(ev["type"], logging.DEBUG)
    if not log.isEnabledFor(level):
        return
    parts = [f"relock {ev['type']}"]
    if ev.get("item_id"):
        parts.append(f"item={ev['item_id']}" + (f" v{ev['version']}" if ev.get("version") is not None else ""))
    if ev.get("episode_id"):
        parts.append(f"episode={ev['episode_id']}")
    data = ev.get("data") or {}
    if level > logging.DEBUG:
        reason = next((data[k] for k in _REASON_KEYS if data.get(k)), None)
        if reason:
            parts.append(f"reason={truncate(str(reason), 300)!r}")
        if ev["type"] == "rewrite":
            parts.append(f"v{data.get('from_version')}->v{data.get('to_version')} by {data.get('author')}")
    full = log.isEnabledFor(logging.DEBUG)
    record = ev if full else {k: ev.get(k) for k in ("id", "at", "type", "episode_id", "item_id", "version")}
    log.log(level, " ".join(parts), extra={"relock_event": record})


def _apply_changes(old: Snapshot, changes: dict[str, Item | None]) -> Snapshot:
    """``old`` with ``changes`` applied, still ordered by id, without sorting everything again."""
    if len(changes) > 1000:
        merged = {i.id: i for i in old} | changes
        return Snapshot.of(sorted((i for i in merged.values() if i is not None), key=lambda i: i.id), old, changes)
    items = list(old)
    for item_id, item in changes.items():
        at = bisect.bisect_left(items, item_id, key=lambda i: i.id)
        found = at < len(items) and items[at].id == item_id
        items[at:at + found] = [] if item is None else [item]
    return Snapshot.of(items, old, changes)


class Memory:
    """Prediction-error-gated, in-place agent memory.

    >>> mem = Memory(":memory:")
    >>> item = mem.add("Fetch orders", ["Call get_orders with dates as MM/DD/YYYY."],
    ...                key="orders.fetch", tools=["get_orders"])
    >>> with mem.episode("orders for March 5") as ep:
    ...     hits = ep.recall("fetch orders by date")
    ...     # ... the agent acts; wrapped tools report their real outcomes ...

    Args:
        store: a path, ``":memory:"``, a ``postgresql://`` URL, or a store instance.
        policy: the :class:`~relock_memory.policy.WritePolicy` (gates and thresholds).
        rewriter: turns trusted prediction errors into clause deltas.
            Defaults to the deterministic :class:`~relock_memory.rewriters.HintRewriter`;
            use :class:`~relock_memory.rewriters.LLMRewriter` with any model.
        retriever: custom :class:`~relock_memory.retrieval.Retriever`.
        embed: optional ``embed(list[str]) -> list[vector]`` for hybrid retrieval.
        on_event: callback receiving every ledger event (for logging/tracing).
        redact: ``redact(str) -> str``, applied to the text of tasks, queries, results, errors and
            corrections before it is stored, logged or shown to a rewriter. Use it to keep
            secrets and personal data out of the ledger. Items you add are stored as given.
    """

    def __init__(
        self,
        store: str | SQLStore | None = None,
        *,
        policy: WritePolicy | None = None,
        rewriter: Rewriter | None = None,
        retriever: Retriever | None = None,
        embed: EmbedFn | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        redact: Callable[[str], str] | None = None,
    ) -> None:
        if redact is not None and not callable(redact):
            raise TypeError(f"redact must be a function from str to str, not {type(redact).__name__}")
        self.redact = redact
        self.store = open_store(store)
        self.policy = policy or WritePolicy()
        if rewriter is not None and not callable(getattr(rewriter, "propose", None)):
            hint = " (wrap a plain function in relock.CallableRewriter)" if callable(rewriter) else ""
            raise TypeError(f"rewriter must have propose(request), not {type(rewriter).__name__}{hint}")
        self.rewriter: Rewriter = rewriter or HintRewriter()
        self.retriever: Retriever = retriever or default_retriever(embed)
        self.on_event = on_event
        self._ctx: contextvars.ContextVar[Episode | None] = contextvars.ContextVar(
            f"relock_episode_{id(self)}", default=None)
        # Weak references: an episode its caller dropped without closing can no longer write,
        # so it must not linger here and keep counting as open.
        self._open: weakref.WeakValueDictionary[str, Episode] = weakref.WeakValueDictionary()
        self._open_lock = threading.Lock()
        self._unbound_warned: set[str] = set()
        self._bind_warned: set[tuple[str, str]] = set()
        self._returned_warned: set[str] = set()
        self._stuck_warned: set[tuple[str, int]] = set()
        self._rewriting: set[tuple[str, int]] = set()  # (item id, version) a fix is being written for
        # (pid, for quick work, for work that may wait for a model), for async callers
        self._threads: tuple[int, ThreadPoolExecutor, ThreadPoolExecutor] | None = None
        self._wrappers: weakref.WeakSet[Callable[..., Any]] = weakref.WeakSet()  # functions wrap() returned
        self._hook_failures = 0
        self._snapshot: tuple[int, Snapshot] | None = None  # (revision, active items by id)
        self._cache_versions: dict[str, int] = {}  # item id -> version in the snapshot
        self._filtered: tuple[Snapshot, dict[Any, frozenset[str]]] | None = None  # see _candidates
        self._cache_since = ""
        self._cache_lock = threading.Lock()

    def __repr__(self) -> str:
        return f"Memory({self.store!r}, rewriter={getattr(self.rewriter, 'name', type(self.rewriter).__name__)})"

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._open_lock:
            eps = list(self._open.values())
        for ep in eps:
            ep.close()
        with self._open_lock:
            threads, self._threads = self._threads, None
        if threads is not None and threads[0] == os.getpid():
            for pool in threads[1:]:
                pool.shutdown(wait=False)
        self.store.close()

    # ------------------------------------------------------------------ internals
    def _emit(self, type_: str, **kw: Any) -> None:
        self._publish(self.store.add_event(type_, **kw))

    def _publish(self, ev: dict[str, Any]) -> None:
        """Notify observers only after the transaction containing the event committed."""
        _log_event(ev)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:  # a logging hook must not break memory, but its owner must hear of it
                self._hook_failures += 1
                n = self._hook_failures
                if n == 1 or n % 1000 == 0:
                    self._log_failure("relock on_event hook raised on a %r event (%d failure(s) so far); the event is "
                                      "still in the ledger. Further failures are logged every 1000th.", ev["type"], n,
                                      level=logging.WARNING)

    def _redacted(self, value: Any) -> Any:
        """``value`` with ``redact`` applied to every string in it, as it would be stored."""
        if self.redact is None or value is None:
            return value
        if not isinstance(value, str):  # other objects become the text they'd be stored as first
            return self._redacted_json(loads(dumps(value)))
        return self._redacted_json(value)

    def _redacted_json(self, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return str(self.redact(value))  # type: ignore[misc]
            except Exception as e:  # losing the text is better than storing what should be hidden
                log.warning("relock: redact raised %s; the text was dropped", type(e).__name__)
                return "(dropped: redact failed)"
        if isinstance(value, dict):  # relock's own entries keep their meaning
            return {k if k in _OWN_KEYS else self._redacted_json(k): v if k in _OWN_KEYS else self._redacted_json(v)
                    for k, v in value.items()}
        if isinstance(value, list):
            return [self._redacted_json(v) for v in value]
        return value

    def _log_failure(self, message: str, *args: Any, level: int = logging.ERROR) -> None:
        """Log the exception being handled. Its traceback can quote what ``redact`` is there to hide."""
        if self.redact is None:
            log.log(level, message, *args, exc_info=True)
        else:
            kind = getattr(sys.exc_info()[0], "__name__", "error")
            log.log(level, message + " (%s; no traceback, since redact is set)", *args, kind)

    def _redacted_signal(self, signal: Signal) -> Signal:
        if self.redact is None:
            return signal
        return signal.with_(message=self._redacted(signal.message), correction=self._redacted(signal.correction),
                            data=self._redacted(signal.data), principal=self._redacted(signal.principal))

    def _claim_rewrite(self, claim: tuple[str, int]) -> bool:
        with self._open_lock:
            if claim in self._rewriting:
                return False
            self._rewriting.add(claim)
            return True

    def _release_rewrite(self, claim: tuple[str, int]) -> None:
        with self._open_lock:
            self._rewriting.discard(claim)

    async def _in_thread(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run a blocking call without holding up the event loop, in the caller's context.

        The threads are relock's own: one waiting for a model must not use up the loop's default
        executor. Outside asyncio (trio, say) the call simply runs in place.
        """
        return await self._run_in(1, fn, *args, **kwargs)

    async def _in_waiting_thread(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """:meth:`_in_thread` for what can end in a rewrite. It has threads of its own, so that a recall or
        the start of another tool never waits behind calls to a model."""
        return await self._run_in(2, fn, *args, **kwargs)

    async def _run_in(self, which: int, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return fn(*args, **kwargs)
        call = functools.partial(contextvars.copy_context().run, fn, *args, **kwargs)
        return await loop.run_in_executor(self._pool(which), call)

    def _pool(self, which: int) -> ThreadPoolExecutor:
        with self._open_lock:
            if self._threads is None or self._threads[0] != os.getpid():  # threads don't survive a fork
                self._threads = (os.getpid(), ThreadPoolExecutor(16, thread_name_prefix="relock"),
                                 ThreadPoolExecutor(64, thread_name_prefix="relock-write"))
            return self._threads[which]

    def _in_background(self, fn: Callable[[], Any]) -> None:
        """Run a blocking call with nobody waiting for it: after a cancellation nothing may be awaited."""
        def work() -> None:
            try:
                fn()
            except Exception:
                self._log_failure("relock failed to finish its work after a cancellation")

        try:
            self._pool(2).submit(contextvars.copy_context().run, work)
        except RuntimeError:  # no new threads: the interpreter is shutting down
            work()

    def _active_items(self) -> Snapshot:
        """Active, unarchived items, cached until any process changes memory content.

        The store's revision counter moves on content changes only (create, rewrite, edit,
        rollback, archive), so confirmations and failures never force a reload.
        """
        rev = self.store.revision()
        snap = self._snapshot
        if snap is not None and snap[0] == rev:
            return snap[1]
        with self._cache_lock:
            snap = self._snapshot
            rev = self.store.revision()
            if snap is not None and snap[0] == rev:
                return snap[1]
            started = _dt.datetime.now(_dt.timezone.utc)
            if snap is None:
                items = Snapshot.of(sorted(self.store.active(), key=lambda i: i.id))
                self._cache_versions = {i.id: i.version for i in items}
            else:
                # Only items changed since the cached revision (or recently, for older writers).
                versions = self._cache_versions
                changes: dict[str, Item | None] = {}
                for item in self.store.changed_since(snap[0], self._cache_since, versions):
                    if not item.archived and item.status == "active":
                        changes[item.id] = item
                        versions[item.id] = item.version
                    elif versions.pop(item.id, None) is not None:
                        changes[item.id] = None
                items = _apply_changes(snap[1], changes)
            self._snapshot = (rev, items)
            self._cache_since = (started - _dt.timedelta(seconds=_CHANGE_WINDOW_S)).isoformat(timespec="microseconds")
            return items

    def _ranked_hits(self, query: str, k: int, *, kinds: Sequence[str] | None = None,
                     tags: Sequence[str] | None = None) -> list[Hit]:
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, not {type(query).__name__}")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"k must be a whole number, not {k!r}")
        if k < 1:
            return []
        items = self._active_items()
        candidates = None
        if kinds or tags:
            candidates = self._candidates(items, frozenset(_names(kinds, "kinds")), frozenset(_names(tags, "tags")))
        ranked = rank_items(self.retriever, query, items, k, candidates)
        if not ranked:
            return []
        # The cached items may carry old confidence counters; refresh just the hits.
        items = self._refresh_counters([item for item, _ in ranked])
        return [Hit(item, float(ranked[rank][1]), rank) for rank, item in enumerate(items)]

    def _candidates(self, items: Snapshot, kinds: frozenset[str], tags: frozenset[str]) -> frozenset[str]:
        """Ids of the items a filter allows, remembered until memory content changes."""
        cached = self._filtered
        if cached is None or cached[0] is not items:
            cached = self._filtered = (items, {})
        found = cached[1].get((kinds, tags))
        if found is None:
            found = frozenset(i.id for i in items if (not kinds or i.kind in kinds)
                              and (not tags or not tags.isdisjoint(i.tags)))
            if len(cached[1]) < 64:  # a caller that filters by a different tag every time
                cached[1][(kinds, tags)] = found
        return found

    def _refresh_counters(self, items: Sequence[Item]) -> list[Item]:
        fresh = self.store.counters([(item.id, item.version) for item in items])
        return [replace(item, **fresh[(item.id, item.version)]) if (item.id, item.version) in fresh else item
                for item in items]

    def _register(self, ep: Episode) -> None:
        with self._open_lock:
            self._open[ep.id] = ep
            n = len(self._open)
        if n >= 1000 and n % 1000 == 0:
            log.warning("relock: %d episodes are open in this process. Close each one when its task ends "
                        "(use `with mem.episode(...)`); open episodes keep their recalled items editable.", n)

    def _unregister(self, ep: Episode) -> None:
        with self._open_lock:
            self._open.pop(ep.id, None)

    # ------------------------------------------------------------------ authoring
    def add(
        self,
        title: str,
        clauses: str | Iterable[str],
        *,
        key: str | None = None,
        kind: str = "procedure",
        tags: Sequence[str] = (),
        tools: Sequence[str] = (),
        meta: dict[str, Any] | None = None,
        exist_ok: bool = False,
        author: str = "author",
    ) -> Item:
        """Create a memory item. ``clauses`` is a list, or a string (one clause per bullet/line).

        With ``exist_ok=True`` an existing item with the same ``key`` is returned
        untouched, so seeding code can run on every start without clobbering
        what the agent has learned since.
        """
        if key is not None and exist_ok:
            try:
                return self._existing(key)
            except NotFoundError:
                pass
        elif exist_ok:
            log.warning("relock: add(%r, exist_ok=True) without a key creates a new item on every call; "
                        "pass key=... so a restart finds the existing item", title)
        item, event = self._new_item(title, clauses, key=key, kind=kind, tags=tags, tools=tools, meta=meta,
                                     author=author)
        try:
            self.store.create_item(item, event=event)
        except ConflictError:
            if exist_ok and key is not None:
                return self._existing(key)
            raise
        self._publish(event)
        return item

    def _new_item(self, title: str, clauses: str | Iterable[str], *, key: str | None = None,
                  kind: str = "procedure", tags: Sequence[str] = (), tools: Sequence[str] = (),
                  meta: dict[str, Any] | None = None, author: str = "author") -> tuple[Item, dict[str, Any]]:
        texts = _clauses(clauses)
        tags, tools = _names(tags, "tags"), _names(tools, "tools")
        a, b = self.policy.new_version_prior
        item = Item(
            id=new_id("itm"),
            version=1,
            title=title.strip(),
            clauses=tuple(Clause(f"c{i}", t) for i, t in enumerate(texts, 1)),
            key=key,
            kind=kind,
            tags=tuple(tags),
            tools=tuple(tools),
            meta=dict(meta or {}),
            alpha=a,
            beta=b,
            clause_seq=len(texts),
            change_kind="create",
            author=author,
            created_at=now(),
        )
        event = self.store.make_event("create", item_id=item.id, version=1, data={
            "key": key, "title": item.title, "clauses": [c.to_dict() for c in item.clauses]})
        return item, event

    def add_many(self, items: Iterable[Mapping[str, Any]], *, exist_ok: bool = False, author: str = "author",
                 batch: int = 500) -> list[Item]:
        """Create many items, far faster than one :meth:`add` each. Returns the ones created.

        Each entry is a mapping of :meth:`add`'s arguments: ``title`` and ``clauses``, and any of
        ``key``, ``kind``, ``tags``, ``tools``, ``meta`` and ``author``. All entries are checked
        before anything is written. They are then stored ``batch`` at a time, one transaction
        each, so that other processes can write in between.

        With ``exist_ok=True`` an entry whose ``key`` exists is skipped and its item left as the
        agent has corrected it, so an interrupted or repeated import picks up where it stopped.
        Without it, a key that exists or appears twice raises before anything is written.
        """
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be a whole number of at least 1")
        fresh: list[tuple[Item, dict[str, Any]]] = []
        seen: set[str] = set()
        for n, entry in enumerate(items):
            if not isinstance(entry, Mapping):
                raise TypeError(f"item #{n} must be a mapping of Memory.add arguments, not {type(entry).__name__}")
            unknown = set(entry) - _ITEM_FIELDS
            if unknown or not {"title", "clauses"} <= set(entry):
                problem = f"has unknown fields {sorted(map(str, unknown))}" if unknown else "needs a title and clauses"
                raise ValueError(f"item #{n} {problem}; fields are {', '.join(sorted(_ITEM_FIELDS))}")
            key = entry.get("key")
            if key is not None and not isinstance(key, str):
                raise TypeError(f"item #{n}: key must be a string, not {type(key).__name__}")
            if key is not None and key in seen:
                if exist_ok:
                    continue
                raise ValueError(f"item #{n} repeats the key {key!r}")
            if key is not None:
                seen.add(key)
            try:
                fresh.append(self._new_item(**{"author": author, **entry}))
            except (TypeError, ValueError, AttributeError) as e:
                error = ValueError if isinstance(e, ValueError) else TypeError
                raise error(f"item #{n} ({truncate(str(entry['title']), 80)!r}): {e}") from e
        taken = self.store.existing_keys(sorted(seen))
        if taken and not exist_ok:
            raise ConflictError(f"{len(taken)} key(s) already exist, such as {min(taken)!r}; nothing was added "
                                "(exist_ok=True skips them)")
        created: list[Item] = []
        for at in range(0, len(fresh), batch):
            while True:
                chunk = [(i, ev) for i, ev in fresh[at:at + batch] if i.key not in taken]
                try:
                    if chunk:
                        self.store.create_items([i for i, _ in chunk], events=[ev for _, ev in chunk])
                    break
                except ConflictError:  # another process added one of these keys meanwhile
                    found = self.store.existing_keys([i.key for i, _ in chunk if i.key is not None])
                    if not exist_ok or not found:
                        raise
                    taken |= found
            for item, event in chunk:
                self._publish(event)
                created.append(item)
        return created

    def _existing(self, key: str) -> Item:
        item = self.get(key)
        if item.archived:
            log.warning("relock: add(key=%r, exist_ok=True) found an archived item, which recall never "
                        "returns; run `relock archive --undo %s` or mem.archive(%r, archived=False) to use "
                        "it again", key, key, key)
        return item

    teach = add

    def get(self, ref: str, version: int | None = None) -> Item:
        return self.store.get(ref, version)

    def history(self, ref: str) -> list[Item]:
        """Every version of an item, oldest first (superseded versions included)."""
        return self.store.history(ref)

    def items(self, *, include_archived: bool = False) -> list[Item]:
        return self.store.active(include_archived=include_archived)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Read-only retrieval. Unlike :meth:`Episode.recall` it does not unlock anything."""
        return self._ranked_hits(self._redacted(query), k)

    def warm(self) -> int:
        """Load the active items and build the search index now, and return how many there are.

        Otherwise the first recall does it, which takes seconds on a memory of tens of thousands
        of items. Call it when your process starts, before it takes traffic.
        """
        items = self._active_items()
        if items:
            rank_items(self.retriever, items[0].title, items, 1)
        return len(items)

    def archive(self, ref: str, archived: bool = True) -> None:
        event = self.store.make_event("archive" if archived else "unarchive", item_id=self.store.resolve(ref))
        self.store.set_archived(ref, archived, event=event)
        self._publish(event)

    # ------------------------------------------------------------------ episodes
    def episode(self, task: str = "", *, policy: WritePolicy | None = None, **meta: Any) -> Episode:
        """Open a reconsolidation window. Use it as a context manager.

        ``policy`` overrides :attr:`policy` for this episode only, e.g. to trust one agent's
        reports more than another's. Keyword arguments other than ``policy`` are stored as metadata.
        """
        return Episode(self, task, meta, policy=policy)

    @contextlib.asynccontextmanager
    async def aepisode(self, task: str = "", *, policy: WritePolicy | None = None, **meta: Any) -> AsyncIterator[Episode]:
        """:meth:`episode` for async code: ``async with mem.aepisode("nightly sync") as ep:``.

        ``async with mem.episode(...)`` works too, but opening it makes one short write to the database on
        the event loop.
        """
        async with await self._in_thread(Episode, self, task, meta, policy=policy) as ep:
            yield ep

    def current_episode(self) -> Episode | None:
        """The episode active in the current thread or asyncio task, if any.

        An episode is active inside ``with mem.episode(...)``, inside ``with ep.activate():``,
        during ``ep.run(fn, ...)``, and after a :class:`~relock_memory.integrations.toolkit.Toolkit`
        call in the same context. Asyncio tasks inherit it. Plain worker threads do not: submit
        work with ``ep.run`` or wrap it in ``ep.activate()``. There is deliberately no
        process-wide fallback, so a tool call is never attributed to another agent's episode.
        """
        ep = self._ctx.get()
        return ep if ep is not None and not ep.closed else None

    def _note_unbound(self, tool: str) -> None:
        """Warn (once per tool) when a wrapped tool runs outside any episode while some are open."""
        with self._open_lock:
            n = sum(1 for e in self._open.values() if not e.closed)
            if not n or tool in self._unbound_warned:
                return
            self._unbound_warned.add(tool)
        log.warning("relock: tool %r ran outside any episode while %d episode(s) are open in this process; "
                    "its outcome was not recorded. Call it inside `with ep:` or `with ep.activate():`, "
                    "or submit it to worker threads with `ep.run(fn, ...)`. (Logged once per tool.)", tool, n)

    def _note_bind_failure(self, tool: str, error: BaseException) -> None:
        """Log (once per tool and error type) why a wrapped call's outcome could not be recorded."""
        key = (tool, type(error).__name__)
        with self._open_lock:
            if key in self._bind_warned:
                return
            self._bind_warned.add(key)
        log.warning("relock: could not record the outcome of tool %r (%s: %s); the tool ran normally. "
                    "(Logged once per tool and error type.)", tool, type(error).__name__, error)

    def _note_unfollowed(self, tool: str, result: Any) -> None:
        """Say (once per tool) that what a tool returned can't be followed to its end."""
        with self._open_lock:
            if (tool, "unfollowed") in self._bind_warned:
                return
            self._bind_warned.add((tool, "unfollowed"))
        log.warning("relock: tool %r returned a %s, and how that ends can't be recorded. Make the tool an `async def` "
                    "that awaits it. (Logged once per tool.)", tool, type(result).__name__)

    def _note_returned_error(self, tool: str, text: str) -> None:
        """Say (once per tool) that a returned error was neither a success nor a failure."""
        with self._open_lock:
            if tool in self._returned_warned:
                return
            self._returned_warned.add(tool)
        log.warning("relock: tool %r returned what looks like an error (%s) instead of raising it, so the result "
                    "was not counted either way. Use mem.wrap(check=checks.no_error()) if such a result is a "
                    "failure, or check=checks.succeeds() if it is a normal one. (Logged once per tool.)",
                    tool, truncate(text, 200))

    def _note_stuck(self, item: Item, failures: int, rewriter: Rewriter, had_correction: bool) -> None:
        """Say (once per version) that a rule keeps failing and nothing here can work out the fix."""
        if had_correction or not isinstance(rewriter, HintRewriter):
            return
        with self._open_lock:
            if (item.id, item.version) in self._stuck_warned:
                return
            self._stuck_warned.add((item.id, item.version))
        log.warning("relock: %r keeps failing (%d error(s) count against v%d), but none of them says what the right "
                    "rule is, so it stays as it is. Raise ToolError(..., correction=...), let a model write the fix "
                    "with LLMRewriter, or change it yourself: relock edit %s. `relock attention` lists all such "
                    "items.", item.ref, failures, item.version, item.ref)

    # ------------------------------------------------------------------ admin edits
    def _commit_admin(self, current: Item, clauses: tuple[Clause, ...], seq: int, *, kind: str,
                      reason: str, actor: str, delta: list[dict[str, Any]] | None, extra: dict[str, Any]) -> Item:
        new, event = self._admin_version(current, clauses, seq, kind=kind, reason=reason, actor=actor, delta=delta,
                                         extra=extra)
        self.store.commit_version(new, expected_current=current.version, stale_reason=f"{kind} to v{new.version}",
                                  event=event)
        self._publish(event)
        return new

    def _admin_version(self, current: Item, clauses: tuple[Clause, ...], seq: int, *, kind: str, reason: str,
                       actor: str, delta: list[dict[str, Any]] | None, extra: dict[str, Any],
                       ) -> tuple[Item, dict[str, Any]]:
        a, b = self.policy.new_version_prior
        # The current version is always the latest: every change, rollback included, appends one.
        new = replace(current, version=current.version + 1, clauses=clauses,
                      clause_seq=seq, status="active", alpha=a, beta=b, confirmations=0, failures=0,
                      parent_version=current.version, superseded_by=None, change_kind=kind, delta=delta,
                      reason=reason or None, episode_id=None, evidence=(), author=actor, created_at=now())
        event = self.store.make_event(kind, item_id=current.id, version=new.version, data={
            "from_version": current.version, "to_version": new.version, "reason": reason, "actor": actor,
            "changes": clause_diff(current.clauses, new.clauses), **extra})
        return new, event

    # ------------------------------------------------------------------ review
    def reviews(self) -> list[dict[str, Any]]:
        """Outstanding proposals, oldest first. Each event id identifies one exact clause diff."""
        return self.store.reviews()

    def _review(self, review_id: str) -> dict[str, Any]:
        if not isinstance(review_id, str) or not review_id.strip():
            raise ValueError("an explicit review id is required")
        rows = self.store.reviews(review_id)
        if not rows:
            raise ConflictError(f"no open review {review_id!r}; it may have been resolved or superseded")
        return rows[0]

    def approve(self, review_id: str, *, actor: str = "admin", reason: str = "") -> Item:
        """Approve a specific staged edit as an operator. Never calls the rewriter again."""
        review = self._review(review_id)
        current = self.get(review["item_id"])
        if current.archived or current.version != review["version"]:
            raise ConflictError(f"{current.ref} changed or was archived during review")
        data = review["data"]
        ops = [Op(**op) for op in data["delta"]]  # already canonical, preserve the exact reviewed text
        validate(current.clauses, ops, editable=set(data["editable"]) if data["editable"] else None,
                 max_ops=data["max_ops"], max_clause_chars=data["max_clause_chars"])
        clauses, seq = apply(current.clauses, ops, current.clause_seq)
        if clause_diff(current.clauses, clauses) != data["changes"]:
            raise ConflictError("the edit no longer matches the reviewed diff")
        new, event = self._commit_rewrite(current, clauses, seq, review["episode_id"], data,
                                          review_id=review_id, actor=actor, reason=reason)
        self._publish(event)
        return new

    def reject(self, review_id: str, *, actor: str = "admin", reason: str = "") -> None:
        """Cancel only this proposal's evidence, leaving the current version untouched."""
        review = self._review(review_id)
        event = self.store.make_event("review_rejected", episode_id=review["episode_id"], item_id=review["item_id"],
                                      version=review["version"], data={"review_id": review_id, "actor": actor,
                                                                      "reason": reason})
        self.store.reject_review(review, event)
        self._publish(event)

    def _commit_rewrite(self, current: Item, clauses: tuple[Clause, ...], seq: int, episode_id: str,
                        data: dict[str, Any], *, review_id: str | None = None, actor: str = "",
                        reason: str = "") -> tuple[Item, dict[str, Any]]:
        a, b = data["prior"]
        new = replace(current, version=current.version + 1, clauses=clauses, clause_seq=seq,
                      alpha=a, beta=b, confirmations=0, failures=0, parent_version=current.version,
                      change_kind="reconsolidate", delta=data["delta"], reason=data["rationale"] or None,
                      episode_id=episode_id, evidence=tuple(data["evidence"]), author=data["author"], created_at=now())
        audit = {k: data[k] for k in ("delta", "changes", "evidence", "author", "rationale", "explained",
                                      "others") if k in data}
        if review_id:
            audit.update(review_id=review_id, actor=actor, review_reason=reason)
        event = self.store.make_event("rewrite", episode_id=episode_id, item_id=current.id, version=new.version,
                                      data={**audit, "from_version": current.version, "to_version": new.version})
        self.store.commit_version(new, expected_current=current.version, stale_reason=f"superseded by v{new.version}",
                                  event=event, review_id=review_id, explained=data.get("explained") or ())
        return new, event

    def edit(self, ref: str, ops: Sequence[Op | dict[str, Any]], *, reason: str = "", actor: str = "admin") -> Item:
        """A deliberate human/admin edit. Bypasses evidence gates; still versioned and audited."""
        return self.edit_many({ref: ops}, reason=reason, actor=actor)[0]

    def edit_many(self, edits: Mapping[str, Sequence[Op | dict[str, Any]]], *, reason: str = "",
                  actor: str = "admin") -> list[Item]:
        """Edit several items together: ``{ref: ops}``. Every edit is applied, or none is.

        Use it for one change that several procedures share, such as a renamed endpoint, so that
        no agent recalls a half-updated set. An invalid edit raises
        :class:`~relock_memory.delta.DeltaError`, and an item that changed meanwhile raises
        :class:`ConflictError`; memory is then as it was. Returns the new versions in order.
        """
        currents = self.store.get_many(list(edits))
        if len({c.id for c in currents}) < len(currents):
            raise ValueError("an item is named twice, by its id and its key; give it one list of ops")
        staged = []
        for current, (ref, ops) in zip(currents, edits.items()):
            try:
                parsed = parse_ops(ops)
                validate(current.clauses, parsed, max_ops=max(self.policy.max_ops, len(parsed)),
                         max_clause_chars=self.policy.max_clause_chars)
            except DeltaError as e:
                if len(edits) == 1:
                    raise
                raise DeltaError(f"{ref}: {e}") from e
            clauses, seq = apply(current.clauses, parsed, current.clause_seq)
            new, event = self._admin_version(current, clauses, seq, kind="manual", reason=reason, actor=actor,
                                             delta=[o.to_dict() for o in parsed], extra={})
            staged.append((new, current.version, f"manual to v{new.version}", event))
        if staged:
            self.store.commit_versions([s[:3] for s in staged], events=[s[3] for s in staged])
        for *_, event in staged:
            self._publish(event)
        return [s[0] for s in staged]

    def rollback(self, ref: str, to_version: int, *, reason: str = "", actor: str = "admin") -> Item:
        """Restore an earlier version's content as a *new* version. History is never destroyed."""
        current = self.get(ref)
        target = self.get(current.id, to_version)
        if to_version == current.version:
            raise ValueError(f"{current.ref} is already at v{to_version}")
        seq = max(current.clause_seq, target.clause_seq)
        return self._commit_admin(current, target.clauses, seq, kind="rollback",
                                  reason=reason or f"rollback to v{to_version}", actor=actor, delta=None,
                                  extra={"restored_version": to_version})

    # ------------------------------------------------------------------ audit
    def events(self, ref: str | None = None, *, episode_id: str | None = None, type: str | None = None,
               limit: int = 100) -> list[dict[str, Any]]:
        item_id = self.store.resolve(ref) if ref else None
        return self.store.events(item_id=item_id, episode_id=episode_id, type_=type, limit=limit)

    def pending(self, ref: str) -> dict[str, Any]:
        """Explain an item's write state: pending evidence vs. the threshold to rewrite it."""
        item = self.get(ref)
        errs = eligible_evidence(self.store.errors(item.id, item.version, status="pending"), self.policy)
        blocked = self.store.errors(item.id, item.version, status="blocked")
        return {
            "item": item.ref,
            "version": item.version,
            "confidence": round(item.confidence, 4),
            "evidence": round(sum(e["weight"] for e in errs), 4),
            "required": round(self.policy.required_evidence(item.confirmations), 4),
            "pending_errors": [{"id": e["id"], "weight": e["weight"], "source": e["source"],
                                  "class": e["error_class"], "observed": e["diff"].get("observed"),
                                  **({"review_id": e["resolved_ref"]} if e["resolved_ref"] else {})} for e in errs],
            "blocked_errors": [{"id": e["id"], "reason": e["reason"], "source": e["source"]} for e in blocked],
        }

    def attention(self) -> list[dict[str, Any]]:
        """Items that are failing, the ones nothing will fix by itself first.

        ``state`` is ``review`` (a fix waits for approval), ``stuck`` (enough evidence, but no fix could
        be worked out: the errors don't say what is right, or the rewriter declined) or ``watching``
        (some failures, not enough yet). ``next`` says what to do about it.
        """
        found = []
        rows = self.store.failing()
        reviews = {r["item_id"]: r["id"] for r in self.reviews()}
        for row, item in zip(rows, self.store.get_many([r["item_id"] for r in rows])):
            [last] = self.store.recent_pending(item.id, item.version, 1) or [None]
            if last is None:  # rewritten since the first query
                continue
            required = self.policy.required_evidence(item.confirmations)
            decline = self.store.last_decline(item.id, item.version, since=row["first_at"])
            judged = decline["data"].get("judged") if decline else None
            # A model that found the rule right is believed, until failures go on well past its answer.
            enough = row["weight"] + 1e-9 >= required * (2 if judged else 1)
            state = "review" if item.id in reviews else "stuck" if enough else "watching"
            step = {"review": f"relock approve {reviews.get(item.id)} (or reject it)",
                    "stuck": f"relock edit {item.ref}, let a model write fixes (LLMRewriter), or have the tool say "
                             "what is right with ToolError(correction=...)",
                    "watching": "nothing yet: it is rewritten once the evidence suffices"}[state]
            if judged and state != "review":
                step = (f"relock edit {item.ref} if the model is wrong and the rule is out of date" if enough else
                        "nothing yet: a model looked and found the calls at fault, not the rule")
            found.append({"item": item.ref, "item_id": item.id, "title": item.title, "version": item.version,
                          "state": state, "failures": row["errors"], "evidence": round(row["weight"], 4),
                          "required": round(required, 4), "since": row["first_at"], "last_at": row["last_at"],
                          "tool": last["diff"].get("tool"), "last_error": last["diff"].get("observed"),
                          "judged": judged, "next": step})
        order = {"stuck": 0, "review": 1, "watching": 2}
        return sorted(found, key=lambda f: (order[f["state"]], -f["evidence"], f["item"]))

    def prune(self, older_than: _dt.timedelta | str, *, dry_run: bool = False,
              keep_events: Iterable[str] = KEEP_EVENTS) -> dict[str, int]:
        """Delete audit detail of episodes that ended more than ``older_than`` ago (e.g. ``"30d"``).

        Bounds database growth without losing the audit trail of memory content:

        * Items and versions are never deleted, so every version, its delta, reason, author and
          evidence ids stay; so do events of the ``keep_events`` types (content changes).
        * An episode goes (with its retrievals, expectations, errors and events) only if no
          version was written in it, it has no open review and none of its errors is or may become evidence.
        * Older episodes that must stay lose only per-call detail nothing cites: confirmed
          expectations and their ``expect`` / ``confirm`` events.
        * An episode still open but idle since the cutoff (its process died) is marked
          ``abandoned`` first. Episodes open in this process are never touched; other processes
          can't be checked, so ``older_than`` must exceed the longest an episode stays open and
          idle in any replica (a pruned live episode fails its next write with StoreError).

        Deletes run in small batches, one transaction each. Returns counts per table; with
        ``dry_run=True`` nothing changes and the counts say what would go. SQLite keeps the
        file size until ``VACUUM``; Postgres reuses the space after autovacuum.
        """
        age = parse_age(older_than)
        cutoff = (_dt.datetime.now(_dt.timezone.utc) - age).isoformat(timespec="microseconds")
        with self._open_lock:
            exclude = set(self._open.keys())
        counts = self.store.prune(cutoff, keep_events=tuple(keep_events), exclude=exclude, dry_run=dry_run)
        if not dry_run:
            self._emit("prune", data={"older_than_s": age.total_seconds(), "cutoff": cutoff, **counts})
        return counts

    def stats(self) -> dict[str, int]:
        return self.store.stats()

    def impact(self, ref: str | None = None, *, min_samples: int = 5) -> dict[str, Any]:
        """Compare active rewrites with their parents using durable per-version outcome counts."""
        from .impact import summarize

        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
            raise ValueError("min_samples must be a positive integer")
        item_id = self.store.resolve(ref) if ref is not None else None
        return summarize(self.store.rewrite_counts(item_id), min_samples)

    # ------------------------------------------------------------------ tool instrumentation
    def wrap(self, fn: F | None = None, *, name: str | None = None, items: Sequence[str] | None = None,
             check: Any = None) -> Any:
        """Instrument a tool so its *real* outcome resolves expectations in the active episode.

        Use as ``mem.wrap(fn)``, ``@mem.wrap`` or ``@mem.wrap(name="search")``.
        The wrapper keeps the original signature and docstring (so agent
        frameworks build the same tool schema) and re-raises exceptions
        unchanged. Outside an episode it is a no-op passthrough.

        Attribution: the call resolves explicit expectations bound to this tool
        name, otherwise it auto-creates a ``succeeds()`` expectation for every
        recalled item that lists the tool in ``tools=[...]`` (or the ``items``
        given here).

        ``check`` judges what the tool returns, for tools that report failures as a
        value: ``@mem.wrap(check=checks.no_error())``. Without it, a result that looks
        like an error counts neither for nor against the rule.

        Async tools are recorded off the event loop. Generators (streaming tools) are
        recorded when they finish or raise; one that is abandoned halfway isn't recorded.
        """
        if fn is None:
            return lambda f: self.wrap(f, name=name, items=items, check=check)
        if not callable(fn):
            raise TypeError(f"mem.wrap needs a function or other callable, not {type(fn).__name__}")
        if isinstance(items, str):
            items = [items]
        inside = _wrapped_inside(self._wrappers, fn)  # recorded there already: twice would be wrong
        if inside is not None and (name or inside.__relock_tool__) == inside.__relock_tool__:
            if items is None and check is None:
                return fn
            if inside is not fn:
                log.warning("relock: %r already contains the wrapped tool %r, which records it, so the items= or check= "
                            "given here is not used. Give it to the first mem.wrap instead.", fn, inside.__relock_tool__)
                return fn
        if inside is not None and inside is fn:  # the same function with other settings
            items = items if items is not None else inside.__relock_items__
            check = check if check is not None else inside.__relock_check__
            fn = fn.__wrapped__
        tool = name or _tool_name(fn)
        refs = list(items) if items else None
        judge = as_check(check)
        keep_chunks = judge is not None and judge.spec != succeeds().spec
        memory = self
        try:
            signature: inspect.Signature | None = inspect.signature(fn)
        except (TypeError, ValueError):  # some builtins have none
            signature = None

        def bind(args: Any, kwargs: Any) -> tuple[Episode | None, list[Any], Any]:
            """The episode and the predictions this call resolves, and how to identify the call."""
            ep = memory.current_episode()
            exps: list[Any] = []
            if ep is None:
                memory._note_unbound(tool)
            else:
                try:
                    # Does a framework callback (LangChain's, say) record this call?
                    claimed, claim = ep._claimed(tool, lambda: _given(signature, args, kwargs))
                    if not claimed:
                        exps = ep._bind_tool(tool, refs, check=judge)
                    elif claim is not None and judge is not None:
                        exps = ep._judge_by(ep._take_over(claim), judge)
                except Exception as e:  # instrumentation must never break the tool call
                    memory._note_bind_failure(tool, e)
            return (ep, exps, identify(args, kwargs)) if exps else (None, [], None)

        async def abind(args: Any, kwargs: Any) -> tuple[Episode | None, list[Any], Any]:
            if memory._ctx.get() is None:
                return bind(args, kwargs)
            bound: list[tuple[Episode | None, list[Any], Any]] = []
            abandoned = threading.Event()

            def release() -> None:
                for ep, exps, _ in bound:
                    if ep is not None:
                        ep._release_bindings(exps)

            def work() -> None:
                bound.append(bind(args, kwargs))
                if abandoned.is_set():
                    release()

            try:
                await memory._in_thread(work)
                return bound[0]
            except BaseException as e:  # cancelled while the thread was binding, or no thread could be started
                abandoned.set()  # whichever ends last releases
                release()
                if not isinstance(e, Exception):
                    raise
                memory._note_bind_failure(tool, e)
                return None, [], None

        def identify(args: Any, kwargs: Any) -> Callable[[], Call | None]:
            """The call's arguments as a digest. A list or dict is read before the tool runs, since it may
            change them. The rest is only read if the digest is needed: it can be large or slow to read."""
            key = None
            if any(isinstance(a, (list, dict)) for a in (*args, *kwargs.values())):
                key = _call_of(signature, args, kwargs, plain=True)
            return (lambda: key) if key is not None else (lambda: _call_of(signature, args, kwargs))

        def finish(ep: Episode, exps: list[Any], call: Callable[[], Call | None], **outcome: Any) -> None:
            if is_control_flow(outcome.get("error")):  # leave interrupted predictions available for a retry
                ep._release_bindings(exps)
            else:
                ep._observe_quietly(exps, _call=call, **outcome)

        async def afinish(ep: Episode, exps: list[Any], call: Callable[[], Call | None], **outcome: Any) -> None:
            started = threading.Event()

            def work() -> None:
                started.set()
                finish(ep, exps, call, **outcome)

            try:
                await memory._in_waiting_thread(work)
            except BaseException as e:
                if not started.is_set():  # cancelled while it waited for a thread, or none could be started
                    ep._release_bindings(exps)
                if not isinstance(e, Exception):
                    raise
                memory._note_bind_failure(tool, e)

        # ``promised``: the work was handed out by a plain function, and starts only now if at all.
        async def settle(start: Callable[[], Any], ep: Episode, exps: list[Any], call: Any,
                         promised: bool = False) -> Any:
            """Run an async tool to its end, and record how it ends."""
            if promised:
                exps = ep._rebind(exps)
            try:
                result = await start()  # a call with the wrong arguments fails here, too
            except Exception as e:
                await afinish(ep, exps, call, error=e)
                raise
            except BaseException:  # cancelled: nothing may be awaited now, and nothing is recorded
                ep._release_bindings(exps)
                raise
            await afinish(ep, exps, call, result=result)
            return result

        # What the consumer of a generator throws into it (as `contextmanager` does when the body of a
        # `with` fails) goes to the tool, which may clean up. It says nothing about the tool, so from then
        # on nothing is recorded.
        def drive(start: Callable[[], Any], ep: Episode, exps: list[Any], call: Any,
                  promised: bool = False) -> Generator[Any, Any, Any]:
            chunks: list[Any] = []
            thrown = False
            if promised:
                exps = ep._rebind(exps)
            try:
                source = start()
                chunk = next(source)
                while True:
                    if keep_chunks:
                        chunks.append(chunk)
                    error: BaseException | None = None
                    try:
                        sent = yield chunk
                    except GeneratorExit:  # the consumer stopped early
                        thrown = True
                        source.close()
                        raise
                    except BaseException as e:
                        thrown, error = True, e
                    chunk = source.send(sent) if error is None else source.throw(error)
            except StopIteration as stop:
                value = stop.value
            except BaseException as e:
                if thrown:
                    ep._release_bindings(exps)
                else:
                    finish(ep, exps, call, error=e)
                raise
            if thrown:
                ep._release_bindings(exps)
            else:
                finish(ep, exps, call, result=chunks if keep_chunks else None)
            return value

        async def adrive(start: Callable[[], Any], ep: Episode, exps: list[Any], call: Any,
                         promised: bool = False) -> AsyncGenerator[Any, Any]:
            chunks: list[Any] = []
            thrown = False
            source: Any = None
            if promised:
                exps = ep._rebind(exps)
            try:
                source = start()
                chunk = await source.asend(None)
                while True:
                    if keep_chunks:
                        chunks.append(chunk)
                    error: BaseException | None = None
                    try:
                        sent = yield chunk
                    except GeneratorExit:  # the consumer stopped early
                        raise
                    except BaseException as e:
                        thrown, error = True, e
                    chunk = await (source.asend(sent) if error is None else source.athrow(error))
            except StopAsyncIteration:
                pass
            except Exception as e:
                if thrown:
                    ep._release_bindings(exps)
                else:
                    await afinish(ep, exps, call, error=e)
                raise
            except BaseException:  # stopped early or cancelled
                ep._release_bindings(exps)
                if source is not None:
                    await source.aclose()
                raise
            if thrown:
                ep._release_bindings(exps)
            else:
                await afinish(ep, exps, call, result=chunks if keep_chunks else None)

        def later(result: Any, ep: Episode, exps: list[Any], call: Any) -> Any:
            """A plain function's result that is still to come. How it ends is what counts, not that it was
            promised. Until it starts, if it ever does, the predictions are free for other calls."""
            ep._release_bindings(exps)
            if inspect.iscoroutine(result):
                return settle(lambda: result, ep, exps, call, promised=True)
            if inspect.isgenerator(result):
                return drive(lambda: result, ep, exps, call, promised=True)
            if inspect.isasyncgen(result):
                return adrive(lambda: result, ep, exps, call, promised=True)
            memory._note_unfollowed(tool, result)  # a future: the caller may need this very object
            return result

        call_method = None if inspect.isroutine(fn) else type(fn).__call__  # a callable object's method

        def is_a(test: Callable[[Any], bool]) -> bool:
            return test(fn) or (call_method is not None and test(call_method))

        if is_a(inspect.iscoroutinefunction):
            @functools.wraps(fn)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                ep, exps, call = await abind(args, kwargs)
                if ep is None:
                    return await fn(*args, **kwargs)
                return await settle(lambda: fn(*args, **kwargs), ep, exps, call)

            wrapped: Any = awrapper
        elif is_a(inspect.isasyncgenfunction):
            @functools.wraps(fn)
            async def agwrapper(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, Any]:
                ep, exps, call = await abind(args, kwargs)
                source = (fn(*args, **kwargs) if ep is None else
                          adrive(lambda: fn(*args, **kwargs), ep, exps, call))
                try:
                    chunk = await source.asend(None)
                    while True:
                        error: BaseException | None = None
                        try:
                            sent = yield chunk
                        except GeneratorExit:
                            raise
                        except BaseException as e:
                            error = e
                        chunk = await (source.asend(sent) if error is None else source.athrow(error))
                except StopAsyncIteration:
                    return
                finally:
                    await source.aclose()

            wrapped = agwrapper
        elif is_a(inspect.isgeneratorfunction):
            @functools.wraps(fn)
            def gwrapper(*args: Any, **kwargs: Any) -> Generator[Any, Any, Any]:
                ep, exps, call = bind(args, kwargs)
                if ep is None:
                    return (yield from fn(*args, **kwargs))
                return (yield from drive(lambda: fn(*args, **kwargs), ep, exps, call))

            wrapped = gwrapper
        else:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                ep, exps, call = bind(args, kwargs)
                if ep is None:
                    return fn(*args, **kwargs)
                try:
                    result = fn(*args, **kwargs)
                except BaseException as e:
                    finish(ep, exps, call, error=e)
                    raise
                if _still_to_come(result):
                    return later(result, ep, exps, call)
                finish(ep, exps, call, result=result)
                return result

            wrapped = wrapper
        wrapped.__relock_tool__ = tool
        wrapped.__relock_items__ = refs
        wrapped.__relock_check__ = check
        wrapped.__wrapped__ = fn
        self._wrappers.add(wrapped)
        return wrapped

    tool = wrap

    def wrap_tools(self, tools: Iterable[Callable[..., Any]]) -> list[Callable[..., Any]]:
        return [self.wrap(t) for t in tools]
