"""LangChain / LangGraph adapter (``pip install relock-memory[langchain]``).

Three pieces:

* :class:`RelockCallbackHandler` - zero-touch: add it to ``callbacks`` and every
  tool run inside an open episode resolves the expectations of the recalled
  items that govern that tool (trusted tool outcomes, no tool changes needed).
* :class:`AsyncRelockCallbackHandler` - the same for ``ainvoke`` / ``astream``: the event
  loop never waits for relock's database, or for a model that writes a fix.
* :func:`langchain_tools` - ``recall_memory`` / ``state_expectation`` as
  ``StructuredTool`` objects for a LangGraph ``create_react_agent`` or ``ToolNode``.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from typing import Any
from uuid import UUID

try:
    from langchain_core.callbacks import AsyncCallbackHandler, BaseCallbackHandler
    from langchain_core.tools import StructuredTool
except ImportError as e:  # pragma: no cover - depends on environment
    raise ImportError("the LangChain adapter needs langchain-core: pip install 'relock-memory[langchain]'") from e

from ..episode import CLAIM, Claim
from ..memory import Memory
from ..signals import is_control_flow
from .toolkit import Toolkit

try:
    from langchain_core.runnables.config import var_child_runnable_config
except ImportError:  # pragma: no cover - then calls are told apart by their arguments
    var_child_runnable_config = None  # type: ignore[assignment]

log = logging.getLogger("relock_memory")

_CERTAIN = sys.version_info >= (3, 11)  # before, LangChain couldn't give an async tool a context of its own


def _belongs_to(run_id: UUID) -> Callable[[], bool | None]:
    """Whether the running code was started by this tool run. LangChain gives every tool a config that
    names its run, for the runs the tool starts itself."""

    def here() -> bool | None:
        try:
            parent = getattr((var_child_runnable_config.get() or {}).get("callbacks"), "parent_run_id", None)
        except Exception:  # not set, or another version of LangChain
            return None
        if parent == run_id:
            return True
        return False if parent is not None and _CERTAIN else None

    return here


class _Recorder:
    """What both handlers share: from a tool run's start and end to an outcome in the episode."""

    raise_error = False
    run_inline = True

    def __init__(self, memory: Memory, *, ignore: set[str] | None = None) -> None:
        super().__init__()
        self.memory = memory
        self.ignore = set(ignore or ()) | {"recall_memory", "state_expectation", "report_outcome", "teach_memory"}
        self._runs: dict[UUID, Claim] = {}
        self._lock = threading.Lock()

    def _start(self, serialized: dict[str, Any] | None, input_str: str, run_id: UUID,
               kwargs: dict[str, Any]) -> Claim | None:
        name = (serialized or {}).get("name") or kwargs.get("name") or ""
        if not name or name in self.ignore:
            return None
        ep = self.memory.current_episode()
        if ep is None:
            return None
        try:
            exps = ep._bind_tool(name, None)
        except Exception:  # instrumentation must never break the tool call
            self.memory._log_failure("relock failed to bind LangChain tool %r", name)
            return None
        if not exps:
            return None
        args = kwargs.get("inputs")
        claim = Claim(ep, name, exps, input_str if args is None else args, _belongs_to(run_id),
                      _CERTAIN and var_child_runnable_config is not None)
        ep._claim_tool(claim)  # a @mem.wrap inside this tool leaves the recording to us, unless it has a check
        with self._lock:
            self._runs[run_id] = claim
        return claim

    def _finish(self, run_id: UUID, output: Any = None, error: BaseException | None = None) -> None:
        with self._lock:
            claim = self._runs.pop(run_id, None)
        if claim is None:
            return
        ep, exps, args = claim.episode, claim.expectations, claim.args
        if ep._release_tool(claim):  # the wrapped tool has recorded this call
            return
        if is_control_flow(error):  # interrupt(), Command(goto=...), cancellation
            ep._release_bindings(exps)
        elif error is not None:
            ep._observe_quietly(exps, error=error, args=args)
        elif getattr(output, "status", None) == "error":
            ep._observe_quietly(exps, error=f"tool returned an error: {getattr(output, 'content', output)}", args=args)
        else:
            ep._observe_quietly(exps, result=getattr(output, "content", output), args=args)


class RelockCallbackHandler(_Recorder, BaseCallbackHandler):
    """Feeds real tool outcomes into the active relock episode.

    LangChain calls ``on_tool_error`` when a tool raises (including inside
    LangGraph's ``ToolNode``, which catches the error afterwards), and a ``ToolMessage``
    with ``status="error"`` counts as a failure. A tool that *returns* an error string
    instead counts neither way.

    A tool that is also wrapped with ``@mem.wrap`` is recorded once: by this handler, or by the wrapper
    if it has a ``check``, which needs the result as the tool returned it.
    LangGraph interrupts and cancellations are not outcomes and are never recorded.
    """

    def on_tool_start(self, serialized: dict[str, Any] | None, input_str: str, *, run_id: UUID,
                      **kwargs: Any) -> None:
        claim = self._start(serialized, input_str, run_id, kwargs)
        if claim is not None:
            CLAIM.set(claim)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, output)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, error=error)


class AsyncRelockCallbackHandler(_Recorder, AsyncCallbackHandler):
    """:class:`RelockCallbackHandler` for async graphs (``ainvoke``, ``astream``).

    The sync handler also works there, but runs on the event loop: every other task waits while it
    writes to the database, or while a model writes a fix.
    """

    async def on_tool_start(self, serialized: dict[str, Any], input_str: str, *, run_id: UUID,
                            **kwargs: Any) -> None:
        claim = await self.memory._in_thread(self._start, serialized, input_str, run_id, kwargs)
        if claim is not None:
            CLAIM.set(claim)

    async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        await self.memory._in_waiting_thread(self._finish, run_id, output)

    async def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if is_control_flow(error):  # possibly a cancellation: nothing may be awaited
            self._finish(run_id, error=error)
        else:
            await self.memory._in_waiting_thread(self._finish, run_id, None, error)


def langchain_tools(toolkit: Toolkit) -> list[StructuredTool]:
    """The toolkit's model-facing functions as LangChain ``StructuredTool`` objects."""
    return [StructuredTool.from_function(fn, name=fn.__name__, description=(fn.__doc__ or "").strip())
            for fn in toolkit.functions()]
