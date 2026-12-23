"""Export reconsolidation traces as training data.

Every in-place rewrite is a labelled example: the item that fired, the trusted
evidence, and the delta that fixed it. Exported as JSONL, these become

* **SFT pairs** (``prompt`` / ``completion``) to distil a large model's rewrites
  into a small local rewriter, and
* **preference pairs** (``chosen`` = new clauses, ``rejected`` = superseded
  clauses) for weight-level consolidation once enough traces pile up for a skill.

Fast edits live in the harness; durable ones can later move into the weights.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .episode import _for_prompt, _trusted_citations, evidence_for_rewriter, trusted_task
from .memory import Memory
from .rewriters import RewriteRequest, build_prompt, corrected
from .stores.sqlite import SQLiteStore
from .types import Item, NotFoundError


def _episode_task(memory: Memory, episode_id: str | None) -> str:
    if not episode_id:
        return ""
    try:
        ep = memory.store.get_episode(episode_id)
        return trusted_task(ep.get("task") or "", ep["meta"], memory.policy)
    except NotFoundError:  # removed since; the prompt then lacks the task the rewriter saw
        return ""


def _completion(new: Item, stated: bool) -> str:
    """The reply the prompt asks for: with no stated correction it names the cause first."""
    ops = new.delta or []
    if stated:
        return json.dumps({"ops": ops, "rationale": new.reason or ""})
    clause = next((o.get("id") for o in ops if o["op"] != "add"), None)
    return json.dumps({"why": new.reason or "", "cause": "clause" if clause else "missing", "clause": clause, "ops": ops})


def rewrite_records(memory: Memory) -> Iterator[dict[str, Any]]:
    """One record per rewrite. ``prompt`` is rebuilt as the episode built it under ``memory.policy``
    (an episode given its own ``policy=`` may have sanitised evidence differently)."""
    policy = memory.policy
    for row in memory.store.iter_rewrites():
        new = row["item"]
        if new.parent_version is None:
            continue
        old = memory.get(new.id, new.parent_version)
        errors = memory.store.errors_by_ids(list(new.evidence))
        evidence = tuple(evidence_for_rewriter(e, policy) for e in errors)
        editable: frozenset[str] | None = None
        if policy.edit_scope == "cited":  # as the episode does: only trusted citations narrow the edit
            cited = {c for e in errors for c in _trusted_citations(e, policy)}
            editable = frozenset(cited) if cited else None
        events = memory.store.events(item_id=new.id, episode_id=new.episode_id, type_="rewrite")
        others = tuple(memory.get(i, v) for event in events if event["version"] == new.version
                       for i, v in event["data"].get("others") or ())
        request = RewriteRequest(item=old, others=others, evidence=_for_prompt(evidence), editable=editable,
                                 task=_episode_task(memory, new.episode_id), max_ops=policy.max_ops,
                                 max_clause_chars=policy.max_clause_chars)
        yield {
            "type": "rewrite",
            "item": new.ref,
            "item_id": new.id,
            "title": new.title,
            "from_version": old.version,
            "to_version": new.version,
            "episode_id": new.episode_id,
            "author": new.author,
            "created_at": new.created_at,
            "prompt": build_prompt(request),
            "completion": _completion(new, corrected(request)),
            "rejected": [c.text for c in old.clauses],
            "chosen": [c.text for c in new.clauses],
            "evidence": [{"source": ev.source, "class": ev.error_class, "weight": e["weight"],
                          "expected": ev.expectation, "observed": ev.observed}
                         for e, ev in zip(errors, evidence)],
        }


def export_jsonl(memory: Memory, path: str) -> int:
    """Replace a previous export only after the entire new dataset was written."""
    target = Path(path).resolve()
    if isinstance(memory.store, SQLiteStore) and (db := memory.store.database_path()):
        for suffix in ("", "-wal", "-shm", "-journal"):
            protected = Path(db + suffix)
            if target == protected or (target.exists() and protected.exists() and target.samefile(protected)):
                raise ValueError("the export path must differ from the SQLite database and its journal files")
    if target.exists() and not target.is_file():
        raise ValueError("the export path must be a regular file")
    n = 0
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", newline="\n", delete=False) as f:
            tmp = Path(f.name)
            for rec in rewrite_records(memory):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        tmp.replace(target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return n
