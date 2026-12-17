"""Bring an agent's existing memory into relock.

``read_items`` turns what other tools already keep into entries for :meth:`Memory.add_many`:

* **Markdown rules**: ``CLAUDE.md``, ``AGENTS.md``, ``GEMINI.md``, ``.cursorrules``, ``.mdc`` files,
  Copilot instructions. Each section becomes an item, and each bullet or paragraph a clause.
* **JSON or JSON Lines**: ``relock ls --json``, mem0 exports, the MCP memory server's
  ``memory.jsonl``, or any list of objects with ``title`` and ``clauses``, or ``text``.

Keys are derived from the file name and the section (or the record's own id), so importing the
same file again adds only what is new and never overwrites what the agent has since corrected.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_ITEM = re.compile(r"^(\s*)(?:[-*+•]|\d+[.)])\s+(?:\[[ xX]\]\s+)?(.*)$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_RULE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_JSON_SUFFIXES = (".json", ".jsonl", ".ndjson")
_LISTS = ("items", "memories", "results", "entities", "data")  # where exports keep their records
_TEXT = ("memory", "text", "content", "fact", "rule", "value")  # a record that is one statement


def slug(text: str, limit: int = 60) -> str:
    """Letters and digits in any script, joined by hyphens."""
    return "-".join(re.findall(r"[^\W_]+", text.lower()))[:limit].strip("-")


def read_items(path: str | Path, *, prefix: str | None = None, tools: Sequence[str] = (),
               tags: Sequence[str] = (), kind: str | None = None) -> list[dict[str, Any]]:
    """Entries for :meth:`Memory.add_many` from a rules file or a memory export.

    Args:
        path: the file. ``.json``, ``.jsonl`` and ``.ndjson`` are read as records, others as Markdown.
        prefix: start of every derived key; the file's name by default.
        tools: tool names to look for. An item that mentions one governs it, so that the tool's
            real outcomes can confirm or correct the item.
        tags, kind: set on every item that doesn't bring its own.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")  # a UnicodeDecodeError is a ValueError naming the byte
    prefix = slug(path.name.removesuffix(path.suffix) if path.stem else path.name) if prefix is None else prefix
    entries = (_records(text, prefix, path) if path.suffix.lower() in _JSON_SUFFIXES else parse_markdown(text, prefix))
    seen: dict[str, int] = {}
    for e in entries:
        n = seen[e["key"]] = seen.get(e["key"], 0) + 1
        if n > 1:  # two sections with the same heading
            e["key"] = f"{e['key']}-{n}"
        if tags:
            e["tags"] = list(dict.fromkeys([*e.get("tags", ()), *tags]))
        if kind:
            e.setdefault("kind", kind)
        if tools and not e.get("tools"):
            words = " ".join([e["title"], *e["clauses"]])
            e["tools"] = [t for t in tools if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", words)]
        e.setdefault("meta", {}).setdefault("imported_from", path.name)
    return entries


# ---------------------------------------------------------------------- Markdown
def parse_markdown(text: str, prefix: str = "") -> list[dict[str, Any]]:
    """One entry per section that has text of its own; a clause per bullet, paragraph or code line."""
    lines = _COMMENT.sub("", text).splitlines()
    if lines and lines[0].strip() == "---":  # front matter (.mdc rules, skills)
        end = next((i for i, ln in enumerate(lines[1:], 1) if ln.strip() == "---"), None)
        lines = lines[end + 1:] if end is not None else lines
    sections: list[tuple[list[str], list[str]]] = [([], [])]
    path: list[tuple[int, str]] = []
    fence = ""
    joinable = False  # whether a following plain line continues the last clause
    for line in lines:
        clauses = sections[-1][1]
        mark = _FENCE.match(line)
        if fence:
            if mark and mark[1].startswith(fence) and not line.strip(" `~"):
                fence = ""
            elif line.strip():
                clauses.append(f"`{line.strip()}`")  # kept line by line: joined, commands would run together
            continue
        if mark:
            fence, joinable = mark[1], False
            continue
        heading = _HEADING.match(line)
        if heading:
            level = len(heading[1])
            path = [p for p in path if p[0] < level] + [(level, _plain(heading[2]))]
            sections.append(([t for _, t in path if t], []))
            joinable = False
            continue
        if not line.strip() or _RULE.match(line):
            joinable = False
            continue
        bullet = _ITEM.match(line)
        if bullet:
            if bullet[2].strip():
                clauses.append(bullet[2].strip())
            joinable = bool(bullet[2].strip())
        elif joinable and not line.lstrip().startswith("|"):  # wrapped text, not a table row
            clauses[-1] += " " + line.strip()
        else:
            clauses.append(line.strip().removeprefix("> ").strip())
            joinable = not line.lstrip().startswith("|")
    root = {titles[0] for titles, _ in sections if titles}
    out = []
    for titles, clauses in sections:
        clauses = list(dict.fromkeys(c for c in clauses if c and not re.fullmatch(r"[\s|:-]+", c)))
        if not clauses:
            continue
        # A single top heading names the file, not the section.
        name = titles[1:] if len(root) == 1 and len(titles) > 1 else titles
        title = " > ".join(name) or prefix or "Rules"
        out.append({"title": title, "clauses": clauses, "key": _key(prefix, slug(title) or _digest(title))})
    return out


def _plain(text: str) -> str:
    return re.sub(r"[*`]+", "", text).strip()


# ---------------------------------------------------------------------- JSON
def _records(text: str, prefix: str, path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name} is not valid JSON: {e}") from None
        if isinstance(data, dict):
            data = next((data[k] for k in _LISTS if isinstance(data.get(k), list)), [data])
    else:
        data = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path.name} line {n} is not valid JSON: {e}") from None
    if not isinstance(data, list):
        raise ValueError(f"{path.name} must hold a list of records")
    out = []
    for n, record in enumerate(data, 1):
        if isinstance(record, dict) and record.get("type") == "relation":
            continue  # the MCP memory server's graph edges say how entities relate, not what to do
        if isinstance(record, dict) and record.get("archived") is True:
            continue
        entry = _record(record, prefix)
        if entry is None:
            raise ValueError(f"{path.name} record {n}: expected a title and clauses, or one of "
                             f"{', '.join(_TEXT)}")
        out.append(entry)
    return out


def _record(record: Any, prefix: str) -> dict[str, Any] | None:
    if isinstance(record, str):
        record = {"text": record}
    if not isinstance(record, dict):
        return None
    title = next((record[k] for k in ("title", "name") if isinstance(record.get(k), str) and record[k].strip()), "")
    raw = record.get("clauses", record.get("observations"))
    if raw is None:
        raw = next((record[k] for k in _TEXT if isinstance(record.get(k), str)), None)
    if isinstance(raw, str):
        raw = raw.splitlines()
    if not isinstance(raw, list):
        return None
    clauses = [" ".join(str(c.get("text", "") if isinstance(c, dict) else c).split()) for c in raw]
    clauses = [c for c in clauses if c]
    if not clauses:
        return None
    title = title or (clauses[0] if len(clauses[0]) <= 80 else clauses[0][:77] + "...")
    own = record.get("key")
    ident = record.get("id") or slug(title if record.get("title") or record.get("name") else "") or _digest(*clauses)
    entry: dict[str, Any] = {"title": title, "clauses": clauses,
                             "key": own if isinstance(own, str) and own.strip() else _key(prefix, str(ident))}
    kind = record.get("kind") or record.get("entityType")
    if isinstance(kind, str) and kind.strip():
        entry["kind"] = kind.strip()
    for name in ("tags", "tools"):
        if isinstance(record.get(name), list):
            entry[name] = [str(x) for x in record[name]]
    meta = record.get("meta") or record.get("metadata")
    if isinstance(meta, dict):
        entry["meta"] = dict(meta)
    return entry


def _key(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8", "replace")).hexdigest()[:12]
