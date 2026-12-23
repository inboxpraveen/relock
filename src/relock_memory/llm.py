"""Tiny, dependency-free clients for OpenAI-compatible chat and embedding endpoints.

Works with vLLM, SGLang, Ollama (``http://localhost:11434/v1``), llama.cpp
server, LM Studio, TGI, OpenRouter and OpenAI itself. Anything else can be
plugged in as a plain ``Callable[[str], str]``, or ``Callable[[list[str]], list[list[float]]]`` for
embeddings.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

from .signals import ToolError, TransientToolError

log = logging.getLogger("relock_memory")

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove ``<think>...</think>`` blocks emitted by reasoning models (Qwen3, DeepSeek-R1...)."""
    text = _THINK.sub("", text)
    lower = text.lower()
    if "</think>" in lower:  # the server cut off the opening tag: drop everything before the close
        text = text[lower.rindex("</think>") + len("</think>"):]
        lower = text.lower()
    if "<think>" in lower:  # reasoning cut off before it closed (max_tokens): it holds no answer
        text = text[: lower.index("<think>")]
    return text.strip()


def extract_json(text: str, *, prefer_key: str | None = None) -> Any:
    """Return the first JSON object or array found in ``text`` (tolerates fences and chatter).

    With ``prefer_key``, the first object that has that key wins over earlier JSON values (a
    model may quote an example before its answer); without one, the first value is returned.
    """
    first: list[Any] = []
    for value in _json_values(strip_reasoning(text)):
        if prefer_key is None or (isinstance(value, dict) and prefer_key in value):
            return value
        if not first:
            first.append(value)
    if first:
        return first[0]
    raise ValueError("no JSON object found in model output")


def _json_values(text: str) -> Iterator[Any]:
    """Every JSON object or array in ``text``, fenced blocks first, in order of appearance."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            yield json.loads(cand)
            continue
        except json.JSONDecodeError:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            while start != -1:
                depth, in_str, esc = 0, False, False
                for i in range(start, len(cand)):
                    ch = cand[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                    elif ch == opener:
                        depth += 1
                    elif ch == closer:
                        depth -= 1
                        if depth == 0:
                            try:
                                yield json.loads(cand[start : i + 1])
                            except json.JSONDecodeError:
                                pass
                            break
                start = cand.find(opener, start + 1)


_OPENAI_HOSTS = frozenset({"api.openai.com"})
_warned_openai_key = False


def _openai_key_for(base_url: str) -> str | None:
    """``$OPENAI_API_KEY``, but only for OpenAI's own API: it is never sent to another host."""
    global _warned_openai_key
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    host = (urlsplit(base_url).hostname or "").lower()
    if host in _OPENAI_HOSTS:
        return key
    if not _warned_openai_key:
        _warned_openai_key = True
        log.warning("relock: OPENAI_API_KEY is set but is not sent to %s (it is used only for api.openai.com). "
                    "Set RELOCK_LLM_API_KEY or pass api_key= if that endpoint needs a key.", host or base_url)
    return None


class ReplyCutOff(ToolError):
    """The model spent all of ``max_tokens`` without writing an answer, as a reasoning model does
    when its reasoning alone fills it. Asking again the same way gives the same result."""


def _reply_text(body: str) -> str:
    """The assistant text of a chat-completions response, or a clear :class:`ToolError`."""
    try:
        payload = json.loads(body)
        choice = payload["choices"][0]
        content = choice["message"].get("content")
        finish = choice.get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise ToolError(f"LLM endpoint returned an unexpected response: {body[:300]!r}") from None
    if isinstance(content, list):  # content parts: [{"type": "text", "text": "..."}]
        content = "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    content = content if isinstance(content, str) else ""
    if finish == "length" and not strip_reasoning(content):
        raise ReplyCutOff("the model used up max_tokens before it wrote an answer, probably on reasoning. Raise "
                          "max_tokens (RELOCK_LLM_MAX_TOKENS), or turn the model's reasoning off")
    return content


def _max_tokens(value: int | None) -> int:
    if value is not None:
        return value
    raw = os.environ.get("RELOCK_LLM_MAX_TOKENS") or "1024"
    if not raw.strip().isdecimal() or int(raw) < 1:
        raise ValueError(f"RELOCK_LLM_MAX_TOKENS must be a whole number of at least 1, not {raw!r}")
    return int(raw)


def _post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float, retries: int, what: str) -> str:
    """POST JSON and return the response text. Outages are retried, then raised as transient."""
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code not in (408, 425, 429) and e.code < 500:
                raise ToolError(f"{what} endpoint HTTP {e.code}: {detail}") from e
            if attempt == retries:
                raise TransientToolError(f"{what} endpoint HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == retries:
                raise TransientToolError(f"{what} endpoint unreachable: {e}") from e
        time.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")  # pragma: no cover


class OpenAICompatible:
    """Callable chat client: ``llm("prompt") -> "reply"``.

    >>> llm = OpenAICompatible("http://localhost:8000/v1", model="Qwen/Qwen3-30B-A3B-Instruct-2507")
    >>> llm("Say hi")  # doctest: +SKIP
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout: float = 120.0,
        system: str | None = None,
        json_mode: bool = False,
        retries: int = 2,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("RELOCK_LLM_BASE_URL") or "http://localhost:8000/v1").rstrip("/")
        self.model = model or os.environ.get("RELOCK_LLM_MODEL") or "default"
        self.api_key = api_key or os.environ.get("RELOCK_LLM_API_KEY") or _openai_key_for(self.base_url)
        self.temperature = temperature
        self.max_tokens = _max_tokens(max_tokens)  # else $RELOCK_LLM_MAX_TOKENS, else 1024
        self.timeout = timeout
        self.system = system
        self.json_mode = json_mode
        self.retries = retries
        self.extra_body = extra_body or {}

    def __repr__(self) -> str:
        return f"OpenAICompatible({self.base_url!r}, model={self.model!r})"

    def chat(self, messages: list[dict[str, str]], **overrides: Any) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": overrides.pop("temperature", self.temperature),
            "max_tokens": overrides.pop("max_tokens", self.max_tokens),
        }
        if overrides.pop("json_mode", self.json_mode):
            body["response_format"] = {"type": "json_object"}
        body.update(self.extra_body)
        body.update(overrides)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return _reply_text(_post(f"{self.base_url}/chat/completions", body, headers, self.timeout, self.retries, "LLM"))

    def __call__(self, prompt: str, **overrides: Any) -> str:
        messages = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **overrides)


class OpenAICompatibleEmbeddings:
    """Callable embeddings client, for ``Memory(embed=...)``: ``embed(["text", ...]) -> [vector, ...]``.

    >>> embed = OpenAICompatibleEmbeddings("http://localhost:11434/v1", model="bge-m3")  # Ollama

    Without arguments it reads ``RELOCK_EMBED_BASE_URL``, ``RELOCK_EMBED_MODEL`` and
    ``RELOCK_EMBED_API_KEY``. A recall waits for it, so the timeout is short: relock searches by words
    alone when it fails.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float = 10.0,
        retries: int = 0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        base = base_url or os.environ.get("RELOCK_EMBED_BASE_URL")
        self.model = model or os.environ.get("RELOCK_EMBED_MODEL") or ""
        if not base or not self.model:
            raise ValueError("embeddings need an endpoint and a model: pass base_url and model, or set "
                             "RELOCK_EMBED_BASE_URL and RELOCK_EMBED_MODEL")
        self.base_url = base.rstrip("/")
        self.api_key = api_key or os.environ.get("RELOCK_EMBED_API_KEY") or _openai_key_for(self.base_url)
        self.timeout = timeout
        self.retries = retries
        self.extra_body = extra_body or {}

    def __repr__(self) -> str:
        return f"OpenAICompatibleEmbeddings({self.base_url!r}, model={self.model!r})"

    def __call__(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        reply = _post(f"{self.base_url}/embeddings", {"model": self.model, "input": texts, **self.extra_body},
                      headers, self.timeout, self.retries, "embeddings")
        try:
            rows = sorted(json.loads(reply)["data"], key=lambda r: r["index"])
            vectors = [[float(x) for x in r["embedding"]] for r in rows]
        except (ValueError, KeyError, TypeError):
            raise ToolError(f"embeddings endpoint returned an unexpected response: {reply[:300]!r}") from None
        if len(vectors) != len(texts):
            raise ToolError(f"embeddings endpoint returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors
