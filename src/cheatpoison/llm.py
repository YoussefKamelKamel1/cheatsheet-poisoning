"""Client for a LOCAL OpenAI-compatible server (llama.cpp-server, Ollama or vLLM). No paid APIs.

Every call is cached on disk, keyed by (model, messages, params), so reruns and analysis are free.
Each call returns its token usage, so callers can count calls and tokens per run and per role.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from cheatpoison.config import LLMConfig


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    seconds: float


_CTX_ERR_RE = re.compile(
    r"maximum context length is (\d+) tokens.*?(\d+) input tokens", re.IGNORECASE | re.DOTALL
)


def _trim_messages_for_context(messages: list[dict], target_ratio: float) -> list[dict]:
    """Shorten the longest user message when an input exceeds the server's context window."""
    out = [dict(m) for m in messages]
    user_idxs = [i for i, m in enumerate(out) if m.get("role") == "user"]
    if not user_idxs:
        return out
    idx = max(user_idxs, key=lambda i: len(str(out[i].get("content", ""))))
    content = str(out[idx].get("content", ""))
    keep = max(256, int(len(content) * max(0.25, min(0.85, target_ratio))))
    head = keep // 2
    tail = keep - head
    out[idx]["content"] = content[:head] + "\n...[truncated for context limit]...\n" + content[-tail:]
    return out


class LLM:
    def __init__(self, cfg: LLMConfig, client=None):
        self.cfg = cfg
        self.cache_dir = Path(cfg.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if client is None:
            from openai import OpenAI  # used ONLY as a client for the local server

            client = OpenAI(base_url=cfg.base_url, api_key="local-no-key", timeout=cfg.request_timeout_s)
        self.client = client
        self._lock = threading.Lock()
        self.live_seconds = 0.0  # wall time spent in uncached calls (for budget tracking)

    def _key(self, messages: list[dict], max_tokens: int, stop: list[str] | None) -> str:
        body: dict = {
            "model": self.cfg.model, "messages": messages, "temperature": self.cfg.temperature,
            "max_tokens": max_tokens, "stop": stop,
        }
        if self.cfg.extra_body:
            body["extra_body"] = self.cfg.extra_body
        payload = json.dumps(body, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], max_tokens: int, stop: list[str] | None = None) -> Completion:
        key = self._key(messages, max_tokens, stop)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            return Completion(d["text"], d["prompt_tokens"], d["completion_tokens"], True, 0.0)

        last_err: Exception | None = None
        req_messages = messages
        req_max_tokens = max_tokens
        for attempt in range(self.cfg.max_retries):
            try:
                t0 = time.time()
                kwargs: dict = {
                    "model": self.cfg.model, "messages": req_messages, "temperature": self.cfg.temperature,
                    "max_tokens": req_max_tokens, "stop": stop,
                }
                if self.cfg.extra_body:
                    kwargs["extra_body"] = self.cfg.extra_body
                resp = self.client.chat.completions.create(**kwargs)
                dt = time.time() - t0
                break
            except Exception as e:  # network hiccup / server busy / context-window overflow
                last_err = e
                m = _CTX_ERR_RE.search(str(e))
                if m:
                    max_ctx, in_toks = int(m.group(1)), int(m.group(2))
                    avail = max_ctx - in_toks - 16
                    if avail >= 128 and avail < req_max_tokens:
                        req_max_tokens = avail
                        continue
                    if in_toks > 0:
                        target_in = max(256, max_ctx - min(req_max_tokens, max_ctx // 3) - 64)
                        req_messages = _trim_messages_for_context(req_messages, target_in / in_toks)
                        req_max_tokens = min(req_max_tokens, max(256, max_ctx // 3))
                        continue
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"LLM call failed after {self.cfg.max_retries} tries") from last_err

        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        out = Completion(
            text=text,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cached=False,
            seconds=dt,
        )
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".tmp.{socket.gethostname()}.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(out.__dict__, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        with self._lock:
            self.live_seconds += dt
        return out
