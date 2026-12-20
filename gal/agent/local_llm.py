"""Run the catalysis agent on a free, open-weights LLM served locally.

:class:`OpenAICompatibleClient` talks to any server with an OpenAI-style
``/v1/chat/completions`` endpoint and tool calling: Ollama, llama.cpp's
``llama-server``, vLLM or LM Studio.  It exposes the one method the agent
loop uses, ``client.messages.create(...)``, with the Anthropic Messages
request and response shapes, so :class:`~gal.agent.loop.CatalysisAgent`
runs unchanged.

Quick start, with the weights downloaded from Hugging Face by Ollama
(https://ollama.com)::

    OLLAMA_CONTEXT_LENGTH=32768 ollama serve          # tool results need a long context
    ollama pull hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M  # ~5.7 GB, open weights
    gal agent --oxide CeO2 --local --model hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M --out runs/ceo2_local

or with llama.cpp (``llama-server -hf unsloth/Qwen3.5-9B-GGUF:Q4_K_M --jinja -c 32768``)
and ``--base-url http://localhost:8080/v1``.

Only the Python standard library is used, so nothing extra is installed.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Any

DEFAULT_LOCAL_URL = os.environ.get("GAL_LLM_BASE_URL", "http://localhost:11434/v1")
DEFAULT_LOCAL_MODEL = os.environ.get("GAL_LOCAL_MODEL", "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M")

_THINK = re.compile(r"<think>.*?</think>", re.S)


class OpenAICompatibleClient:
    """Anthropic-shaped facade over an OpenAI-compatible chat-completions server."""

    def __init__(self, base_url: str = DEFAULT_LOCAL_URL, api_key: str | None = None, timeout: float = 600.0,
                 temperature: float = 0.2, thinking: bool = False) -> None:
        """``thinking=False`` asks Qwen3-style models to skip their long reasoning block
        (``chat_template_kwargs.enable_thinking``, honoured by llama.cpp, vLLM and SGLang;
        servers that do not know it ignore it).  The Hugging Face router reads its token
        from ``HF_TOKEN`` if ``GAL_LLM_API_KEY`` is unset."""
        self.base_url = base_url.rstrip("/")
        if api_key is None:
            api_key = os.environ.get("GAL_LLM_API_KEY") or (
                os.environ.get("HF_TOKEN", "") if "huggingface.co" in self.base_url else "")
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.thinking = thinking
        self.messages = self  # so the agent can call client.messages.create(...)

    # ------------------------------------------------------------------
    def create(self, model: str, max_tokens: int, system: str, tools: list[dict], messages: list[dict],
               **_: Any) -> SimpleNamespace:
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "messages": to_openai_messages(system, messages),
            "tools": to_openai_tools(tools),
            "tool_choice": "auto",
        }
        if not self.thinking and "huggingface.co" not in self.base_url:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        data = self._post("/chat/completions", payload)
        return from_openai_response(data)

    def _post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            hint = ""
            if exc.code == 404 and "model" in body.lower():
                hint = f" (is the model pulled? try: ollama pull {payload.get('model')})"
            raise RuntimeError(f"LLM server returned HTTP {exc.code}: {body}{hint}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"cannot reach the LLM server at {self.base_url} ({exc.reason}); "
                               "start it first, e.g. `ollama serve`") from exc


# ----------------------------------------------------------------------
# format conversion
# ----------------------------------------------------------------------
def to_openai_tools(tools: list[dict]) -> list[dict]:
    """Anthropic tool schemas -> OpenAI function tools."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t.get("input_schema", {"type": "object"})}}
            for t in tools]


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Anthropic message list (text, tool_use, tool_result blocks) -> OpenAI chat messages."""
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    for message in messages:
        role, content = message["role"], message["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                     for b in content if b.get("type") == "tool_use"]
            entry: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        texts = []
        for block in content:
            if block.get("type") == "tool_result":
                body = block.get("content", "")
                if not isinstance(body, str):
                    body = json.dumps(body, default=str)
                if block.get("is_error"):
                    body = "ERROR: " + body
                out.append({"role": "tool", "tool_call_id": block["tool_use_id"], "content": body})
            elif block.get("type") == "text":
                texts.append(block.get("text", ""))
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
    return out


def from_openai_response(data: dict) -> SimpleNamespace:
    """OpenAI chat-completion response -> Anthropic-shaped response (content blocks + stop_reason)."""
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM server returned no choices: {str(data)[:300]}")
    choice = choices[0]
    message = choice.get("message") or {}
    blocks: list[SimpleNamespace] = []
    text = _THINK.sub("", message.get("content") or "").strip()
    if text:
        blocks.append(SimpleNamespace(type="text", text=text))
    for n, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        raw = function.get("arguments")
        if isinstance(raw, dict):
            arguments = raw
        else:
            try:
                arguments = json.loads(raw or "{}")
            except json.JSONDecodeError:
                # handed to the tool, which fails with a readable error the model can correct
                arguments = {"_unparsed_arguments": raw}
        if not isinstance(arguments, dict):
            arguments = {"_unparsed_arguments": raw}
        blocks.append(SimpleNamespace(type="tool_use", id=call.get("id") or f"call_{n}",
                                      name=function.get("name", ""), input=arguments))
    has_calls = any(b.type == "tool_use" for b in blocks)
    finish = choice.get("finish_reason")
    stop_reason = "tool_use" if has_calls else ("max_tokens" if finish == "length" else "end_turn")
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)
