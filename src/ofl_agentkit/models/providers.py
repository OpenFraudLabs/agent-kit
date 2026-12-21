"""Adapters for common model providers. No extra packages needed.

API keys are read from the environment by default and are never written to the
audit trail.
"""

from __future__ import annotations

import json
import os

from .base import Message, ModelError, ModelResponse, ToolCall, Transport, http_post


def _openai_messages(messages: list[Message]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class OpenAICompatibleModel:
    """Any server that speaks the OpenAI chat completions format (OpenAI, and many hosts of open models)."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 api_key_env: str = "OPENAI_API_KEY", temperature: float = 0.0, transport: Transport = http_post):
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        self.temperature = temperature
        self.transport = transport

    def complete(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
        body = {"model": self.name, "messages": _openai_messages(messages), "temperature": self.temperature}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = self.transport(f"{self.base_url}/chat/completions", headers, body)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ModelError(f"unexpected reply: {str(data)[:300]}") from None
        calls = []
        for c in msg.get("tool_calls") or []:
            raw = c["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = {"_unparsed": raw}
            calls.append(ToolCall(id=c.get("id", ""), name=c["function"]["name"], arguments=args))
        return ModelResponse(text=msg.get("content") or "", tool_calls=calls, model=data.get("model", self.name), raw=data)


class OllamaModel:
    """A free model running on your own computer with Ollama (https://ollama.com). Nothing leaves the machine."""

    def __init__(self, model: str, host: str = "http://localhost:11434", temperature: float = 0.0,
                 transport: Transport = http_post):
        self.name = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.transport = transport

    def complete(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
        msgs = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "content": m["content"], "tool_name": m.get("name", "")})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        body = {"model": self.name, "messages": msgs, "stream": False, "options": {"temperature": self.temperature}}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        data = self.transport(f"{self.host}/api/chat", {}, body)
        msg = data.get("message") or {}
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_unparsed": args}
            calls.append(ToolCall(id=f"call_{i}", name=fn.get("name", ""), arguments=args))
        return ModelResponse(text=msg.get("content") or "", tool_calls=calls, model=data.get("model", self.name), raw=data)


class AnthropicModel:
    """Models served through the Anthropic Messages API. Pass the model name you want to use."""

    def __init__(self, model: str, api_key: str | None = None, api_key_env: str = "ANTHROPIC_API_KEY",
                 max_tokens: int = 1024, temperature: float = 0.0,
                 base_url: str = "https://api.anthropic.com/v1", transport: Transport = http_post):
        self.name = model
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    def complete(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        conv: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m.get("tool_calls") or []]
                conv.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if conv and conv[-1]["role"] == "user" and isinstance(conv[-1]["content"], list) \
                        and conv[-1]["content"] and conv[-1]["content"][0].get("type") == "tool_result":
                    conv[-1]["content"].append(block)  # results of parallel calls go in one turn
                else:
                    conv.append({"role": "user", "content": [block]})
            else:
                conv.append({"role": "user", "content": m["content"]})
        body = {"model": self.name, "max_tokens": self.max_tokens, "temperature": self.temperature, "messages": conv}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        data = self.transport(f"{self.base_url}/messages", headers, body)
        if not isinstance(data, dict) or "content" not in data:
            raise ModelError(f"unexpected reply: {str(data)[:300]}")
        text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        calls = [ToolCall(id=b["id"], name=b["name"], arguments=b.get("input") or {})
                 for b in data["content"] if b.get("type") == "tool_use"]
        return ModelResponse(text=text, tool_calls=calls, model=data.get("model", self.name), raw=data)
