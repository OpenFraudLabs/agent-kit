"""The model interface. Any AI model works if it can be wrapped in :class:`Model`.

The kit keeps one simple message format and each adapter translates it for its
provider, so swapping Anthropic, OpenAI or a local open model is one line.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    raw: Any = None


# Messages use one shape everywhere:
#   {"role": "system" | "user" | "assistant" | "tool", "content": str,
#    "tool_calls": [ToolCall, ...]      (assistant only)
#    "tool_call_id": str, "name": str}  (tool only)
Message = dict


class Model(Protocol):
    name: str

    def complete(self, messages: list[Message], tools: list[dict]) -> ModelResponse: ...


Transport = Callable[[str, dict, dict], dict]


class ModelError(RuntimeError):
    pass


def http_post(url: str, headers: dict, body: dict, timeout: float = 120.0) -> dict:
    """POST JSON and return the JSON reply. Uses only the standard library."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise ModelError(f"{url} returned {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise ModelError(f"could not reach {url}: {e.reason}") from None


class ScriptedModel:
    """A model that plays back fixed replies. For tests, demos and offline runs.

    Each step is a :class:`ModelResponse` or a function ``(messages) -> ModelResponse``.
    """

    name = "scripted"

    def __init__(self, steps: list[ModelResponse | Callable[[list[Message]], ModelResponse]]):
        self.steps = list(steps)
        self.calls = 0

    def complete(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
        if self.calls >= len(self.steps):
            return ModelResponse(text="(no more scripted steps)", model=self.name)
        step = self.steps[self.calls]
        self.calls += 1
        return step(messages) if callable(step) else step
