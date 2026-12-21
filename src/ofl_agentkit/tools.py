"""Tools: plain Python functions the agent may call.

Decorate a function with ``@tool`` and the kit builds the JSON schema the model
needs from its type hints and docstring. Mark tools that move money or change
records with ``requires_approval=True`` so a person (or your approval service)
must say yes before they run.
"""

from __future__ import annotations

import inspect
import typing
from dataclasses import dataclass, field
from typing import Any, Callable

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict = field(default_factory=dict)
    requires_approval: bool = False
    risk: str = "low"  # low | medium | high, recorded in the audit trail

    def schema(self) -> dict:
        """The tool description sent to the model."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def __call__(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


def _json_type(annotation: Any) -> dict:
    origin = typing.get_origin(annotation)
    if origin is typing.Union or str(origin) == "types.UnionType":
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(args[0]) if args else {"type": "string"}
    if origin in (list, tuple):
        args = typing.get_args(annotation)
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin is dict:
        return {"type": "object"}
    if origin is typing.Literal:
        values = list(typing.get_args(annotation))
        return {"type": _JSON_TYPES.get(type(values[0]), "string"), "enum": values}
    return {"type": _JSON_TYPES.get(annotation, "string")}


def _param_docs(doc: str) -> dict[str, str]:
    """Read ``name: description`` lines under an ``Args:`` heading."""
    out: dict[str, str] = {}
    in_args = False
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args:
            if not stripped:
                break
            if ":" in stripped:
                name, text = stripped.split(":", 1)
                out[name.strip().split(" ")[0]] = text.strip()
    return out


def tool(func: Callable | None = None, *, name: str | None = None, requires_approval: bool = False, risk: str = "low"):
    """Turn a function into a :class:`Tool`. Usable as ``@tool`` or ``@tool(requires_approval=True)``."""

    def wrap(f: Callable) -> Tool:
        doc = inspect.getdoc(f) or ""
        summary = doc.split("\n\n")[0].strip() or f.__name__.replace("_", " ")
        hints = typing.get_type_hints(f)
        notes = _param_docs(doc)
        props: dict[str, dict] = {}
        required: list[str] = []
        for pname, param in inspect.signature(f).parameters.items():
            spec = _json_type(hints.get(pname, str))
            if pname in notes:
                spec["description"] = notes[pname]
            props[pname] = spec
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        params = {"type": "object", "properties": props, "required": required}
        return Tool(name=name or f.__name__, description=summary, func=f, parameters=params,
                    requires_approval=requires_approval, risk=risk)

    return wrap(func) if func is not None else wrap
