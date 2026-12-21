"""Guardrails: rules the agent cannot talk its way around.

A :class:`Policy` is checked in code before every tool call, so a model that is
confused, or tricked by text inside a message, still cannot exceed its limits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .tools import Tool


@dataclass
class Check:
    allowed: bool
    needs_approval: bool = False
    reason: str = ""


@dataclass
class Policy:
    allowed_tools: set[str] | None = None  # None = every registered tool
    approval_tools: set[str] = field(default_factory=set)  # always ask a person first
    max_amount: float | None = None  # largest amount any tool may move without approval
    amount_fields: tuple[str, ...] = ("amount", "value", "sum")
    blocked_patterns: list[str] = field(default_factory=list)  # regexes that must never appear in tool arguments
    max_tool_calls: int = 20
    custom: list[Callable[[Tool, dict], Check | None]] = field(default_factory=list)

    def check(self, t: Tool, args: dict, calls_so_far: int) -> Check:
        if calls_so_far >= self.max_tool_calls:
            return Check(False, reason=f"the agent reached its limit of {self.max_tool_calls} tool calls")
        if self.allowed_tools is not None and t.name not in self.allowed_tools:
            return Check(False, reason=f"the tool '{t.name}' is not allowed for this agent")
        text = _flatten(args)
        for pat in self.blocked_patterns:
            if re.search(pat, text, re.I):
                return Check(False, reason=f"the request contains data this agent may not send ({pat})")
        for rule in self.custom:
            res = rule(t, args)
            if res is not None and (not res.allowed or res.needs_approval):
                return res
        if t.requires_approval or t.name in self.approval_tools:
            return Check(True, needs_approval=True, reason=f"'{t.name}' always needs approval")
        if self.max_amount is not None:
            for f in self.amount_fields:
                if f in args:
                    try:
                        amt = float(args[f])
                    except (TypeError, ValueError):
                        return Check(False, reason=f"'{f}' is not a number")
                    if amt > self.max_amount:
                        return Check(True, needs_approval=True,
                                     reason=f"{f} {amt:,.2f} is above the limit of {self.max_amount:,.2f}")
        return Check(True)


def _flatten(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_flatten(v) for v in value)
    return str(value)
