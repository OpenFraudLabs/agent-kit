"""Showcase agent: check a suspicious message, account number, phone number or link.

It works two ways with the same tools, guardrails and audit trail:

* with any AI model (Anthropic, OpenAI, a local model through Ollama), which decides
  which checks to run and writes the explanation; or
* with the built-in ``RulesBrain``, which runs the CheckAm rules and needs no AI
  model, no internet and no API key. Good for tests, demos and low-cost use.

Command line::

    ofl-scamcheck "Your BVN has been blocked. Click gtbank-verify.xyz to update"
    ofl-scamcheck --model ollama:llama3.1 "Send 5k delivery fee to claim your prize"
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Protocol

from ..agent import Agent, HandoverQueue
from ..audit import AuditLog
from ..decision import SUBMIT_TOOL
from ..guardrails import Policy
from ..models.base import Message, ModelResponse, ToolCall
from ..tools import Tool, tool
from . import checkam_rules as rules

INSTRUCTIONS = """You are a scam checker for people in Nigeria, built by OpenFraudLabs.
Check the message you are given. Call extract_entities and check_message first, then lookup_reports for every
account, phone, url and domain found. Decide one outcome: likely_scam, caution, unverified or looks_fine.
Base every reason on what the tools returned. Write reasons in short, plain English a market trader would understand."""

CONFIDENCE = {"likely_scam": 0.85, "caution": 0.7, "unverified": 0.5, "looks_fine": 0.8}


class ReportStore(Protocol):
    def lookup(self, entity_type: str, value: str) -> dict | None: ...


class MemoryReports:
    """Report history kept in memory. Replace with your own database in production."""

    def __init__(self, reports: dict[str, dict] | None = None):
        self.reports = reports or {}

    def lookup(self, entity_type: str, value: str) -> dict | None:
        return self.reports.get(f"{entity_type}:{value}")


def make_tools(store: ReportStore) -> list[Tool]:
    @tool
    def extract_entities(text: str) -> list:
        """Find account numbers, Nigerian phone numbers, links and websites in a message.

        Args:
            text: the message to examine
        """
        return rules.extract(text)

    @tool
    def check_message(text: str) -> dict:
        """Look for common scam wording and risky links, without report history.

        Args:
            text: the message to examine
        """
        v = rules.decide(text, rules.extract(text))
        return {"signals": rules.text_signals(text), "level_from_wording_and_links": v.level, "reasons": v.reasons}

    @tool
    def lookup_reports(entity_type: str, value: str) -> dict:
        """Check whether people have reported an account, phone number, link or website as a scam.

        Args:
            entity_type: one of account, phone, url, domain
            value: the value exactly as extract_entities returned it
        """
        r = store.lookup(entity_type, value)
        return {"entity": f"{entity_type}:{value}", "found": bool(r), **(r or {})}

    return [extract_entities, check_message, lookup_reports]


class RulesBrain:
    """A rule-based stand-in for an AI model. It drives the same agent loop, so every
    check is still guarded and audited, but the decision comes from the CheckAm rules."""

    name = "checkam-rules-v1"

    def complete(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
        task = next(m["content"] for m in messages if m["role"] == "user")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return ModelResponse(model=self.name, tool_calls=[
                ToolCall("c1", "extract_entities", {"text": task}),
                ToolCall("c2", "check_message", {"text": task})])
        done = {m["name"] for m in tool_msgs}
        entities = json.loads(next(m["content"] for m in tool_msgs if m["name"] == "extract_entities"))
        if "lookup_reports" not in done and entities:
            return ModelResponse(model=self.name, tool_calls=[
                ToolCall(f"r{i}", "lookup_reports", {"entity_type": e["type"], "value": e["value"]})
                for i, e in enumerate(entities)])
        risks: dict[str, dict] = {}
        evidence = []
        for m in tool_msgs:
            if m["name"] != "lookup_reports":
                continue
            r = json.loads(m["content"])
            if r.get("found"):
                risks[r["entity"]] = r
                evidence.append({"source": "lookup_reports",
                                 "detail": f"{r['entity']}: {r.get('level')} from {r.get('unique_reporters', 0)} reporters"})
        v = rules.decide(task, entities, risks)
        if entities:
            evidence.insert(0, {"source": "extract_entities",
                                "detail": ", ".join(f"{e['type']} {e['value']}" for e in entities)})
        conf = 0.95 if (v.level == "likely_scam" and v.from_reports) else CONFIDENCE[v.level]
        return ModelResponse(model=self.name, tool_calls=[ToolCall("d1", SUBMIT_TOOL, {
            "outcome": v.level, "confidence": conf, "reasons": v.reasons, "evidence": evidence, "advice": v.advice})])


def build_agent(model=None, store: ReportStore | None = None, audit: AuditLog | None = None,
                handover: HandoverQueue | None = None, confidence_threshold: float = 0.6) -> Agent:
    """A ready scam-check agent. Without a model it uses the offline ``RulesBrain``."""
    return Agent(
        name="scam-check",
        model=model or RulesBrain(),
        tools=make_tools(store or MemoryReports()),
        outcomes=rules.LEVELS,
        instructions=INSTRUCTIONS,
        policy=Policy(allowed_tools={"extract_entities", "check_message", "lookup_reports"}, max_tool_calls=20),
        audit=audit,
        handover=handover,
        confidence_threshold=confidence_threshold,
    )


def _model_from_flag(flag: str | None):
    if not flag:
        return None
    from ..models import AnthropicModel, OllamaModel, OpenAICompatibleModel
    provider, _, name = flag.partition(":")
    if not name:
        raise SystemExit("use --model provider:model-name, e.g. ollama:llama3.1")
    if provider == "ollama":
        return OllamaModel(name)
    if provider == "anthropic":
        return AnthropicModel(name)
    if provider == "openai":
        return OpenAICompatibleModel(name)
    raise SystemExit(f"unknown provider '{provider}': use ollama, anthropic or openai")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ofl-scamcheck", description="Check a suspicious message for scam signs.")
    p.add_argument("message", nargs="*", help="the message (or read from standard input)")
    p.add_argument("--model", help="provider:model, e.g. ollama:llama3.1. Default: offline CheckAm rules")
    p.add_argument("--audit", help="append the audit trail to this JSONL file")
    p.add_argument("--json", action="store_true", help="print the decision and audit trail as JSON")
    a = p.parse_args(argv)
    text = " ".join(a.message) or sys.stdin.read()
    if not text.strip():
        p.error("give a message to check")
    audit = AuditLog(path=a.audit)
    result = build_agent(model=_model_from_flag(a.model), audit=audit).run(text)
    check = audit.verify()
    if a.json:
        print(json.dumps({"decision": result.decision.to_dict(), "audit": result.audit,
                          "audit_intact": check.ok}, indent=2, ensure_ascii=False))
    else:
        print(result.decision.explain())
        print(f"\nAudit trail: {len(result.audit)} events, chain {'intact' if check.ok else 'BROKEN: ' + check.problem}."
              f" Run id {result.run_id}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
