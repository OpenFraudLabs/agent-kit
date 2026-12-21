"""The structured decision every agent ends with.

An agent never finishes with free text alone. It submits a :class:`Decision`:
the outcome, how confident it is, the reasons in plain language and the
evidence behind each reason. That is what makes the result explainable and
reviewable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

SUBMIT_TOOL = "submit_decision"


@dataclass
class Evidence:
    source: str  # the tool or data source, e.g. "check_links"
    detail: str  # what it showed


@dataclass
class Decision:
    outcome: str
    confidence: float
    reasons: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    advice: str = ""
    needs_human: bool = False
    handover_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def explain(self) -> str:
        """A plain-language explanation for the customer or the reviewer."""
        pct = round(self.confidence * 100)
        lines = [f"Outcome: {self.outcome} (confidence {pct}%)"]
        if self.reasons:
            lines.append("Why:")
            lines += [f"  - {r}" for r in self.reasons]
        if self.evidence:
            lines.append("Evidence:")
            lines += [f"  - [{e.source}] {e.detail}" for e in self.evidence]
        if self.advice:
            lines.append(f"What to do: {self.advice}")
        if self.needs_human:
            lines.append(f"Sent to a person for review: {self.handover_reason}")
        return "\n".join(lines)


def submit_schema(outcomes: list[str]) -> dict:
    """The tool the model calls to finish. Outcomes are fixed by the agent author."""
    return {
        "name": SUBMIT_TOOL,
        "description": "Finish the task with your decision. Give your confidence honestly; low confidence sends the case to a person.",
        "parameters": {
            "type": "object",
            "properties": {
                "outcome": {"type": "string", "enum": outcomes},
                "confidence": {"type": "number", "description": "0 to 1. How sure you are, based only on the evidence gathered."},
                "reasons": {"type": "array", "items": {"type": "string"}, "description": "Plain-language reasons, one per line."},
                "evidence": {"type": "array", "items": {"type": "object", "properties": {
                    "source": {"type": "string"}, "detail": {"type": "string"}}, "required": ["source", "detail"]}},
                "advice": {"type": "string", "description": "What the customer or reviewer should do next."},
            },
            "required": ["outcome", "confidence", "reasons"],
        },
    }


class DecisionError(ValueError):
    pass


def parse_decision(args: dict, outcomes: list[str]) -> Decision:
    outcome = args.get("outcome")
    if outcome not in outcomes:
        raise DecisionError(f"outcome must be one of {outcomes}, got {outcome!r}")
    try:
        confidence = float(args.get("confidence"))
    except (TypeError, ValueError):
        raise DecisionError("confidence must be a number between 0 and 1") from None
    if not 0.0 <= confidence <= 1.0:
        raise DecisionError("confidence must be between 0 and 1")
    reasons = [str(r) for r in (args.get("reasons") or []) if str(r).strip()]
    if not reasons:
        raise DecisionError("give at least one reason")
    evidence = []
    for e in args.get("evidence") or []:
        if isinstance(e, dict) and e.get("detail"):
            evidence.append(Evidence(source=str(e.get("source", "")), detail=str(e["detail"])))
    return Decision(outcome=outcome, confidence=confidence, reasons=reasons, evidence=evidence,
                    advice=str(args.get("advice") or ""))
