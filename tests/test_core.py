import json

import pytest

from ofl_agentkit import Agent, AuditLog, Policy, redact_text, tool
from ofl_agentkit.decision import SUBMIT_TOOL
from ofl_agentkit.models import ModelError, ModelResponse, ScriptedModel, ToolCall


# ---------------------------------------------------------------- tools
@tool
def get_balance(account: str, include_pending: bool = False) -> dict:
    """Read the balance of an account.

    Args:
        account: the 10-digit account number
        include_pending: add pending transfers
    """
    return {"account": account, "balance": 25000.0}


@tool(requires_approval=False, risk="high")
def send_money(account: str, amount: float) -> str:
    """Send money to an account."""
    return f"sent {amount} to {account}"


def test_tool_schema_from_hints_and_docstring():
    s = get_balance.schema()
    assert s["name"] == "get_balance"
    assert s["description"] == "Read the balance of an account."
    assert s["parameters"]["properties"]["account"] == {"type": "string", "description": "the 10-digit account number"}
    assert s["parameters"]["properties"]["include_pending"]["type"] == "boolean"
    assert s["parameters"]["required"] == ["account"]
    assert send_money.risk == "high"


# ---------------------------------------------------------------- redaction
@pytest.mark.parametrize("raw,hidden", [
    ("my BVN is 22123456789", "22123456789"),
    ("OTP: 482913", "482913"),
    ("card 4111 1111 1111 1111 expires", "4111 1111 1111 1111"),
    ("password = hunter2pass", "hunter2pass"),
])
def test_redaction_hides_secrets(raw, hidden):
    out = redact_text(raw)
    assert hidden not in out and "[REDACTED]" in out


def test_redaction_keeps_ordinary_numbers_and_phones():
    assert redact_text("account 0123456789 and phone 2348031234567") == "account 0123456789 and phone 2348031234567"
    assert "1111" in redact_text("card 4111 1111 1111 1111")  # last four kept for reference


# ---------------------------------------------------------------- audit
def test_audit_chain_verifies_and_detects_tampering(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path=str(path))
    for i in range(3):
        log.record("run1", "step", {"i": i})
    assert log.verify().ok

    reloaded = AuditLog(path=str(path))
    assert reloaded.verify().ok and len(reloaded.events) == 3

    reloaded.events[1].data["i"] = 99  # edit after the fact
    res = reloaded.verify()
    assert not res.ok and res.broken_at == 1 and "changed" in res.problem

    fresh = AuditLog(path=str(path))
    del fresh.events[1]  # delete an event
    assert not fresh.verify().ok


def test_audit_redacts_before_storing():
    log = AuditLog()
    log.record("r", "x", {"note": "customer BVN 22123456789"})
    assert "22123456789" not in json.dumps(log.export())


# ---------------------------------------------------------------- agent loop
def submit(outcome="approve", confidence=0.9, reasons=("ok",)):
    return ModelResponse(tool_calls=[ToolCall("s", SUBMIT_TOOL, {"outcome": outcome, "confidence": confidence,
                                                                   "reasons": list(reasons)})])


def make_agent(steps, **kw):
    return Agent(name="test", model=ScriptedModel(steps), tools=[get_balance, send_money],
                 outcomes=["approve", "decline"], **kw)


def test_confident_decision_is_final_and_audited():
    agent = make_agent([ModelResponse(tool_calls=[ToolCall("1", "get_balance", {"account": "0123456789"})]), submit()])
    res = agent.run("Can this customer afford a 10,000 loan?")
    assert res.decision.outcome == "approve" and not res.needs_human
    kinds = [e["kind"] for e in res.audit]
    assert kinds == ["run_started", "model_reply", "tool_result", "model_reply", "decision", "run_finished"]
    assert agent.audit.verify().ok


def test_low_confidence_goes_to_a_person():
    agent = make_agent([submit(confidence=0.4)])
    res = agent.run("task")
    assert res.needs_human and "below" in res.decision.handover_reason
    assert len(agent.handover.items) == 1


def test_outcome_that_always_needs_review():
    agent = make_agent([submit(outcome="decline", confidence=0.99)], human_review_outcomes={"decline"})
    assert agent.run("task").needs_human


def test_amount_over_limit_without_approver_hands_over_and_never_runs_tool():
    ran = []

    @tool
    def pay(account: str, amount: float) -> str:
        """Pay out."""
        ran.append(amount)
        return "paid"

    agent = Agent(name="t", model=ScriptedModel([ModelResponse(tool_calls=[ToolCall("1", "pay", {"account": "1", "amount": 900000})])]),
                  tools=[pay], outcomes=["done"], policy=Policy(max_amount=50000))
    res = agent.run("pay the vendor")
    assert res.needs_human and ran == []
    assert "approval_denied" in [e["kind"] for e in res.audit]


def test_approver_can_allow_a_guarded_tool():
    agent = Agent(name="t", model=ScriptedModel([
        ModelResponse(tool_calls=[ToolCall("1", "send_money", {"account": "1", "amount": 900000})]),
        ModelResponse(tool_calls=[ToolCall("s", SUBMIT_TOOL, {"outcome": "done", "confidence": 1, "reasons": ["paid"]})])]),
        tools=[send_money], outcomes=["done"], policy=Policy(max_amount=50000), approver=lambda t, a, why: True)
    res = agent.run("pay")
    kinds = [e["kind"] for e in res.audit]
    assert "approval_granted" in kinds and "tool_result" in kinds and not res.needs_human


def test_disallowed_tool_is_refused_in_code():
    agent = make_agent([ModelResponse(tool_calls=[ToolCall("1", "send_money", {"account": "1", "amount": 5})]), submit()],
                       policy=Policy(allowed_tools={"get_balance"}))
    res = agent.run("task")
    refused = [e for e in res.audit if e["kind"] == "tool_refused"]
    assert refused and "not allowed" in refused[0]["data"]["reason"]


def test_invalid_decision_is_sent_back_then_accepted():
    agent = make_agent([submit(outcome="maybe"), submit()])
    res = agent.run("task")
    assert res.decision.outcome == "approve"
    assert any(e["kind"] == "decision_rejected" for e in res.audit)


def test_no_decision_after_max_steps_hands_over():
    loop = ModelResponse(tool_calls=[ToolCall("1", "get_balance", {"account": "1"})])
    agent = make_agent([loop] * 5, max_steps=3)
    res = agent.run("task")
    assert res.needs_human and res.decision.outcome == "refer_to_human"


def test_model_failure_hands_over():
    def boom(_):
        raise ModelError("connection refused")
    res = make_agent([boom]).run("task")
    assert res.needs_human and "could not be reached" in res.decision.reasons[0]


def test_failing_tool_does_not_crash_the_run():
    @tool
    def flaky() -> str:
        """Always fails."""
        raise RuntimeError("database down")

    agent = Agent(name="t", model=ScriptedModel([ModelResponse(tool_calls=[ToolCall("1", "flaky", {})]), submit()]),
                  tools=[flaky], outcomes=["approve"])
    res = agent.run("task")
    assert any(e["kind"] == "tool_error" for e in res.audit) and res.decision.outcome == "approve"


def test_customer_secrets_are_not_sent_to_the_model():
    seen = []

    def capture(messages):
        seen.extend(m["content"] for m in messages)
        return submit()

    make_agent([capture]).run("Customer BVN 22123456789 wants a loan")
    assert not any("22123456789" in c for c in seen)


def test_text_answer_is_nudged_to_a_decision():
    agent = make_agent([ModelResponse(text="I think approve"), submit()])
    res = agent.run("task")
    assert res.decision.outcome == "approve"


def test_redaction_leaves_plain_words_after_pin():
    assert redact_text("enter your PIN below") == "enter your PIN below"
