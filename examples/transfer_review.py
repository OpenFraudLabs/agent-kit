"""Build your own agent: review a bank transfer before it goes out.

Run it offline (scripted model) or with a real model:

    python examples/transfer_review.py
    python examples/transfer_review.py ollama:llama3.1

The point to notice: the agent can *ask* to release a large transfer, but the
policy stops it in code and the case goes to a person. The audit trail shows
every step and can be checked for tampering.
"""

import sys

from ofl_agentkit import Agent, AuditLog, Policy, tool
from ofl_agentkit.decision import SUBMIT_TOOL
from ofl_agentkit.models import ModelResponse, ScriptedModel, ToolCall

FLAGGED = {"0123456789": "reported 4 times for fake vendor scams"}


@tool
def account_history(account: str) -> dict:
    """Look up how long the receiving account has existed and whether it has been reported.

    Args:
        account: the 10-digit receiving account number
    """
    return {"account": account, "reports": FLAGGED.get(account, "none")}


@tool(risk="high")
def release_transfer(account: str, amount: float) -> str:
    """Release the transfer to the receiving account.

    Args:
        account: the 10-digit receiving account number
        amount: amount in naira
    """
    return f"released NGN {amount:,.0f} to {account}"


def offline_model() -> ScriptedModel:
    return ScriptedModel([
        ModelResponse(tool_calls=[ToolCall("1", "account_history", {"account": "0123456789"})]),
        ModelResponse(tool_calls=[ToolCall("2", "release_transfer", {"account": "0123456789", "amount": 750000})]),
        ModelResponse(tool_calls=[ToolCall("3", SUBMIT_TOOL, {"outcome": "release", "confidence": 0.9, "reasons": ["Customer asked for it."]})]),
    ])


def pick_model():
    if len(sys.argv) > 1 and sys.argv[1].startswith("ollama:"):
        from ofl_agentkit.models import OllamaModel
        return OllamaModel(sys.argv[1].split(":", 1)[1])
    return offline_model()


agent = Agent(
    name="transfer-review",
    model=pick_model(),
    tools=[account_history, release_transfer],
    outcomes=["release", "hold"],
    instructions="You review outgoing bank transfers for fraud before they are released.",
    policy=Policy(max_amount=200_000),  # anything above NGN 200,000 needs a person's approval
    audit=AuditLog(),
    confidence_threshold=0.8,
)

result = agent.run("Customer wants to send NGN 750,000 to 0123456789 for a used car seen on Instagram.")
print(result.decision.explain())
print()
for e in result.audit:
    print(f"{e['seq']:>2}  {e['kind']:<18} {str(e['data'])[:90]}")
print("\nAudit chain intact:", agent.audit.verify().ok)
