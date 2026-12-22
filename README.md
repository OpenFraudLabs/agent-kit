# OpenFraudLabs Agent Kit

[![tests](https://github.com/OpenFraudLabs/agent-kit/actions/workflows/tests.yml/badge.svg)](https://github.com/OpenFraudLabs/agent-kit/actions/workflows/tests.yml)

**Build AI agents for money decisions that a bank, an auditor or a regulator can trust.**

Most agent frameworks help an AI get a task done. This kit is about proving *why* each step was taken. Every agent built with it:

1. **Explains each decision** in plain language, with the evidence behind every reason.
2. **Keeps a tamper-evident audit trail.** Every model reply, tool call and decision is hash-chained like a ledger, so an edited or deleted record is caught.
3. **Knows when it is unsure** and hands the case to a person instead of guessing.
4. **Obeys guardrails in code.** Spending limits, approval steps and blocked data are checked before a tool runs, so a confused or tricked model cannot get around them.
5. **Keeps customer secrets out of logs and prompts.** BVN, NIN, card numbers, one-time codes and passwords are masked by default.
6. **Works with any model:** Anthropic, OpenAI, or a free open model on your own computer through [Ollama](https://ollama.com). No extra Python packages are needed.

Made by [OpenFraudLabs](https://openfraudlabs.com), the team behind CheckAm, the WhatsApp scam checker.

> Status: early release (0.1). The interfaces may still change. Feedback and contributions are welcome.

## Install

```bash
pip install openfraudlabs-agent-kit
```

Until the first release is on PyPI, install from source:

```bash
git clone https://github.com/OpenFraudLabs/agent-kit
cd agent-kit
pip install -e ".[dev]"
```

Python 3.10 or newer. No other dependencies.

## Try it in 30 seconds

The scam-check agent runs fully offline with the CheckAm rules: no AI model, no API key, no internet.

```bash
ofl-scamcheck "Dear customer your BVN has been restricted. Click https://gtbank-verify.xyz/login to verify within 24 hours"
```

```text
Outcome: likely_scam (confidence 85%)
Why:
  - The link gtbank-verify.xyz uses the name "gtbank" but is not its official website.
  - It asks for your BVN, NIN, PIN, OTP or card details. Banks and government agencies never ask for these by message.
Evidence:
  - [extract_entities] url gtbank-verify.xyz/login, domain gtbank-verify.xyz
What to do: Do not click, reply or send money. Block the sender. If you already paid, call your bank right away.

Audit trail: 10 events, chain intact.
```

Use a real AI model instead, with the same tools, guardrails and audit trail:

```bash
ofl-scamcheck --model ollama:llama3.1 "Send 5k delivery fee to claim your prize"
ofl-scamcheck --model anthropic:<model-name> "..."   # reads ANTHROPIC_API_KEY
ofl-scamcheck --model openai:<model-name> "..."      # reads OPENAI_API_KEY
```

## Build your own agent

```python
from ofl_agentkit import Agent, AuditLog, Policy, tool
from ofl_agentkit.models import OllamaModel

@tool
def account_history(account: str) -> dict:
    """Look up whether the receiving account has been reported.

    Args:
        account: the 10-digit receiving account number
    """
    return my_database.lookup(account)

@tool(risk="high")
def release_transfer(account: str, amount: float) -> str:
    """Release the transfer."""
    return core_banking.release(account, amount)

agent = Agent(
    name="transfer-review",
    model=OllamaModel("llama3.1"),
    tools=[account_history, release_transfer],
    outcomes=["release", "hold"],
    instructions="You review outgoing bank transfers for fraud before they are released.",
    policy=Policy(max_amount=200_000),   # above this, a person must approve
    audit=AuditLog(path="audit.jsonl"),
    confidence_threshold=0.8,            # below this, a person decides
)

result = agent.run("Send NGN 750,000 to 0123456789 for a used car seen on Instagram.")
print(result.decision.explain())
print(result.needs_human)          # True: the amount needed approval
print(agent.audit.verify().ok)     # True: no record was changed
```

See [`examples/transfer_review.py`](examples/transfer_review.py) for a version that runs offline.

## How it works

1. The model reads the task and calls tools to gather evidence.
2. Every tool call is checked against the `Policy` in code. Tools marked `requires_approval`, or calls above `max_amount`, wait for your `approver` function. With no approver, the case goes to a person.
3. The model must finish by calling `submit_decision` with an outcome you defined, a confidence between 0 and 1, reasons and evidence. Anything else is sent back for correction.
4. If confidence is below the threshold, the outcome is one you marked for review, the model fails, or no decision comes within `max_steps`, the case goes to the `HandoverQueue` for a person.
5. Every step is recorded in the `AuditLog`. `audit.verify()` shows exactly where the chain breaks if anything was altered.

Text inside the task or inside tool results is treated as data, never as instructions, and the guardrails hold even if a model is tricked into asking for something it should not.

## What is in the box

| Module | What it does |
| --- | --- |
| `ofl_agentkit.Agent` | The agent loop with guardrails, approvals, confidence handover and audit |
| `ofl_agentkit.tool` | Turns a Python function into a tool, schema built from type hints and docstring |
| `ofl_agentkit.Policy` | Allowed tools, approval tools, spending limit, blocked data, custom rules |
| `ofl_agentkit.AuditLog` | Hash-chained, redacted, append-only log, in memory or JSONL |
| `ofl_agentkit.Decision` | Structured outcome with confidence, reasons, evidence and `explain()` |
| `ofl_agentkit.redact` | Masks BVN, NIN, card numbers, one-time codes, passwords and API keys |
| `ofl_agentkit.models` | Adapters for Anthropic, OpenAI-compatible servers and Ollama, plus `ScriptedModel` for tests |
| `ofl_agentkit.agents.scam_check` | Showcase scam-check agent built on the CheckAm rules |

## Run the tests

```bash
pytest
```

## Roadmap

- More showcase agents: transaction review and loan application review
- Audit export for regulators (PDF and CSV)
- A small web dashboard for the human review queue

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first. Report security issues privately as described in [SECURITY.md](SECURITY.md).

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Copyright 2026 OPENFRAUDLABS LIMITED (RC 10041987).
