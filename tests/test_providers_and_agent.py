import json

from ofl_agentkit import AuditLog
from ofl_agentkit.agents.scam_check import MemoryReports, build_agent, main
from ofl_agentkit.models import AnthropicModel, OllamaModel, OpenAICompatibleModel, ToolCall

TOOLS = [{"name": "lookup", "description": "Look up", "parameters": {"type": "object", "properties": {}, "required": []}}]
CONVO = [
    {"role": "system", "content": "be careful"},
    {"role": "user", "content": "check this"},
    {"role": "assistant", "content": "", "tool_calls": [ToolCall("t1", "lookup", {"q": "x"})]},
    {"role": "tool", "tool_call_id": "t1", "name": "lookup", "content": "{}"},
]


class Recorder:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, url, headers, body):
        self.calls.append((url, headers, body))
        return self.reply


def test_openai_adapter_request_and_reply():
    t = Recorder({"model": "m", "choices": [{"message": {"content": None, "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": \"y\"}"}}]}}]})
    r = OpenAICompatibleModel("m", api_key="k", transport=t).complete(CONVO, TOOLS)
    url, headers, body = t.calls[0]
    assert url.endswith("/chat/completions") and headers["Authorization"] == "Bearer k"
    assert body["tools"][0]["function"]["name"] == "lookup"
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{\"q\": \"x\"}"
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "t1", "content": "{}"}
    assert r.tool_calls[0].arguments == {"q": "y"}


def test_anthropic_adapter_request_and_reply():
    t = Recorder({"model": "m", "content": [{"type": "text", "text": "ok"},
                                            {"type": "tool_use", "id": "u1", "name": "lookup", "input": {"q": "z"}}]})
    r = AnthropicModel("m", api_key="k", transport=t).complete(CONVO, TOOLS)
    url, headers, body = t.calls[0]
    assert url.endswith("/messages") and headers["x-api-key"] == "k" and body["system"] == "be careful"
    assert body["tools"][0]["input_schema"]["type"] == "object"
    assert body["messages"][1]["content"][0]["type"] == "tool_use"
    assert body["messages"][2]["content"][0] == {"type": "tool_result", "tool_use_id": "t1", "content": "{}"}
    assert r.text == "ok" and r.tool_calls[0].id == "u1"


def test_ollama_adapter_request_and_reply():
    t = Recorder({"model": "m", "message": {"content": "", "tool_calls": [{"function": {"name": "lookup", "arguments": {"q": 1}}}]}})
    r = OllamaModel("m", transport=t).complete(CONVO, TOOLS)
    url, _, body = t.calls[0]
    assert url.endswith("/api/chat") and body["stream"] is False
    assert r.tool_calls[0].name == "lookup" and r.tool_calls[0].arguments == {"q": 1}


# ------------------------------------------------------------ scam-check agent
def test_scam_agent_uses_report_history_with_high_confidence():
    store = MemoryReports({"account:2087654321": {"level": "likely_scam", "unique_reporters": 12}})
    res = build_agent(store=store).run("Please pay to 2087654321 Zenith for the phone")
    assert res.decision.outcome == "likely_scam" and res.decision.confidence == 0.95
    assert not res.needs_human
    assert any(e.source == "lookup_reports" for e in res.decision.evidence)


def test_scam_agent_sends_unknowns_to_a_person():
    res = build_agent().run("Is this account safe 2087654321 First Bank")
    assert res.decision.outcome == "unverified" and res.needs_human


def test_cli_json_output(capsys, tmp_path):
    path = tmp_path / "a.jsonl"
    main(["--json", "--audit", str(path), "Congratulations you won! Send 5k delivery fee to claim"])
    out = json.loads(capsys.readouterr().out)
    assert out["decision"]["outcome"] == "likely_scam" and out["audit_intact"]
    assert AuditLog(path=str(path)).verify().ok
