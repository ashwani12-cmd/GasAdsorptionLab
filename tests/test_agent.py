import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gal.agent import CatalysisAgent, Session, Toolbox, run_fixed_workflow

CHA = str(Path(__file__).parent / "data" / "CHA.cif")


def _tool_use(call_id, name, arguments):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=arguments)


class ScriptedClient:
    """Stands in for anthropic.Anthropic: replays a fixed plan of tool calls.

    Later steps read ids from earlier tool results, so the plan exercises the
    same data flow as a real model would.
    """

    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        step = len(self.calls)
        last = kwargs["messages"][-1]["content"]
        results = [json.loads(r["content"]) for r in last if isinstance(r, dict) and r.get("type") == "tool_result" and not r.get("is_error")] if isinstance(last, list) else []
        if step == 1:
            content = [_tool_use("t1", "get_framework", {"path": CHA})]
        elif step == 2:
            fid = results[0]["framework_id"]
            content = [_tool_use("t2", "build_ni_sites", {"framework_id": fid, "species": "Ni", "max_candidates": 1}),
                       _tool_use("t3", "build_ni_sites", {"framework_id": "nonexistent", "species": "Ni"})]
        elif step == 3:
            sid = results[0]["candidates"][0]["id"]
            content = [_tool_use("t4", "add_olefin", {"structure_ids": [sid]})]
        elif step == 4:
            sid = results[0]["structures"][0]["id"]
            content = [_tool_use("t5", "write_qe_jobs", {"structure_ids": [sid], "reason": "test"})]
        else:
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="Done: one job written.")], stop_reason="end_turn")
        return SimpleNamespace(content=content, stop_reason="tool_use")


def test_agent_loop_runs_tools_recovers_and_logs(tmp_path):
    requests = []
    session = Session(tmp_path / "run")
    agent = CatalysisAgent(session, client=ScriptedClient(), approve=lambda r: requests.append(r) or True)
    text = agent.run("screen Ni sites in CHA")
    assert "Done" in text
    assert len(requests) == 1  # a human was asked before writing DFT jobs

    events = [json.loads(line) for line in (tmp_path / "run" / "provenance.jsonl").read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert "tool_error" in kinds  # the bad framework id came back as an error, not a crash
    assert "human_decision" in kinds
    jobs = {p.parent.name: p for p in (tmp_path / "run" / "qe_jobs").glob("*/pw.in")}
    # complex and bare site, each as singlet and triplet, plus one gas-phase C2H4
    assert len(jobs) == 5
    assert sum(name.endswith("_singlet") for name in jobs) == 2 and sum(name.endswith("_triplet") for name in jobs) == 2
    assert sum("_bare" in name for name in jobs) == 2 and any(name.startswith("C2H4_gas") for name in jobs)
    complex_triplet = next(p for n, p in jobs.items() if "_bare" not in n and n.endswith("_triplet"))
    pw = complex_triplet.read_text()
    assert "calculation = 'relax'" in pw and "nspin = 2" in pw and "starting_magnetization" in pw
    assert "tot_magnetization = 2" in pw
    gas = next(p for n, p in jobs.items() if n.startswith("C2H4_gas")).read_text()
    assert "nspin = 1" in gas and "nat = 6" in gas and "Ni" not in gas


def test_write_is_blocked_when_checks_fail(tmp_path):
    session = Session(tmp_path / "run")
    tools = Toolbox(session, approve=lambda r: True)
    fid = tools.call("get_framework", {"path": CHA})["framework_id"]
    sid = tools.call("build_ni_sites", {"framework_id": fid, "species": "Ni", "max_candidates": 1})["candidates"][0]["id"]
    record = session.get(sid)
    record.atoms = record.atoms.copy()
    record.atoms.positions[-1] = record.atoms.positions[0]  # put Ni on top of a framework atom
    result = tools.call("write_qe_jobs", {"structure_ids": [sid], "reason": "should be blocked"})
    assert result["written"] == []
    assert sid in result["blocked_by_physics_checks"]


def test_declined_approval_writes_nothing(tmp_path):
    session = Session(tmp_path / "run")
    tools = Toolbox(session, approve=lambda r: False)
    report = run_fixed_workflow(session, path=CHA, species=("NiOH",), max_candidates=1, use_mace=False, toolbox=tools)
    assert report["jobs"]["human_approved"] is False
    assert not (tmp_path / "run" / "qe_jobs").exists()


@pytest.mark.skipif(os.environ.get("GAL_RUN_MACE_TESTS") != "1", reason="set GAL_RUN_MACE_TESTS=1 (downloads MACE-MP-0)")
def test_fixed_workflow_with_mace(tmp_path):
    pytest.importorskip("mace")
    session = Session(tmp_path / "run")
    # Ni2+ and [NiOH]+ give different atom counts: a regression check for
    # results leaking between structures through the shared MACE calculator.
    report = run_fixed_workflow(session, path=CHA, species=("Ni", "NiOH"), max_candidates=1, relax_steps=10,
                                approve=lambda r: True)
    assert report["ranking"]
    assert report["jobs"]["written"]


class ScriptedOpenAIServer:
    """Stands in for an Ollama/llama.cpp server: replays the same plan in OpenAI chat-completions format."""

    def __init__(self):
        self.payloads = []

    def __call__(self, path, payload):
        assert path == "/chat/completions"
        self.payloads.append(payload)
        msgs = payload["messages"]
        assert msgs[0]["role"] == "system"
        assert all(t["type"] == "function" and "parameters" in t["function"] for t in payload["tools"])
        tool_msgs = []
        for m in reversed(msgs):
            if m["role"] != "tool":
                break
            tool_msgs.insert(0, m)
        results = [json.loads(m["content"]) for m in tool_msgs if not m["content"].startswith("ERROR")]
        step = len(self.payloads)

        def call(cid, name, args, raw=False):
            return {"id": cid, "type": "function",
                    "function": {"name": name, "arguments": args if raw else json.dumps(args)}}

        if step == 1:
            calls = [call("c1", "get_framework", {"path": CHA})]
        elif step == 2:
            fid = results[0]["framework_id"]
            calls = [call("c2", "build_ni_sites", {"framework_id": fid, "species": "Ni", "max_candidates": 1}),
                     call("c3", "build_ni_sites", "{not json", raw=True)]  # malformed: must come back as an error
        elif step == 3:
            assert any(m["role"] == "tool" and m["content"].startswith("ERROR") for m in tool_msgs)
            sid = results[0]["candidates"][0]["id"]
            calls = [call("c4", "add_olefin", {"structure_ids": [sid]})]
        elif step == 4:
            sid = results[0]["structures"][0]["id"]
            calls = [call("c5", "write_qe_jobs", {"structure_ids": [sid], "reason": "test"})]
        else:
            return {"choices": [{"finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "<think>done?</think>Done: jobs written."}}]}
        return {"choices": [{"finish_reason": "tool_calls",
                             "message": {"role": "assistant", "content": "", "tool_calls": calls}}]}


def test_agent_runs_on_a_local_openai_compatible_llm(tmp_path):
    from gal.agent import OpenAICompatibleClient

    session = Session(tmp_path / "run")
    client = OpenAICompatibleClient(base_url="http://localhost:11434/v1")
    server = ScriptedOpenAIServer()
    client._post = server
    agent = CatalysisAgent(session, client=client, model="qwen3.5", approve=lambda r: True)
    text = agent.run("Screen Ni2+ in CHA")
    assert text == "Done: jobs written."  # the <think> block is stripped
    assert server.payloads[0]["model"] == "qwen3.5"
    # the assistant's earlier tool calls are replayed with matching tool results
    last = server.payloads[-1]["messages"]
    ids = {c["id"] for m in last if m["role"] == "assistant" for c in m.get("tool_calls", [])}
    assert {m["tool_call_id"] for m in last if m["role"] == "tool"} == ids
    assert list((tmp_path / "run" / "qe_jobs").glob("*_triplet/pw.in"))


def test_local_client_reports_an_unreachable_server():
    from gal.agent import OpenAICompatibleClient

    client = OpenAICompatibleClient(base_url="http://127.0.0.1:9/v1", timeout=2)
    with pytest.raises(RuntimeError, match="cannot reach the LLM server"):
        client.messages.create(model="qwen3.5", max_tokens=10, system="s", tools=[], messages=[{"role": "user", "content": "hi"}])


def test_local_client_payload_disables_thinking_and_uses_hf_token(monkeypatch):
    from gal.agent import OpenAICompatibleClient

    sent = []
    local = OpenAICompatibleClient(base_url="http://localhost:8080/v1")
    local._post = lambda path, payload: sent.append(payload) or {"choices": [{"message": {"content": "ok"}}]}
    local.messages.create(model="m", max_tokens=10, system="s", tools=[], messages=[{"role": "user", "content": "hi"}])
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}

    monkeypatch.delenv("GAL_LLM_API_KEY", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    hosted = OpenAICompatibleClient(base_url="https://router.huggingface.co/v1")
    assert hosted.api_key == "hf_test"
    hosted._post = lambda path, payload: sent.append(payload) or {"choices": [{"message": {"content": "ok"}}]}
    hosted.messages.create(model="m", max_tokens=10, system="s", tools=[], messages=[{"role": "user", "content": "hi"}])
    assert "chat_template_kwargs" not in sent[1]
