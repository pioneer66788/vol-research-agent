import os
import subprocess
import sys
import textwrap

import pytest
from conftest import ScriptedModel, tool_call
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from volagent import agent as agent_module
from volagent.evaluate import corrupt, load_jsonl, score_tools
from volagent.server import create_app


def test_multi_step_question(make_agent):
    r = make_agent().ask("在 sim_calm 上比较 HAR 和随机游走，差异显著吗？")
    assert r.status == "completed"
    assert [c["name"] for c in r.tool_calls] == ["compare_forecasts", "dm_test"]


def test_fabricated_number_is_sent_back_and_fixed(make_agent):
    model = ScriptedModel(
        replies=[
            tool_call("describe_rv", {"dataset": "sim_calm"}),
            AIMessage("均值是 9.99"),
            AIMessage("均值是 1.5019"),
        ]
    )
    r = make_agent(model).ask("均值？")
    assert (r.status, r.revisions, r.answer) == ("completed", 1, "均值是 1.5019")


def test_repeated_fabrication_is_flagged(make_agent):
    r = make_agent(ScriptedModel(replies=[AIMessage("均值是 9.99")])).ask("均值？")
    assert (r.status, r.unsupported) == ("unverified", ["9.99"])


def test_model_call_budget(make_agent):
    model = ScriptedModel(replies=[tool_call("list_datasets", {}, f"c{i}") for i in range(50)])
    r = make_agent(model).ask("死循环")
    assert r.status == "budget_exhausted"
    assert r.model_calls == agent_module.MAX_MODEL_CALLS


def test_malformed_tool_arguments_get_a_response(make_agent):
    broken = AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "describe_rv", "args": "{oops", "id": "x", "error": "bad json"}
        ],
    )
    a = make_agent(ScriptedModel(replies=[broken, AIMessage("我无法完成")]))
    r = a.ask("测试")
    assert r.status == "completed"
    messages = a.graph.get_state(a._config(r.thread_id)).values["messages"]
    assert "不是合法的 JSON" in messages[2].text


@pytest.mark.parametrize("approved", [True, False])
def test_report_needs_approval(make_agent, tmp_path, approved):
    first = make_agent()
    r = first.ask("比较 sim_calm 上各模型的损失，并保存成报告。")
    assert r.status == "waiting_approval"
    assert not (tmp_path / "reports").exists()  # 批准之前不写任何文件

    second = make_agent()  # 新建一个实例，模拟程序重启
    with pytest.raises(ValueError, match="等待审批"):
        second.resume(r.thread_id)
    done = second.resume(r.thread_id, approved=approved)
    assert done.status == "completed"
    assert len(list((tmp_path / "reports").glob("*.md"))) == (1 if approved else 0)


def test_follow_up_in_same_thread(make_agent):
    a = make_agent()
    first = a.ask("sim_calm 的平均值是多少？")
    second = a.ask("sim_stress 的平均值是多少？", first.thread_id)
    assert second.status == "completed"
    assert [c["args"]["dataset"] for c in second.tool_calls] == ["sim_stress"]


def test_kill_process_then_resume_without_repeating_finished_tools(tmp_path):
    """真的用 os._exit 杀死子进程，再由新进程恢复，检查第一个工具没有重跑。"""
    script = textwrap.dedent(
        """
        import os, sys
        from volagent import agent as m
        from volagent.llm import OfflinePlanner

        mode, base = sys.argv[1], sys.argv[2]
        real = m.run_tool

        def logged(name, args):
            if mode == "crash" and name == "dm_test":
                os._exit(9)
            with open(base + "/calls.log", "a") as f:
                f.write(name + "\\n")
            return real(name, args)

        m.run_tool = logged
        a = m.VolAgent(OfflinePlanner(), base + "/s.db", base + "/reports")
        if mode == "crash":
            a.ask("在 sim_calm 上比较 HAR 和随机游走，差异显著吗？", "job")
        else:
            assert a.get("job").status == "interrupted"
            assert a.resume("job").status == "completed"
        """
    )
    path = tmp_path / "worker.py"
    path.write_text(script, encoding="utf-8")
    env = {**os.environ, "PYTHONUTF8": "1"}
    crashed = subprocess.run([sys.executable, str(path), "crash", str(tmp_path)], env=env)
    assert crashed.returncode == 9
    subprocess.run([sys.executable, str(path), "resume", str(tmp_path)], env=env, check=True)
    assert (tmp_path / "calls.log").read_text().split() == ["compare_forecasts", "dm_test"]


def test_http_api(make_agent):
    client = TestClient(create_app(make_agent()))
    assert "波动率研究工作台" in client.get("/").text
    r = client.post("/runs", json={"question": "比较 sim_calm 的损失并保存报告"}).json()
    assert r["status"] == "waiting_approval"
    url = f"/runs/{r['thread_id']}"
    assert client.post(f"{url}/resume", json={}).status_code == 409
    assert client.post(f"{url}/resume", json={"approved": False}).json()["status"] == "completed"
    assert client.get(url).json()["status"] == "completed"
    assert client.get("/runs/unknown").status_code == 404


def test_scoring_helpers():
    assert corrupt("值 0.5000", "perturb") == "值 0.5500"
    assert corrupt("A 0.1，B 0.2", "swap") == "A 0.2，B 0.1"
    assert corrupt("DM -6.99", "sign") == "DM 6.99"
    assert corrupt("没有小数 12", "perturb") is None

    task = {"tools": [{"name": "describe_rv", "args": {"dataset": "sim_calm"}}]}
    right = {"name": "describe_rv", "args": {"dataset": "sim_calm"}}
    wrong = {"name": "describe_rv", "args": {"dataset": "sim_stress"}}
    assert score_tools(task, [right]) == (1, 1, 1)
    assert score_tools(task, [wrong, right]) == (1, 1, 2)
    assert score_tools(task, []) == (0, 1, 0)


def test_eval_files_are_consistent():
    from volagent.evaluate import EVAL_DIR, _gold_values
    from volagent.rag import default_index

    known = {c.id for c in default_index().chunks}
    tasks = load_jsonl(EVAL_DIR / "tasks.jsonl") + load_jsonl(EVAL_DIR / "challenge.jsonl")
    assert len({t["id"] for t in tasks}) == len(tasks)
    for t in tasks:
        _gold_values(t)  # 标准答案必须能算出来
        assert set(t.get("docs", [])) <= known
    for q in load_jsonl(EVAL_DIR / "retrieval.jsonl"):
        assert set(q["docs"]) <= known


def test_context_switch(make_agent):
    agent = make_agent()
    first = agent.ask("sim_stress 的平均值")
    second = agent.ask("再拟合 HAR", first.thread_id)
    assert second.tool_calls[0]["args"]["dataset"] == "sim_stress"
    third = agent.ask("sim_calm 的最大值", first.thread_id)
    assert third.tool_calls[0]["args"]["dataset"] == "sim_calm"


def test_matrix_and_sign():
    from volagent.evaluate import _mentions, matrix

    assert len({t["id"] for t in matrix()}) == 72
    assert not _mentions("DM 6.992", -6.992)


def test_previous_evidence_cannot_validate_current_numbers():
    from langchain_core.messages import HumanMessage, ToolMessage

    messages = [
        HumanMessage("上轮"),
        ToolMessage('{"mean": 4.119}', tool_call_id="first"),
        HumanMessage("本轮"),
        ToolMessage('{"mean": 1.234}', tool_call_id="second"),
    ]
    assert agent_module.VolAgent._check("均值 4.119", messages) == ["4.119"]


def test_reversed_contrast():
    from volagent.evaluate import _gold_values

    args = {"dataset": "sim_calm", "model_a": "har", "model_b": "rw"}
    task = {
        "tools": [{"name": "dm_test", "args": args}],
        "values": [{"call": 0, "path": "dm_stat"}],
    }
    reverse = [{"name": "dm_test", "args": dict(args, model_a="rw", model_b="har")}]
    assert _gold_values(task, reverse)[0] == pytest.approx(-_gold_values(task)[0])
