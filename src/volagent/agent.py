"""Agent 主流程：一张 LangGraph 状态图，每一步之后都把状态写入 SQLite。

    model ──有工具调用──▶ tool ──还有未执行的调用──▶ tool
      ▲                    │
      │◀──全部执行完────────┘
      │
      └──无工具调用──▶ verify ──数字有来源──▶ 结束
      ▲                 │
      └──打回重写一次────┘

tool 节点每次只执行一个调用。这样进程在第 2 个工具处崩溃时，第 1 个的结果已经落盘，
恢复后不会重跑。
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from .grounding import unsupported_numbers
from .llm import SYSTEM_PROMPT, VERIFIER_PREFIX
from .tools import SAVE_REPORT, TOOLS, error_json, run_tool, validate_args

MAX_MODEL_CALLS = 12
MAX_REVISIONS = 1


class UnknownThread(LookupError):
    """没有这个任务编号。"""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # 新消息追加到列表，而不是覆盖
    model_calls: int
    revisions: int
    unsupported: list[str]
    status: str


@dataclass
class RunResult:
    thread_id: str
    status: str  # completed / unverified / budget_exhausted / waiting_approval / interrupted
    answer: str = ""
    unsupported: list[str] = field(default_factory=list)
    revisions: int = 0
    model_calls: int = 0
    approval: dict | None = None
    tool_calls: list[dict] = field(default_factory=list)


def current_turn(messages: list[AnyMessage]) -> tuple[str, list[AnyMessage]]:
    """返回最近一次用户提问，以及它之后的所有消息。"""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and not m.text.startswith(VERIFIER_PREFIX):
            return m.text, messages[i + 1 :]
    return "", messages


def pending_calls(messages: list[AnyMessage]) -> list[dict]:
    """最后一条 AI 消息请求了、但还没有结果的工具调用。

    参数不是合法 JSON 的调用也算在内：它们同样需要一条回应，否则接口会拒绝后续请求。
    """
    answered = set()
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            answered.add(m.tool_call_id)
        elif isinstance(m, AIMessage):
            calls = [*m.tool_calls, *m.invalid_tool_calls]
            return [c for c in calls if c["id"] not in answered]
        else:
            break
    return []


class VolAgent:
    def __init__(self, model: BaseChatModel, db_path: str | Path, reports_dir: str | Path):
        self.model = model.bind_tools(list(TOOLS.values()))
        self.reports_dir = Path(reports_dir)
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self.graph = self._build().compile(checkpointer=SqliteSaver(self._conn))

    def close(self) -> None:
        self._conn.close()

    # ---------- 图的结构 ----------

    def _build(self) -> StateGraph:
        g = StateGraph(AgentState)
        g.add_node("model", self._call_model)
        g.add_node("tool", self._run_one_tool)
        g.add_node("verify", self._verify)
        g.add_edge(START, "model")
        g.add_conditional_edges("model", self._after_model, ["tool", "verify", END])
        g.add_conditional_edges("tool", self._after_tool, ["tool", "model"])
        g.add_conditional_edges("verify", self._after_verify, ["model", END])
        return g

    @staticmethod
    def _after_model(state: AgentState) -> str:
        if state["status"] == "budget_exhausted":
            return END
        return "tool" if pending_calls(state["messages"]) else "verify"

    @staticmethod
    def _after_tool(state: AgentState) -> str:
        return "tool" if pending_calls(state["messages"]) else "model"

    @staticmethod
    def _after_verify(state: AgentState) -> str:
        return "model" if state["status"] == "running" else END

    # ---------- 三个节点 ----------

    def _call_model(self, state: AgentState) -> dict:
        if state["model_calls"] >= MAX_MODEL_CALLS:
            text = f"已达到 {MAX_MODEL_CALLS} 次模型调用上限，任务未完成。请缩小问题范围后重试。"
            return {"messages": [AIMessage(text)], "status": "budget_exhausted"}
        reply = self.model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply], "model_calls": state["model_calls"] + 1}

    def _run_one_tool(self, state: AgentState, config) -> dict:
        call = pending_calls(state["messages"])[0]
        name, args = call["name"] or "unknown", call["args"]
        if not isinstance(args, dict):
            output = error_json("工具参数不是合法的 JSON 对象，请重新生成")
        elif name == SAVE_REPORT:
            output = self._save_report(state, call, config["configurable"]["thread_id"])
        else:
            output = run_tool(name, args)
        return {"messages": [ToolMessage(output, tool_call_id=call["id"], name=name)]}

    def _save_report(self, state: AgentState, call: dict, thread_id: str) -> str:
        try:
            args = validate_args(SAVE_REPORT, call["args"])
        except ValueError as exc:  # Pydantic 的 ValidationError 也是 ValueError
            return error_json(f"参数错误：{exc}")
        # interrupt 会保存状态并停在这里。批准后本节点从头重跑，所以它前面不能有副作用。
        approved = interrupt(
            {
                "action": SAVE_REPORT,
                **args,
                "unsupported": self._check(args["body"], state["messages"]),
            }
        )
        if approved is not True:
            return json.dumps(
                {"status": "rejected", "note": "用户没有批准保存"}, ensure_ascii=False
            )
        # 文件名由线程和调用编号决定：即使写完文件后崩溃、恢复时重写，也只会有一个文件
        safe_id = re.sub(r"[^A-Za-z0-9_\-]", "_", str(call["id"]))
        path = self.reports_dir / f"{thread_id}-{safe_id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {args['title']}\n\n{args['body']}\n", encoding="utf-8")
        return json.dumps({"status": "saved", "path": path.name}, ensure_ascii=False)

    def _verify(self, state: AgentState) -> dict:
        answer = state["messages"][-1].text
        bad = self._check(answer, state["messages"])
        if answer.strip() and not bad:
            return {"unsupported": [], "status": "completed"}
        if state["revisions"] >= MAX_REVISIONS:
            return {"unsupported": bad, "status": "unverified"}
        problem = f"这些数字在工具结果里找不到来源：{', '.join(bad)}" if bad else "回答是空的"
        feedback = (
            f"{VERIFIER_PREFIX} {problem}。请只用工具返回的数字重写回答，需要时重新调用工具。"
        )
        return {
            "messages": [HumanMessage(feedback)],
            "revisions": state["revisions"] + 1,
            "unsupported": bad,
        }

    @staticmethod
    def _check(text: str, messages: list[AnyMessage]) -> list[str]:
        # 来源只算工具结果和用户提问，不算模型自己之前写过的话
        question, turn = current_turn(messages)
        outputs = [m.text for m in turn if isinstance(m, ToolMessage) and m.name != SAVE_REPORT]
        return unsupported_numbers(text, outputs, question)

    # ---------- 对外接口 ----------

    def ask(self, question: str, thread_id: str | None = None) -> RunResult:
        thread_id = thread_id or uuid.uuid4().hex[:12]
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", thread_id):
            raise ValueError("thread_id 只能包含字母、数字、下划线和连字符，最长 64 位")
        with self._locks[thread_id]:
            if self.graph.get_state(self._config(thread_id)).next:
                raise ValueError(f"线程 {thread_id} 还有未完成的任务，请先恢复它")
            state = {
                "messages": [HumanMessage(question)],
                "model_calls": 0,
                "revisions": 0,
                "unsupported": [],
                "status": "running",
            }
            return self._run(state, thread_id)

    def resume(self, thread_id: str, approved: bool | None = None) -> RunResult:
        """恢复中断的任务。等待审批时必须明确给出 approved。"""
        with self._locks[thread_id]:
            snapshot = self._snapshot(thread_id)
            if snapshot.interrupts:
                if approved is None:
                    raise ValueError("该任务正在等待审批，请明确批准或拒绝")
                return self._run(Command(resume=approved), thread_id)
            if approved is not None:
                raise ValueError("该任务当前没有等待审批的操作")
            if snapshot.next:
                return self._run(None, thread_id)  # 传 None 表示从最后一个检查点继续
            return self.get(thread_id)

    def get(self, thread_id: str) -> RunResult:
        snapshot = self._snapshot(thread_id)
        values = snapshot.values
        _, turn = current_turn(values["messages"])
        outputs = {m.tool_call_id: m.text for m in turn if isinstance(m, ToolMessage)}
        calls = [
            {"name": c["name"], "args": c["args"], "output": outputs.get(c["id"])}
            for m in turn
            if isinstance(m, AIMessage)
            for c in m.tool_calls
        ]
        status, approval, answer = values["status"], None, ""
        if snapshot.interrupts:
            status, approval = "waiting_approval", snapshot.interrupts[0].value
        elif snapshot.next:
            status = "interrupted"
        else:
            answer = values["messages"][-1].text
        return RunResult(
            thread_id=thread_id,
            status=status,
            answer=answer,
            unsupported=values["unsupported"],
            revisions=values["revisions"],
            model_calls=values["model_calls"],
            approval=approval,
            tool_calls=calls,
        )

    def _snapshot(self, thread_id: str):
        snapshot = self.graph.get_state(self._config(thread_id))
        if not snapshot.values:
            raise UnknownThread(f"没有找到任务 {thread_id}")
        return snapshot

    def _run(self, graph_input, thread_id: str) -> RunResult:
        # durability="sync"：检查点写完才进入下一步，崩溃时最多丢失正在执行的那一步
        self.graph.invoke(graph_input, self._config(thread_id), durability="sync")
        return self.get(thread_id)

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 200}
