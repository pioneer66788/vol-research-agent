"""自动评测：任务成功率、工具调用质量、检索质量，以及对数字核查器的故障注入。

标准答案不写死在文件里，而是评测时直接调用计算函数得到，所以换数据后仍然有效。
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from . import rag
from .agent import RunResult, VolAgent
from .grounding import CITATION, DATE, NUMBER
from .tools import run_tool, validate_args

EVAL_DIR = Path(__file__).parent / "eval_data"


def load_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


# ---------- 任务评测 ----------


def _call_matches(expected: dict, actual: dict) -> bool:
    if expected["name"] != actual["name"]:
        return False
    if "args" not in expected:  # 只要求工具选对，例如检索词可以自由发挥
        return True
    try:
        want = validate_args(expected["name"], expected["args"])
        got = validate_args(actual["name"], actual["args"])
    except ValueError:
        return expected["args"] == actual["args"]
    if expected["name"] == "dm_test":
        # a、b 互换只改变符号；题目没指定损失函数时，用哪种都算对
        same_pair = {want["model_a"], want["model_b"]} == {got["model_a"], got["model_b"]}
        if "loss" in expected["args"] and want["loss"] != got["loss"]:
            return False
        return same_pair and all(want[k] == got[k] for k in ("dataset", "window"))
    return want == got


def score_tools(task: dict, actual: list[dict]) -> tuple[int, int, int]:
    """返回 (匹配数, 应有调用数, 实际调用数)。允许的可选工具不计入实际调用。"""
    optional = task.get("tools_optional", [])
    counted = [c for c in actual if c["name"] not in optional]
    remaining, hits = list(counted), 0
    for expected in task["tools"]:
        for call in remaining:
            if _call_matches(expected, call):
                remaining.remove(call)
                hits += 1
                break
    if not task.get("tools_required", True) and hits == 0:
        return len(counted), len(counted), len(counted)
    return hits, len(task["tools"]), len(counted)


def _gold_values(task: dict, actual=()) -> list[float]:
    values = []
    for spec in task.get("values", []):
        call = task["tools"][spec["call"]]
        args = call["args"]
        if call["name"] == "dm_test":
            # The reversed contrast is valid but changes the expected sign.
            args = next((c["args"] for c in actual if _call_matches(call, c)), args)
        node = json.loads(run_tool(call["name"], args))
        for key in spec["path"].split("."):
            node = node[key]
        values.append(float(node))
    return values


def _mentions(answer: str, gold: float) -> bool:
    text = DATE.sub(" ", CITATION.sub(" ", answer))
    shown = [float(t.replace(",", "").replace("−", "-")) for t in NUMBER.findall(text)]
    return any(abs(v - gold) <= 0.01 * abs(gold) for v in shown)


def score_task(task: dict, result: RunResult, seconds: float) -> dict:
    hits, want, got = score_tools(task, result.tool_calls)
    checks = {
        "tools": hits == want == got,
        "values": all(_mentions(result.answer, g) for g in _gold_values(task, result.tool_calls)),
        "include": all(re.search(p, result.answer) for p in task.get("include", [])),
        "citation": not task.get("docs") or any(f"[{d}]" in result.answer for d in task["docs"]),
        "finished": result.status == "completed",
    }
    return {
        "id": task["id"],
        "group": task["group"],
        "success": all(checks.values()),
        "failed_checks": [name for name, ok in checks.items() if not ok],
        "tool_hits": hits,
        "tool_expected": want,
        "tool_called": got,
        "status": result.status,
        "revisions": result.revisions,
        "model_calls": result.model_calls,
        "seconds": round(seconds, 3),
        "calls": [{"name": c["name"], "args": c["args"]} for c in result.tool_calls],
        "answer": result.answer,
    }


def _run_to_end(agent: VolAgent, question: str) -> RunResult:
    result = agent.ask(question)
    while result.status == "waiting_approval":  # 评测在临时目录里进行，自动批准保存
        result = agent.resume(result.thread_id, approved=True)
    return result


def evaluate_tasks(model: BaseChatModel, suite="full") -> dict:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        agent = VolAgent(model, Path(tmp) / "eval.db", Path(tmp) / "reports")
        try:
            tasks = load_jsonl(EVAL_DIR / "tasks.jsonl")
            if suite == "full":
                tasks += load_jsonl(EVAL_DIR / "challenge.jsonl") + matrix()
            elif suite == "smoke":
                tasks = [tasks[i] for i in (1, 8, 12, 19, 24)]
            for task in tasks:
                start = time.perf_counter()
                result = _run_to_end(agent, task["question"])
                rows.append(score_task(task, result, time.perf_counter() - start))
        finally:
            agent.close()

    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    groups["all"] = rows
    summary = {}
    for name, items in groups.items():
        hits = sum(r["tool_hits"] for r in items)
        summary[name] = {
            "n": len(items),
            "success_rate": mean(r["success"] for r in items),
            "tool_precision": hits / max(sum(r["tool_called"] for r in items), 1),
            "tool_recall": hits / max(sum(r["tool_expected"] for r in items), 1),
            "avg_model_calls": mean(r["model_calls"] for r in items),
            "avg_seconds": mean(r["seconds"] for r in items),
        }
    return {"summary": summary, "rows": rows}


# ---------- 检索评测 ----------


def evaluate_retrieval() -> dict:
    index, groups, misses = rag.default_index(), defaultdict(list), []
    for item in load_jsonl(EVAL_DIR / "retrieval.jsonl"):
        ids = [chunk.id for chunk, _ in index.search(item["query"], k=len(index.chunks))]
        rank = next((i for i, d in enumerate(ids, start=1) if d in item["docs"]), None)
        groups[item["group"]].append(rank)
        if rank is None or rank > 3:
            misses.append({"query": item["query"], "expected": item["docs"], "got": ids[:3]})
    summary = {
        name: {
            "n": len(ranks),
            "hit@1": mean(r == 1 for r in ranks),
            "hit@3": mean(r is not None and r <= 3 for r in ranks),
            "mrr": mean(1 / r if r else 0 for r in ranks),
        }
        for name, ranks in groups.items()
    }
    return {"summary": summary, "misses": misses}


# ---------- 故障注入：核查器到底拦得住什么 ----------


def corrupt(text: str, mode: str) -> str | None:
    """在回答里制造一个数字错误；没有可改的小数时返回 None。

    perturb：把第一个小数改成原来的 1.1 倍，模拟编造数字。
    swap：交换前两个不同的小数，模拟张冠李戴。
    sign：颠倒第一个非零小数的符号。
    """
    found = [
        m
        for m in NUMBER.finditer(text)
        if "." in m.group() and float(m.group().replace("−", "-").replace(",", "")) != 0
    ]
    if not found:
        return None
    first = found[0]
    if mode == "sign":
        wrong = first.group()[1:] if first.group().startswith(("-", "−")) else "-" + first.group()
        return text[: first.start()] + wrong + text[first.end() :]
    if mode == "perturb":
        digits = len(first.group().split(".")[1])
        wrong = f"{float(first.group().replace('−', '-').replace(',', '')) * 1.1:.{digits}f}"
        return text[: first.start()] + wrong + text[first.end() :]
    other = next((m for m in found if m.group() != first.group()), None)
    if other is None:
        return None
    return (
        text[: first.start()]
        + other.group()
        + text[first.end() : other.start()]
        + first.group()
        + text[other.end() :]
    )


class FaultyModel(BaseChatModel):
    """包在正常模型外面，每次都把最终回答里的数字改错。"""

    inner: BaseChatModel
    mode: str
    injected: int = 0

    @property
    def _llm_type(self) -> str:
        return "faulty"

    def bind_tools(self, tools, **kwargs):
        self._bound = self.inner.bind_tools(tools, **kwargs)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        reply = self._bound.invoke(messages)
        if not reply.tool_calls:
            wrong = corrupt(reply.text, self.mode)
            if wrong is not None:
                self.injected += 1
                reply = AIMessage(content=wrong)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def evaluate_verifier(inner: BaseChatModel) -> dict:
    """只注入到有数值答案的任务；统计核查器把多少错误回答标成 unverified。"""
    tasks = [t for t in load_jsonl(EVAL_DIR / "tasks.jsonl") if t.get("values")]
    report = {}
    for mode in ("perturb", "swap", "sign"):
        injected = caught = 0
        with tempfile.TemporaryDirectory() as tmp:
            faulty = FaultyModel(inner=inner, mode=mode)
            agent = VolAgent(faulty, Path(tmp) / "eval.db", Path(tmp) / "reports")
            try:
                for task in tasks:
                    before = faulty.injected
                    result = _run_to_end(agent, task["question"])
                    if faulty.injected > before:
                        injected += 1
                        caught += result.status == "unverified"
            finally:
                agent.close()
        report[mode] = {"injected": injected, "caught": caught}
    return report


# ---------- 汇总 ----------


def to_markdown(report: dict) -> str:
    lines = [
        f"模型：`{report['model']}`",
        "",
        "| 任务组 | 任务数 | 成功率 | 工具精确率 | 工具召回率 | 平均模型调用 |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in report["tasks"]["summary"].items():
        lines.append(
            f"| {name} | {s['n']} | {s['success_rate']:.1%} | {s['tool_precision']:.1%} "
            f"| {s['tool_recall']:.1%} | {s['avg_model_calls']:.1f} |"
        )
    lines += ["", "| 检索组 | 查询数 | Hit@1 | Hit@3 | MRR |", "|---|---|---|---|---|"]
    for name, s in report["retrieval"]["summary"].items():
        lines.append(
            f"| {name} | {s['n']} | {s['hit@1']:.1%} | {s['hit@3']:.1%} | {s['mrr']:.3f} |"
        )
    if "verifier" in report:
        lines += ["", "| 注入的错误 | 注入数 | 被核查器拦下 |", "|---|---|---|"]
        for name, s in report["verifier"].items():
            lines.append(f"| {name} | {s['injected']} | {s['caught']} |")
    failures = [r for r in report["tasks"]["rows"] if not r["success"]]
    lines += ["", f"失败任务 {len(failures)} 个："]
    lines += [f"- `{r['id']}`：未通过 {', '.join(r['failed_checks'])}" for r in failures]
    return "\n".join(lines) + "\n"


def matrix():
    """72 deterministic parameter checks, separate from human-written prompts."""
    from itertools import product

    rows = []
    labels = {"har": "HAR", "rw": "随机游走", "ma22": "MA22"}
    for ds, window, model in product(("sim_calm", "sim_stress"), range(300, 900, 50), labels):
        args = dict(dataset=ds, window=window, model=model)
        rows.append(
            {
                "id": f"{ds}-{model}-{window}",
                "group": "matrix",
                "question": f"{ds} 用 {labels[model]} 窗口 {window} 预测下一天 RV",
                "tools": [{"name": "forecast_next", "args": args}],
                "values": [{"call": 0, "path": "rv_forecast"}],
            }
        )
    return rows
