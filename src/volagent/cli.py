"""命令行入口：volagent ask / resume / show / eval / import-bars / serve。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import RunResult, UnknownThread, VolAgent
from .llm import build_model


def make_agent(kind: str = "auto") -> VolAgent:
    home = Path(os.environ.get("VOLAGENT_HOME", ".volagent"))
    return VolAgent(build_model(kind), home / "state.db", Path("reports"))


def print_result(r: RunResult) -> None:
    print(f"[任务 {r.thread_id}] 状态：{r.status}")
    for i, call in enumerate(r.tool_calls, start=1):
        args = json.dumps(call["args"], ensure_ascii=False)
        args = args if len(args) <= 120 else args[:120] + "…"
        print(f"  {i}. {call['name']} {args}{'' if call['output'] else '（未完成）'}")
    if r.approval:
        print(f"\n等待批准：保存报告《{r.approval['title']}》\n---\n{r.approval['body']}\n---")
        if r.approval["unsupported"]:
            print("警告，正文中这些数字没有来源：", "、".join(r.approval["unsupported"]))
        print(f"批准：volagent resume {r.thread_id} --approve")
        print(f"拒绝：volagent resume {r.thread_id} --reject")
    if r.answer:
        print("\n" + r.answer)
    if r.status == "unverified":
        print(
            "\n警告：回答未通过数字核查。没有来源的数字：", "、".join(r.unsupported) or "（空回答）"
        )


def run_eval(args) -> None:
    from . import evaluate

    model = build_model(args.model)
    report = {
        "model": getattr(model, "model_name", model._llm_type),
        "tasks": evaluate.evaluate_tasks(model, args.suite),
        "retrieval": evaluate.evaluate_retrieval(),
    }
    if args.inject:
        report["verifier"] = evaluate.evaluate_verifier(model)
    text = evaluate.to_markdown(report)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        out.with_suffix(".md").write_text(text, encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="volagent", description="波动率研究 Agent")
    sub = p.add_subparsers(dest="command", required=True)
    choices = ["auto", "offline", "live"]

    ask = sub.add_parser("ask", help="提出一个问题")
    ask.add_argument("question")
    ask.add_argument("--thread", help="沿用已有任务编号，继续追问")
    ask.add_argument("--model", choices=choices, default="auto")

    resume = sub.add_parser("resume", help="恢复中断的任务，或处理审批")
    resume.add_argument("thread")
    group = resume.add_mutually_exclusive_group()
    group.add_argument("--approve", dest="approved", action="store_true", default=None)
    group.add_argument("--reject", dest="approved", action="store_false", default=None)
    resume.add_argument("--model", choices=choices, default="auto")

    show = sub.add_parser("show", help="查看任务状态")
    show.add_argument("thread")

    ev = sub.add_parser("eval", help="运行自动评测")
    ev.add_argument("--model", choices=choices, default="offline")
    ev.add_argument("--suite", choices=["full", "original", "smoke"], default="full")
    ev.add_argument("--inject", action="store_true", help="同时做数字错误注入实验")
    ev.add_argument("--out", help="结果文件前缀，例如 results/offline")

    bars = sub.add_parser("import-bars", help="把日内 K 线 CSV 转成日度 RV 数据集")
    bars.add_argument("csv", type=Path)
    bars.add_argument("--name", required=True)

    serve = sub.add_parser("serve", help="启动本地 HTTP 服务")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model", choices=choices, default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Windows 默认编码可能打印不了中文
    load_dotenv(Path(".env"))
    args = parser().parse_args(argv)
    try:
        if args.command == "ask":
            print_result(make_agent(args.model).ask(args.question, args.thread))
        elif args.command == "resume":
            print_result(make_agent(args.model).resume(args.thread, args.approved))
        elif args.command == "show":
            print_result(make_agent("offline").get(args.thread))
        elif args.command == "eval":
            run_eval(args)
        elif args.command == "import-bars":
            from .data import import_bars

            print("已写入", import_bars(args.csv, args.name))
        elif args.command == "serve":
            import uvicorn

            from .server import create_app

            # 没有做登录鉴权，所以只监听本机
            uvicorn.run(create_app(make_agent(args.model)), host="127.0.0.1", port=args.port)
    except (UnknownThread, ValueError, FileNotFoundError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
