"""HTTP 服务：把 Agent 的提问、查询、恢复和审批暴露成接口。启动后可在 /docs 试用。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .agent import UnknownThread, VolAgent


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    approved: bool | None = None


def create_app(agent: VolAgent) -> FastAPI:
    app = FastAPI(title="volagent")

    def call(fn, *args) -> dict:
        try:
            return asdict(fn(*args))
        except UnknownThread as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    # 用普通 def 而不是 async def：FastAPI 会放进线程池，长计算不会卡住其他请求
    @app.post("/runs")
    def create_run(body: RunRequest) -> dict:
        return call(agent.ask, body.question, body.thread_id)

    @app.get("/runs/{thread_id}")
    def get_run(thread_id: str) -> dict:
        return call(agent.get, thread_id)

    @app.post("/runs/{thread_id}/resume")
    def resume_run(thread_id: str, body: ResumeRequest) -> dict:
        return call(agent.resume, thread_id, body.approved)

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return Path(__file__).with_name("index.html").read_text(encoding="utf8")

    return app
