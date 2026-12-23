"""用一个本地假服务器检查“真实模型”这条路径收发的内容符合 OpenAI 接口格式。

它验证的是协议，不是大模型的能力。
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from volagent.llm import build_model


@pytest.fixture
def fake_api(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if len(requests) == 1:
                call = {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "describe_rv", "arguments": '{"dataset": "sim_calm"}'},
                }
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
            else:
                message = {"role": "assistant", "content": "RV 均值为 1.5019（模拟数据）。"}
            reply = json.dumps(
                {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fake",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("VOLAGENT_MODEL", "fake")
    monkeypatch.setenv("VOLAGENT_API_KEY", "test")
    monkeypatch.setenv("VOLAGENT_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield requests
    server.shutdown()
    server.server_close()


def test_openai_compatible_round_trip(fake_api, make_agent):
    r = make_agent(build_model("live")).ask("sim_calm 的平均 RV？")
    assert r.status == "completed"
    assert r.tool_calls[0]["name"] == "describe_rv"

    first, second = fake_api
    names = {t["function"]["name"] for t in first["tools"]}
    assert {"describe_rv", "dm_test", "save_report"} <= names
    assert first["messages"][0]["role"] == "system"
    assert second["messages"][-1]["role"] == "tool"
    assert second["messages"][-1]["tool_call_id"] == "call_1"


def test_live_mode_requires_configuration(monkeypatch):
    monkeypatch.delenv("VOLAGENT_MODEL", raising=False)
    with pytest.raises(SystemExit, match="VOLAGENT_MODEL"):
        build_model("live")
