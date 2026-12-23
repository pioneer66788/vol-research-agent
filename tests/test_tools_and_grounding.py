import json

import pytest

from volagent.grounding import unsupported_numbers
from volagent.rag import default_index
from volagent.tools import run_tool

SOURCE = [json.dumps({"mse": 0.72284, "p": 0.0312, "n": 1000, "day": "2024-09-06", "dm": -6.992})]


@pytest.mark.parametrize(
    "text",
    [
        "MSE 为 0.7228",
        "MSE 约 0.72",
        "p 值 3.12%",
        "共 1,000 次预测",
        "DM 统计量 −6.99",
        "低了 6.992",
        "日期 2024-09-06",
        "MA22 与 sim_2024 只是名字，见 [dm-test#12]",
        "共 3 个模型",
        "已保存到 893e45fc0712-call_77.md",
    ],
)
def test_supported(text):
    assert unsupported_numbers(text, SOURCE) == []


@pytest.mark.parametrize(
    ("text", "bad"),
    [
        ("MSE 为 0.7328", ["0.7328"]),
        ("MSE 为 0.72290", ["0.72290"]),
        ("共 999 次", ["999"]),
        ("日期 2024-09-07", ["2024-09-07"]),
    ],
)
def test_unsupported(text, bad):
    assert unsupported_numbers(text, SOURCE) == bad


def test_numbers_from_the_question_are_allowed():
    assert unsupported_numbers("窗口 750 天", [], "用窗口 750 天") == []


def test_metric_binding():
    out = [json.dumps({"loss": {"mse": {"har": 0.72}, "qlike": {"har": 0.89}}})]
    assert unsupported_numbers("HAR MSE 0.89", out) == ["0.89"]
    assert not unsupported_numbers("MSE：HAR 0.72；QLIKE：HAR 0.89", out)


def test_swapped_labels():
    assert unsupported_numbers("DM = 6.992", ["-6.992"]) == ["6.992"]
    out = [json.dumps({"har": 0.72, "rw": 0.89})]
    assert unsupported_numbers("HAR 0.89，随机游走 0.72", out) == ["0.89", "0.72"]
    assert not unsupported_numbers("HAR 0.72，随机游走 0.89", out)


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("no_such_tool", {}, "可用工具"),
        ("describe_rv", {"dataset": "nope"}, "sim_calm"),
        ("describe_rv", {"dataset": "sim_calm", "typo": 1}, "typo"),
        ("compare_forecasts", {"dataset": "sim_calm", "window": 3}, "window"),
        ("dm_test", {"dataset": "sim_calm", "model_a": "har", "model_b": "har"}, "没有波动"),
    ],
)
def test_bad_calls_become_readable_errors(name, args, message):
    assert message in json.loads(run_tool(name, args))["error"]


def test_search_returns_citable_ids():
    hits = json.loads(run_tool("search_notes", {"query": "QLIKE 是什么"}))["hits"]
    assert hits[0]["id"].startswith("loss-functions#")
    assert default_index().search("zzzz qqqq") == []
