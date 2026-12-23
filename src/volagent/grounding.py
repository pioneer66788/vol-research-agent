"""数字核查：回答里的每个数字，都要能在工具返回值里找到来源。

大模型最危险的错误不是“不会算”，而是写出一个看起来很像的数字。
这里不再调用另一个模型做裁判，而是用确定性规则检查，便宜且可复现。

已知盲区（评测里会量化）：
- 仅识别常用标签与数值的直接配对，复杂转述仍可能漏检。
- 未绑定的 0 至 10 整数不检查，否则“3 个模型”这类表述会误报。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

# 数字前面不能紧跟字母、数字或下划线，这样 MA22、sim_1 里的数字不会被当成结论
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])[-−]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
CITATION = re.compile(r"\[[a-z0-9\-]+#\d+\]")
REPORT_FILE = re.compile(r"[\w\-]+\.md\b")  # 报告文件名里的随机编号不是结论
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _numbers_in_json(value) -> Iterable[float]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _numbers_in_json(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers_in_json(item)
    elif isinstance(value, str):
        for token in NUMBER.findall(DATE.sub(" ", value)):
            yield _to_float(token)


def _to_float(token: str) -> float:
    return float(token.replace(",", "").replace("−", "-"))


def _decimals(token: str) -> int | None:
    """返回小数位数；科学计数法返回 None。"""
    if "e" in token.lower():
        return None
    return len(token.partition(".")[2])


def _matches(token: str, source: float) -> bool:
    """把来源数字按回答里的小数位数四舍五入后比较，允许差最后一位的一半。"""
    shown = _to_float(token)
    decimals = _decimals(token)
    tolerance = abs(source) * 5e-3 if decimals is None else 0.5 * 10**-decimals
    # 忽略符号：“低 0.12”和“-0.12”是同一个数的两种写法
    return abs(shown - source) <= tolerance * (1 + 1e-9) + 1e-12


def unsupported_numbers(text: str, tool_outputs: list[str], question: str = "") -> list[str]:
    """返回回答中找不到来源的数字和日期。空列表表示全部有据可查。"""
    records = []
    sources: list[float] = list(_numbers_in_json(question))
    for output in tool_outputs:
        try:
            record = json.loads(output)
            if isinstance(record, dict):
                records.append(record)
            sources += _numbers_in_json(record)
        except json.JSONDecodeError:
            sources += _numbers_in_json(output)

    known_text = question + " ".join(tool_outputs)
    missing = [d for d in DATE.findall(text) if d not in known_text]

    cleaned = DATE.sub(" ", REPORT_FILE.sub(" ", CITATION.sub(" ", text)))
    for match in NUMBER.finditer(cleaned):
        token = match.group().rstrip(",")
        value = _to_float(token)
        bound = bound_values(cleaned[: match.start()], records)
        if bound:
            if not any(_matches(token, s) for s in bound):
                missing.append(token)
            continue
        if _decimals(token) == 0 and 0 <= value <= 10:
            continue
        candidates = list(sources)
        if re.search(r"(低了|下降了|减少了)\s*$", cleaned[: match.start()]):
            candidates.extend(-s for s in sources if s < 0)
        if cleaned[match.end() : match.end() + 1] in ("%", "％"):
            candidates += [s * 100 for s in sources]
        if not any(_matches(token, s) for s in candidates):
            missing.append(token)
    return missing


LABELS = {
    "har": "har",
    "rw": "rw",
    "随机游走": "rw",
    "ma22": "ma22",
    "22日均值": "ma22",
    "rv预测": "rv_forecast",
    "日波动率": "daily_vol_pct",
    "dm统计量": "dm_stat",
    "dm": "dm_stat",
    "均值": "mean",
    "中位数": "median",
    "最大值": "max",
    "一阶自相关": "autocorr_lag1",
    "日": "daily",
    "周": "weekly",
    "月": "monthly",
    "常数": "const",
    "r2": "r2",
}


def bound_values(prefix, records):
    """Constrain explicit claims to matching fields within the current metric."""
    line = re.split(r"[。；;\n]", prefix.lower())[-1].replace(" ", "").removesuffix("+")
    match = re.search("(" + "|".join(LABELS) + r")(?:的)?(?:mse|qlike)?[约为是=:：]*$", line)
    if not match:
        return []
    field = LABELS[match[1]]
    metrics = re.findall("mse|qlike", line)
    values = []
    for record in records:
        rows = [record, record.get("coef", {})]
        losses = record.get("loss")
        if isinstance(losses, dict):
            rows.extend([losses.get(metrics[-1], {})] if metrics else losses.values())
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get(field), (float, int)):
                values.append(row[field])
    return values
