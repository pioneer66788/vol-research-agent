"""工具层：模型只能通过这里定义的工具接触数据和计算。

每个工具都有 Pydantic 参数模型：它既生成给模型看的 JSON Schema，也在执行前校验参数。
出错时返回 {"error": ...} 而不是抛异常，让模型有机会改正参数后重试。
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

import pandas as pd
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import data, models, rag

ModelName = Literal["rw", "ma22", "har"]
LossName = Literal["mse", "qlike"]

# 随结果一起返回，让模型和核查器都知道“22 日”是模型名称的一部分
MODEL_NAMES = {"rw": "随机游走", "ma22": "过去 22 日均值", "har": "HAR-RV"}

SAVE_REPORT = "save_report"  # 唯一有副作用的工具，执行前必须由人批准


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")  # 模型编造的参数名会直接报错


class NoArgs(Args):
    pass


class DatasetArgs(Args):
    dataset: str = Field(description="数据集名字，例如 sim_calm。不确定时先调用 list_datasets")


class WindowArgs(DatasetArgs):
    window: int = Field(500, ge=60, le=2000, description="滚动估计窗口的天数")


class DMArgs(WindowArgs):
    model_a: ModelName
    model_b: ModelName
    loss: LossName = "qlike"


class ForecastArgs(WindowArgs):
    model: ModelName = "har"


class SearchArgs(Args):
    query: str = Field(min_length=2, description="检索词，用中文或英文术语")
    k: int = Field(3, ge=1, le=5)


class ReportArgs(Args):
    title: str = Field(min_length=1, max_length=80)
    body: str = Field(min_length=1, description="Markdown 正文")


@tool(args_schema=NoArgs)
def list_datasets() -> dict:
    """列出可用的日度已实现方差（RV）数据集。"""
    return {"datasets": sorted(data.dataset_paths())}


@tool(args_schema=DatasetArgs)
def describe_rv(dataset: str) -> dict:
    """RV 的描述性统计：天数、起止日期、均值、中位数、最大值及日期、自相关。"""
    rv = data.load_rv(dataset)
    return {
        "dataset": dataset,
        "unit": "百分比收益率的平方",
        "n_days": len(rv),
        "start": str(rv.index[0].date()),
        "end": str(rv.index[-1].date()),
        "mean": rv.mean(),
        "median": rv.median(),
        "std": rv.std(),
        "max": rv.max(),
        "max_date": str(rv.idxmax().date()),
        "autocorr_lag1": rv.autocorr(1),
        "autocorr_lag22": rv.autocorr(22),
    }


@tool(args_schema=DatasetArgs)
def fit_har(dataset: str) -> dict:
    """在全样本上拟合 HAR-RV 回归，返回系数、Newey-West t 值和 R2（样本内结果）。"""
    return {"dataset": dataset, **models.fit_har(data.load_rv(dataset).to_numpy())}


@lru_cache(maxsize=16)
def _forecasts(path: str, mtime: float, dataset: str, window: int) -> pd.DataFrame:
    """滚动预测较慢，按“文件+修改时间+窗口”缓存；文件一改就会重算。"""
    return models.rolling_forecasts(data.load_rv(dataset), window)


def _get_forecasts(dataset: str, window: int) -> pd.DataFrame:
    path = data.dataset_paths().get(dataset)
    if path is None:
        data.load_rv(dataset)  # 复用同一条“不存在”的错误信息
    return _forecasts(str(path), path.stat().st_mtime, dataset, window)


@tool(args_schema=WindowArgs)
def compare_forecasts(dataset: str, window: int = 500) -> dict:
    """滚动样本外比较 rw（随机游走）、ma22（22 日均值）、har 的 MSE 和 QLIKE，越小越好。

    只给出平均损失，不能说明差异是否显著；要判断显著性请用 dm_test。
    """
    frame = _get_forecasts(dataset, window)
    actual = frame["actual"].to_numpy()
    table = {
        loss: {
            m: models.loss_series(actual, frame[m].to_numpy(), loss).mean() for m in models.MODELS
        }
        for loss in models.LOSSES
    }
    return {
        "dataset": dataset,
        "window": window,
        "n_forecasts": len(frame),
        "models": MODEL_NAMES,
        "loss": table,
        "best": {loss: min(row, key=row.get) for loss, row in table.items()},
    }


@tool(args_schema=DMArgs)
def dm_test(
    dataset: str, model_a: str, model_b: str, loss: str = "qlike", window: int = 500
) -> dict:
    """Diebold-Mariano 检验：两个模型的样本外损失是否有显著差异。

    d = loss_a - loss_b，mean_diff 为负表示 model_a 的平均损失更小。
    """
    frame = _get_forecasts(dataset, window)
    actual = frame["actual"].to_numpy()
    result = models.dm_test(
        models.loss_series(actual, frame[model_a].to_numpy(), loss),
        models.loss_series(actual, frame[model_b].to_numpy(), loss),
    )
    better = model_a if result["mean_diff"] < 0 else model_b
    return {
        "dataset": dataset,
        "window": window,
        "loss": loss,
        "model_a": model_a,
        "model_b": model_b,
        "models": {m: MODEL_NAMES[m] for m in (model_a, model_b)},
        **result,
        "p_value_text": "<0.0001" if result["p_value"] < 1e-4 else f"{result['p_value']:.4f}",
        "lower_loss": better,
        "significant_at_5pct": result["p_value"] < 0.05,
    }


@tool(args_schema=ForecastArgs)
def forecast_next(dataset: str, model: str = "har", window: int = 500) -> dict:
    """用一个模型预测数据集最后一天之后的下一个交易日的 RV。"""
    rv = data.load_rv(dataset)
    forecast = models.forecast_next(rv.to_numpy(), model, window)
    return {
        "dataset": dataset,
        "model": model,
        "model_name": MODEL_NAMES[model],
        "window": window,
        "last_date": str(rv.index[-1].date()),
        "rv_forecast": forecast,
        "daily_vol_pct": forecast**0.5,
    }


@tool(args_schema=SearchArgs)
def search_notes(query: str, k: int = 3) -> dict:
    """检索波动率与预测评估的知识笔记。解释概念时使用，并用返回的 id 标注出处。"""
    hits = rag.default_index().search(query, k)
    return {
        "hits": [
            {"id": c.id, "title": c.title, "text": c.text, "score": score} for c, score in hits
        ]
    }


@tool(SAVE_REPORT, args_schema=ReportArgs)
def save_report(title: str, body: str) -> dict:
    """把 Markdown 报告保存到本地。只在用户明确要求保存时使用；执行前会请求用户批准。"""
    raise RuntimeError("save_report 必须经过 Agent 的审批流程执行")


TOOLS: dict[str, BaseTool] = {
    t.name: t
    for t in (
        list_datasets,
        describe_rv,
        fit_har,
        compare_forecasts,
        dm_test,
        forecast_next,
        search_notes,
        save_report,
    )
}


def _round(value):
    """保留 6 位有效数字，减少 token，也避免模型抄写一长串小数。"""
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    if isinstance(value, float):  # numpy.float64 也是 float 的子类
        return float(f"{value:.6g}")
    return value


def error_json(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


def validate_args(name: str, args: dict) -> dict:
    """校验参数并补全默认值。"""
    if name not in TOOLS:
        raise ValueError(f"没有名为 {name!r} 的工具。可用工具：{', '.join(TOOLS)}")
    return TOOLS[name].args_schema(**args).model_dump()


def run_tool(name: str, args: dict) -> str:
    """执行无副作用的工具，始终返回 JSON 字符串。

    只把“参数或数据不对”变成错误信息；程序自身的 bug 照常抛出，不掩盖。
    """
    try:
        checked = validate_args(name, args)
        return json.dumps(_round(TOOLS[name].func(**checked)), ensure_ascii=False)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return error_json(f"参数错误：{details}")
    except ValueError as exc:
        return error_json(str(exc))
