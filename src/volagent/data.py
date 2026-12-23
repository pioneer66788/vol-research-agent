"""数据层：读取日度已实现方差（RV），以及把日内 K 线聚合成 RV。

RV 的单位统一为“百分比收益率的平方”。例如 RV = 1.44 表示当天波动率约 1.2%。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_DIR = Path(__file__).parent / "sample_data"


class DataError(ValueError):
    """数据不存在或不合格。工具层会把它变成模型能读懂的错误信息。"""


def user_data_dir() -> Path:
    return Path(os.environ.get("VOLAGENT_DATA_DIR", "data"))


def dataset_paths() -> dict[str, Path]:
    """用户目录里的同名文件会覆盖内置样本。"""
    paths: dict[str, Path] = {}
    for folder in (SAMPLE_DIR, user_data_dir()):
        if folder.is_dir():
            for path in sorted(folder.glob("*.csv")):
                paths[path.stem] = path
    return paths


def load_rv(name: str) -> pd.Series:
    """按名字读取一条 RV 序列。只查已登记的名字，所以无法借此读取任意文件。"""
    paths = dataset_paths()
    if name not in paths:
        raise DataError(f"数据集 {name!r} 不存在。可用数据集：{', '.join(paths) or '（无）'}")
    frame = pd.read_csv(paths[name])
    if not {"date", "rv"} <= set(frame.columns):
        raise DataError(f"{name} 必须包含 date 和 rv 两列，实际为 {list(frame.columns)}")
    rv = pd.Series(
        frame["rv"].to_numpy(dtype=float), index=pd.DatetimeIndex(frame["date"]), name="rv"
    )
    if rv.index.has_duplicates:
        raise DataError(f"{name} 有重复日期")
    if not np.isfinite(rv).all() or (rv <= 0).any():
        raise DataError(f"{name} 含有缺失、非数或不大于 0 的 RV")
    return rv.sort_index()


def bars_to_rv(bars: pd.DataFrame) -> pd.DataFrame:
    """把日内 K 线（datetime, close，可选 open）聚合成日度 RV。

    只在同一天内部求收益率，因此不会把隔夜跳空算进日内 RV。
    有 open 列时，会补上每天第一根 K 线自身的 open→close 收益率。
    """
    if not {"datetime", "close"} <= set(bars.columns):
        raise DataError("K 线文件必须包含 datetime 和 close 两列")
    bars = bars.assign(datetime=pd.to_datetime(bars["datetime"])).sort_values("datetime")
    if bars["datetime"].duplicated().any():
        raise DataError("K 线文件有重复时间戳")
    price_columns = [c for c in ("open", "close") if c in bars.columns]
    prices = bars[price_columns].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise DataError("K 线文件含有缺失或不大于 0 的价格")

    day = bars["datetime"].dt.normalize()
    log_close = np.log(bars["close"].astype(float))
    returns = 100 * log_close.groupby(day).diff()
    if "open" in bars.columns:
        returns = returns.fillna(100 * (log_close - np.log(bars["open"].astype(float))))

    rv = (returns**2).groupby(day).sum(min_count=1).dropna()
    rv = rv[rv > 0]
    if rv.empty:
        raise DataError("没有算出任何有效的 RV，请检查每天是否至少有两根 K 线")
    return pd.DataFrame({"date": rv.index.strftime("%Y-%m-%d"), "rv": rv.to_numpy()})


def import_bars(source: Path, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise DataError("数据集名字只能包含字母、数字、下划线和连字符")
    out = user_data_dir() / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    bars_to_rv(pd.read_csv(source)).to_csv(out, index=False)
    return out
