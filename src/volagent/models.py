"""计量模型：HAR-RV、滚动样本外预测、MSE / QLIKE 损失和 DM 检验。

这一层完全不知道 Agent 的存在，可以单独测试，也可以单独拿去做研究。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ("rw", "ma22", "har")
LOSSES = ("mse", "qlike")
MONTH = 22


def har_features(rv: np.ndarray) -> np.ndarray:
    """第 t 行是站在第 t 天收盘后能看到的信息：[1, 日, 周均值, 月均值]。

    前 21 行历史不足，月均值为 NaN。
    """
    s = pd.Series(rv)
    return np.column_stack([np.ones(len(rv)), s, s.rolling(5).mean(), s.rolling(MONTH).mean()])


def newey_west_cov(x: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """OLS 系数的 Newey-West 协方差矩阵，允许残差异方差和自相关。"""
    xe = x * resid[:, None]
    meat = xe.T @ xe
    for lag in range(1, lags + 1):
        gamma = xe[lag:].T @ xe[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(x.T @ x)
    return bread @ meat @ bread


def fit_har(rv: np.ndarray) -> dict:
    """全样本拟合：用第 t 天的特征解释第 t+1 天的 RV。"""
    if len(rv) < 60:
        raise ValueError(f"HAR 至少需要 60 天数据，当前只有 {len(rv)} 天")
    x = har_features(rv)[MONTH - 1 : -1]
    y = rv[MONTH:]
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    lags = int(4 * (len(y) / 100) ** (2 / 9))
    se = np.sqrt(np.diag(newey_west_cov(x, resid, lags)))
    names = ("const", "daily", "weekly", "monthly")
    return {
        "n_obs": len(y),
        "coef": dict(zip(names, beta.tolist(), strict=True)),
        "t_stat": dict(zip(names, (beta / se).tolist(), strict=True)),
        "r2": float(1 - resid @ resid / np.sum((y - y.mean()) ** 2)),
        "hac_lags": lags,
    }


def _har_one_step(rv: np.ndarray, window: int) -> float:
    """只用最近 window 天估计 HAR，预测下一天。"""
    recent = rv[-window:]
    x = har_features(recent)
    beta, *_ = np.linalg.lstsq(x[MONTH - 1 : -1], recent[MONTH:], rcond=None)
    # 线性 HAR 可能给出非正预测，QLIKE 会因此失效，所以截断在窗口内的最小 RV。
    return float(max(x[-1] @ beta, recent.min()))


def forecast_next(rv: np.ndarray, model: str, window: int) -> float:
    """站在最后一天收盘后，预测下一天的 RV。"""
    if model not in MODELS:
        raise ValueError(f"未知模型 {model!r}，可选：{MODELS}")
    if window < 60:
        raise ValueError("window 至少为 60")
    if len(rv) < window:
        raise ValueError(f"数据只有 {len(rv)} 天，少于 window={window}")
    if model == "rw":
        return float(rv[-1])
    if model == "ma22":
        return float(rv[-MONTH:].mean())
    return _har_one_step(rv, window)


def rolling_forecasts(rv: pd.Series, window: int) -> pd.DataFrame:
    """逐日向前滚动。预测第 t 天时只传入 values[:t]，从结构上避免偷看未来。"""
    values = rv.to_numpy()
    if len(values) < window + 30:
        raise ValueError(f"window={window} 时至少需要 {window + 30} 天，当前 {len(values)} 天")
    rows = [
        {"actual": values[t], **{m: forecast_next(values[:t], m, window) for m in MODELS}}
        for t in range(window, len(values))
    ]
    return pd.DataFrame(rows, index=rv.index[window:])


def loss_series(actual: np.ndarray, forecast: np.ndarray, loss: str) -> np.ndarray:
    """每一天的损失。两种损失都是越小越好。"""
    if loss == "mse":
        return (actual - forecast) ** 2
    if loss == "qlike":
        ratio = actual / forecast
        return ratio - np.log(ratio) - 1
    raise ValueError(f"未知损失 {loss!r}，可选：{LOSSES}")


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray) -> dict:
    """一步预测的 Diebold-Mariano 检验（双侧）。

    d = loss_a - loss_b。均值为负说明 a 的平均损失更小。
    长期方差用 Newey-West，统计量做 Harvey-Leybourne-Newbold 小样本修正（h = 1）。
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    centered = d - d.mean()
    lags = int(np.floor(n ** (1 / 3)))
    variance = centered @ centered / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centered[lag:] @ centered[:-lag]) / n
    if variance <= 1e-300:
        raise ValueError("两个模型的损失差没有波动，无法做 DM 检验（是否选了同一个模型？）")
    stat = d.mean() / np.sqrt(variance / n) * np.sqrt((n - 1) / n)
    return {
        "n_obs": n,
        "mean_diff": float(d.mean()),
        "dm_stat": float(stat),
        "p_value": float(2 * stats.t.sf(abs(stat), df=n - 1)),
        "hac_lags": lags,
    }
