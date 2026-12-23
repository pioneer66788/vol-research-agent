"""生成内置的模拟数据。它们不是真实行情，只用于演示和测试。

对数方差 = 慢速 AR(1) + 快速 AR(1)，每天模拟 48 根 5 分钟收益率，再平方求和得到 RV。
sim_stress 在样本后段额外加入一段持续约 120 天的高波动时期。
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parents[1] / "src" / "volagent" / "sample_data"
BARS_PER_DAY = 48


def simulate(seed: int, days: int, stress: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    slow, fast = 0.0, 0.0
    rv = np.empty(days)
    for t in range(days):
        slow = 0.985 * slow + 0.09 * rng.standard_normal()
        fast = 0.55 * fast + 0.32 * rng.standard_normal()
        log_var = 0.2 + slow + fast
        if stress and 1000 <= t < 1120:
            log_var += 1.3
        bar_sd = np.sqrt(np.exp(log_var) / BARS_PER_DAY)
        rv[t] = np.sum((bar_sd * rng.standard_normal(BARS_PER_DAY)) ** 2)
    dates = pd.bdate_range("2019-01-02", periods=days).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "rv": rv.round(6)})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    simulate(20260101, 1500, stress=False).to_csv(OUT / "sim_calm.csv", index=False)
    simulate(20260102, 1500, stress=True).to_csv(OUT / "sim_stress.csv", index=False)
    print("已写入", OUT)
