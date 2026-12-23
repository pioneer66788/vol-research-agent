"""Backtest non-overlapping five-session market variance proxies."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

from volagent import models


def experiment(path):
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(next(n for n in archive.namelist() if n.lower().endswith(".csv")))
    daily = {}
    for line in raw.decode("latin1").splitlines():
        fields = line.split(",")
        day = fields[0].strip()
        if len(day) == 8 and day.isdigit() and "19900101" <= day <= "20251231":
            market, rf = float(fields[1]), float(fields[4])
            if day in daily or min(market, rf) <= -99:
                raise ValueError(day)
            daily[day] = (market + rf) ** 2
    series = pd.Series(daily).sort_index()
    blocks = series.rolling(5).sum().iloc[4::5]
    if len(blocks) < 600 or (blocks <= 0).any():
        raise ValueError("Insufficient or invalid blocks")
    frame = models.rolling_forecasts(blocks, 500)
    report = dict(
        csv_sha256=hashlib.sha256(raw).hexdigest(),
        start=frame.index[0],
        end=frame.index[-1],
        forecasts=len(frame),
    )
    for metric in models.LOSSES:
        losses = {
            m: models.loss_series(frame.actual.to_numpy(), frame[m].to_numpy(), metric)
            for m in models.MODELS
        }
        report[metric] = {m: float(v.mean()) for m, v in losses.items()}
        report[metric + "_har_vs_rw"] = models.dm_test(losses["har"], losses["rw"])
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(Path(sys.argv[1])), indent=2))
