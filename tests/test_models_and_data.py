import numpy as np
import pandas as pd
import pytest

from volagent import data, models


@pytest.fixture
def rv():
    return data.load_rv("sim_calm")


def test_forecast_does_not_use_the_future(rv):
    """把第 700 天之后的数据全部改掉，之前的预测必须一个都不变。"""
    changed = rv.copy()
    changed.iloc[700:] *= 50
    before = models.rolling_forecasts(rv.iloc[:800], 500).iloc[:201]
    after = models.rolling_forecasts(changed.iloc[:800], 500).iloc[:201]
    pd.testing.assert_frame_equal(before[list(models.MODELS)], after[list(models.MODELS)])


def test_har_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    rv = np.full(30_000, 1.0)
    for t in range(22, len(rv)):
        rv[t] = (
            0.1
            + 0.35 * rv[t - 1]
            + 0.35 * rv[t - 5 : t].mean()
            + 0.2 * rv[t - 22 : t].mean()
            + 0.05 * rng.standard_normal()
        )
    coef = models.fit_har(rv)["coef"]
    assert coef["daily"] == pytest.approx(0.35, abs=0.03)
    assert coef["weekly"] == pytest.approx(0.35, abs=0.05)
    assert coef["monthly"] == pytest.approx(0.20, abs=0.05)


def test_losses():
    actual, forecast = np.array([2.0]), np.array([1.0])
    assert models.loss_series(actual, forecast, "mse")[0] == 1
    assert models.loss_series(actual, forecast, "qlike")[0] == pytest.approx(2 - np.log(2) - 1)
    assert models.loss_series(actual, actual, "qlike")[0] == 0
    # 同样差 0.5，低估（0.5）比高估（1.5）罚得更重
    under, over = models.loss_series(np.ones(2), np.array([0.5, 1.5]), "qlike")
    assert under > over


def test_dm_test_is_antisymmetric_and_rejects_identical_models():
    rng = np.random.default_rng(1)
    a, b = rng.exponential(size=300), rng.exponential(size=300) + 0.5
    ab, ba = models.dm_test(a, b), models.dm_test(b, a)
    assert ab["dm_stat"] == pytest.approx(-ba["dm_stat"])
    assert ab["dm_stat"] < 0 and ab["p_value"] < 0.05
    with pytest.raises(ValueError, match="没有波动"):
        models.dm_test(a, a)


def test_dm_test_false_positive_rate_is_near_5_percent():
    rng = np.random.default_rng(2)
    rejections = [
        models.dm_test(rng.standard_normal(500), rng.standard_normal(500))["p_value"] < 0.05
        for _ in range(1000)
    ]
    assert 0.03 < np.mean(rejections) < 0.08


def test_bars_to_rv_excludes_overnight_jump():
    bars = pd.DataFrame(
        {
            "datetime": [
                "2024-01-02 10:00",
                "2024-01-02 10:05",
                "2024-01-03 10:00",
                "2024-01-03 10:05",
            ],
            "close": [100, 101, 200, 202],  # 隔夜翻倍，不应计入
        }
    )
    out = data.bars_to_rv(bars)
    expected = (100 * np.log(1.01)) ** 2
    assert out["rv"].tolist() == pytest.approx([expected, expected])

    with_open = data.bars_to_rv(bars.assign(open=[99, 100, 198, 200]))
    first_bar = (100 * np.log(100 / 99)) ** 2
    assert with_open["rv"].iloc[0] == pytest.approx(expected + first_bar)


def test_import_bars_then_load(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLAGENT_DATA_DIR", str(tmp_path / "data"))
    source = tmp_path / "bars.csv"
    source.write_text("datetime,close\n2024-01-02 10:00,100\n2024-01-02 10:05,101\n")
    data.import_bars(source, "mine")
    assert len(data.load_rv("mine")) == 1
    with pytest.raises(data.DataError):
        data.import_bars(source, "../escape")


def test_unknown_or_bad_dataset(tmp_path, monkeypatch):
    with pytest.raises(data.DataError, match="sim_calm"):
        data.load_rv("../../etc/passwd")
    monkeypatch.setenv("VOLAGENT_DATA_DIR", str(tmp_path))
    (tmp_path / "bad.csv").write_text("date,rv\n2024-01-02,1\n2024-01-03,-1\n")
    with pytest.raises(data.DataError, match="不大于 0"):
        data.load_rv("bad")
