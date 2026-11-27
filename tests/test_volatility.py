import numpy as np
import pandas as pd
import pytest

from pythia.backtest import run_position_backtest
from pythia.volatility import (
    forecast_vol, qlike, vol_features, vol_target, vol_target_position, walk_forward_vol,
)


def garch_prices(n=1200, seed=0):
    """Giá giả lập có volatility clustering (GARCH(1,1)) -> biến động dự báo được."""
    rng = np.random.default_rng(seed)
    var, r = 0.0004, np.empty(n)
    for i in range(n):
        r[i] = np.sqrt(var) * rng.standard_normal()
        var = 0.00002 + 0.1 * r[i] ** 2 + 0.85 * var
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.date_range("2018-01-01", periods=n, freq="D")
    spread = np.abs(rng.normal(0, 0.005, n))
    return pd.DataFrame({"open": close, "high": close * (1 + spread), "low": close * (1 - spread),
                         "close": close, "volume": 1.0}, index=idx)


def test_vol_target_is_forward_window():
    df = garch_prices(100)
    r = np.log(df["close"]).diff()
    y = vol_target(df, 5)
    expected = np.log(np.sqrt((r.iloc[11:16] ** 2).mean()))
    assert y.iloc[10] == pytest.approx(expected)
    assert y.iloc[-5:].isna().all()


def test_vol_features_do_not_look_ahead():
    df = garch_prices(400)
    base = vol_features(df)
    changed = df.copy()
    changed.iloc[300:, :4] *= 2
    pd.testing.assert_frame_equal(base.iloc[:300], vol_features(changed).iloc[:300])


def test_walk_forward_vol_beats_naive_on_garch():
    df = garch_prices()
    oos = walk_forward_vol(vol_features(df), vol_target(df, 5), 5, min_train=400, retrain_every=50)
    d = oos.dropna(subset=["actual"])
    assert qlike(d["actual"], d["har"]).mean() < qlike(d["actual"], d["naive"]).mean()


def test_smearing_keeps_forecast_level_unbiased():
    # Không hiệu chỉnh thì exp(E[log vol]) thấp hơn hẳn mức RMS thực tế khi horizon = 1
    df = garch_prices()
    oos = walk_forward_vol(vol_features(df), vol_target(df, 1), 1, min_train=400, retrain_every=50)
    d = oos.dropna(subset=["actual"])
    ratio = np.sqrt((d["actual"] ** 2).mean()) / np.sqrt((d["har"] ** 2).mean())
    assert 0.8 < ratio < 1.25


def test_forecast_vol_outputs():
    v = forecast_vol(garch_prices(), 5, 365)
    assert v.best in v.latest and all(x > 0 for x in v.latest.values())
    assert 0 <= v.percentile <= 1


def test_vol_target_position_caps_at_one():
    pred = pd.Series([0.01, 0.05], index=pd.date_range("2020-01-01", periods=2))
    pos = vol_target_position(pred, target_ann=0.40, periods_per_year=365)
    assert pos.iloc[0] == 1.0                                   # 0.40 / 0.19 -> giới hạn 100%
    assert pos.iloc[1] == pytest.approx(0.40 / (0.05 * np.sqrt(365)))


def test_position_backtest_full_exposure_equals_buy_hold():
    df = garch_prices(200)
    bt = run_position_backtest(df["close"], {"full": pd.Series(1.0, index=df.index)}, fee_bps=0)
    np.testing.assert_allclose(bt.equity["full"], bt.equity["Mua & giữ"])
