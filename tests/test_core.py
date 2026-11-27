import numpy as np
import pandas as pd
import pytest

from pythia.backtest import run_backtest
from pythia.features import add_target, build_features
from pythia.model import walk_forward


def synthetic_prices(n=900, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": rng.integers(1, 100, n)},
        index=idx,
    )


def test_features_do_not_look_ahead():
    df = synthetic_prices()
    base = build_features(df)
    changed = df.copy()
    changed.iloc[600:, :4] *= 3  # sửa giá tương lai
    after = build_features(changed)
    pd.testing.assert_frame_equal(base.iloc[:600], after.iloc[:600])


def test_target_uses_future_close():
    df = synthetic_prices(50)
    y = add_target(df, 5)
    assert y["future_ret"].iloc[0] == pytest.approx(df["close"].iloc[5] / df["close"].iloc[0] - 1)
    assert y["target"].iloc[-5:].isna().all()


def test_walk_forward_never_trains_on_unknown_labels(monkeypatch):
    df = synthetic_prices()
    horizon = 5
    X, y = build_features(df), add_target(df, horizon)
    seen = []

    import pythia.model as m

    real = m.make_model

    class Spy:
        def __init__(self):
            self.inner = real()

        def fit(self, X_tr, y_tr):
            seen.append(X_tr.index[-1])
            self.inner.fit(X_tr, y_tr)
            return self

        def predict_proba(self, X_te):
            seen.append(("pred", X_te.index[0]))
            return self.inner.predict_proba(X_te)

    monkeypatch.setattr(m, "make_model", lambda: Spy())
    walk_forward(X, y, horizon, min_train=200, retrain_every=50)
    pairs = list(zip(seen[0::2], seen[1::2]))
    assert pairs
    for last_train, (_, first_pred) in pairs:
        # nhãn của last_train phải được biết (last_train + horizon <= ngày dự báo)
        assert df.index.get_loc(last_train) + horizon <= df.index.get_loc(first_pred)


def test_backtest_always_in_matches_buy_and_hold():
    df = synthetic_prices(300)
    prob = pd.Series(0.9, index=df.index[100:])
    bt = run_backtest(df["close"], prob, threshold=0.5, fee_bps=0)
    np.testing.assert_allclose(bt.equity["strategy"], bt.equity["buy_hold"])


def test_backtest_always_out_is_flat_minus_nothing():
    df = synthetic_prices(300)
    prob = pd.Series(0.1, index=df.index[100:])
    bt = run_backtest(df["close"], prob, threshold=0.5, fee_bps=10)
    assert (bt.equity["strategy"] == 1).all()


def synthetic_extras(df, seed=1):
    rng = np.random.default_rng(seed)
    # DXY: chỉ ngày làm việc (khác lịch với tài sản giao dịch 7 ngày/tuần)
    bdays = pd.bdate_range(df.index[0], df.index[-1])
    dxy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(bdays)))), index=bdays)
    # Funding: bắt đầu muộn hơn dữ liệu giá
    fidx = df.index[300:]
    funding = pd.Series(rng.normal(0.0003, 0.0005, len(fidx)), index=fidx)
    return {"dxy": dxy, "funding": funding}


def test_external_features_do_not_look_ahead():
    df = synthetic_prices()
    ex = synthetic_extras(df)
    base = build_features(df, ex)
    cut = df.index[600]
    ex2 = {k: v.where(v.index < cut, v * 5) for k, v in ex.items()}
    after = build_features(df, ex2)
    pd.testing.assert_frame_equal(base.loc[: df.index[599]], after.loc[: df.index[599]])


def test_external_features_alignment():
    df = synthetic_prices()
    ex = synthetic_extras(df)
    X = build_features(df, ex)
    # Cuối tuần dùng giá trị DXY của thứ Sáu trước đó
    sat = next(d for d in df.index[100:] if d.dayofweek == 5)
    fri = sat - pd.Timedelta(days=1)
    assert X.loc[sat, "dxy_ret_1d"] == X.loc[fri, "dxy_ret_1d"]
    # Funding trước ngày bắt đầu phải là NaN, không được điền ngược
    assert X.loc[: df.index[299], "funding_1d"].isna().all()
    assert X.loc[df.index[300], "funding_1d"] == pytest.approx(ex["funding"].iloc[0])


def test_forecast_runs_with_extras():
    from pythia.model import forecast

    df = synthetic_prices()
    res = forecast(df, 5, synthetic_extras(df), retrain_every=100)
    assert 0 <= res.latest_prob <= 1
    assert "funding_z90" in res.feature_names and "dxy_ret_5d" in res.feature_names
