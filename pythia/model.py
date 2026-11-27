"""Mô hình dự báo xác suất tăng giá + kiểm định walk-forward."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .features import add_target, build_features


def make_model(seed: int = 42) -> HistGradientBoostingClassifier:
    # Cố tình giữ mô hình "nông" + regularize mạnh: dữ liệu tài chính rất nhiễu, dễ overfit
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=seed,
    )


@dataclass
class ForecastResult:
    oos: pd.DataFrame          # dự báo ngoài mẫu: prob_up, target, future_ret
    latest_prob: float         # xác suất tăng cho phiên mới nhất
    latest_date: pd.Timestamp
    expected_move: float       # biên độ ±1σ dự kiến trong horizon
    auc: float
    accuracy: float
    base_rate: float           # tỉ lệ "tăng" trong giai đoạn kiểm định (baseline luôn đoán tăng)
    feature_names: list


def prepare(df: pd.DataFrame, horizon: int, extras: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = build_features(df, extras)
    y = add_target(df, horizon)
    return X, y


def walk_forward(
    X: pd.DataFrame,
    y: pd.DataFrame,
    horizon: int,
    min_train: int = 500,
    retrain_every: int = 30,
) -> pd.DataFrame:
    """Huấn luyện lại định kỳ, chỉ dùng dữ liệu quá khứ.

    Purge: nhãn của ngày i chỉ biết được vào ngày i+horizon, nên khi dự báo cho
    ngày s, chỉ được train trên các dòng i <= s - horizon.
    """
    # Bỏ phần đầu chưa đủ dữ liệu cho các rolling window (MA200...)
    valid = X.notna().mean(axis=1) > 0.8
    first = int(np.argmax(valid.values))
    X, y = X.iloc[first:], y.iloc[first:]

    n = len(X)
    probs = pd.Series(np.nan, index=X.index)
    start = min_train + horizon
    for s in range(start, n, retrain_every):
        train_end = s - horizon + 1          # dòng cuối được train: s - horizon
        y_tr = y["target"].iloc[:train_end]
        mask = y_tr.notna()
        X_tr, y_tr = X.iloc[:train_end][mask], y_tr[mask]
        if y_tr.nunique() < 2:
            continue
        model = make_model().fit(X_tr, y_tr)
        block = slice(s, min(s + retrain_every, n))
        probs.iloc[block] = model.predict_proba(X.iloc[block])[:, 1]

    out = y.copy()
    out["prob_up"] = probs
    return out.dropna(subset=["prob_up"])


def score(oos: pd.DataFrame) -> tuple[float, float, float]:
    """(AUC, accuracy, tỉ lệ phiên tăng) trên các dòng đã biết kết quả."""
    scored = oos.dropna(subset=["target"])
    auc = roc_auc_score(scored["target"], scored["prob_up"]) if scored["target"].nunique() > 1 else float("nan")
    accuracy = float(((scored["prob_up"] > 0.5) == (scored["target"] == 1)).mean())
    return float(auc), accuracy, float(scored["target"].mean())


def forecast(df: pd.DataFrame, horizon: int, extras: dict | None = None, retrain_every: int = 30) -> ForecastResult:
    X, y = prepare(df, horizon, extras)
    oos = walk_forward(X, y, horizon, retrain_every=retrain_every)

    auc, accuracy, base_rate = score(oos)

    # Mô hình cuối: train trên toàn bộ nhãn đã biết, dự báo cho phiên mới nhất
    mask = y["target"].notna() & (X.notna().mean(axis=1) > 0.8)
    final = make_model().fit(X[mask], y["target"][mask])
    latest_prob = float(final.predict_proba(X.iloc[[-1]])[:, 1][0])

    daily_vol = np.log(df["close"]).diff().rolling(20).std().iloc[-1]
    expected_move = float(daily_vol * np.sqrt(horizon))

    return ForecastResult(
        oos=oos,
        latest_prob=latest_prob,
        latest_date=X.index[-1],
        expected_move=expected_move,
        auc=float(auc),
        accuracy=accuracy,
        base_rate=base_rate,
        feature_names=list(X.columns),
    )
