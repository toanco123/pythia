"""Dự báo biến động (realized volatility) trong N phiên tới.

Biến động dễ dự báo hơn hướng giá rất nhiều vì nó có tính "nhớ" (volatility clustering):
giai đoạn biến động mạnh thường kéo dài, giai đoạn êm cũng vậy.

Mọi biến động ở đây tính theo đơn vị *ngày* (std của log-return), năm hóa khi hiển thị.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .features import _align

EPS = 1e-4  # sàn biến động ngày, tránh log(0) khi giá đứng yên


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def realized_vol(r: pd.Series, window: int) -> pd.Series:
    """sqrt(trung bình r²) trong `window` phiên gần nhất (bao gồm hôm nay)."""
    return np.sqrt((r**2).rolling(window).mean())


def parkinson_vol(df: pd.DataFrame, window: int) -> pd.Series:
    """Ước lượng biến động từ biên độ high/low: hiệu quả hơn chỉ dùng giá đóng cửa."""
    hl = np.log(df["high"] / df["low"]) ** 2 / (4 * np.log(2))
    return np.sqrt(hl.rolling(window).mean())


def vol_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """log biến động thực tế của các phiên t+1 .. t+horizon (biết được vào ngày t+horizon)."""
    r = log_returns(df["close"])
    fwd = np.sqrt((r**2).rolling(horizon).mean().shift(-horizon))
    return np.log(fwd.clip(lower=EPS))


HAR_COLS = ["lrv_1", "lrv_5", "lrv_22"]


def vol_features(df: pd.DataFrame, extras: dict | None = None) -> pd.DataFrame:
    r = log_returns(df["close"])
    out = pd.DataFrame(index=df.index)
    out["lrv_1"] = np.log(r.abs().clip(lower=EPS))
    for n in (5, 22, 66):
        out[f"lrv_{n}"] = np.log(realized_vol(r, n).clip(lower=EPS))
    for n in (5, 22):
        out[f"lpk_{n}"] = np.log(parkinson_vol(df, n).clip(lower=EPS))
    out["lrv_ewma"] = np.log(np.sqrt((r**2).ewm(alpha=0.06, adjust=False).mean()).clip(lower=EPS))
    out["vol_trend"] = out["lrv_5"] - out["lrv_66"]
    # Hiệu ứng đòn bẩy: giá giảm mạnh thường kéo theo biến động tăng
    out["ret_5d"] = r.rolling(5).sum()
    out["ret_22d"] = r.rolling(22).sum()
    out["neg_ret_5d"] = r.clip(upper=0).rolling(5).sum()
    out["dd_66d"] = df["close"] / df["close"].rolling(66).max() - 1
    out["dow"] = df.index.dayofweek

    if extras:
        dxy = extras.get("dxy")
        if dxy is not None and len(dxy):
            out["dxy_lrv_22"] = _align(np.log(realized_vol(log_returns(dxy), 22).clip(lower=EPS)), df.index)
        funding = extras.get("funding")
        if funding is not None and len(funding):
            f = funding.sort_index()
            cols = {
                "funding_abs_7d": f.abs().rolling(7).mean(),
                "funding_7d": f.rolling(7).mean(),
                "funding_z90": (f - f.rolling(90).mean()) / f.rolling(90).std(),
            }
            for name, s in cols.items():
                out[name] = _align(s, df.index)
                out.loc[out.index < f.index.min(), name] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------------ Mô hình
MODELS = {
    "naive": "Naive (biến động 22 phiên qua)",
    "ewma": "EWMA (λ = 0.94)",
    "har": "HAR (hồi quy tuyến tính)",
    "gbm": "Gradient boosting (đầy đủ features)",
}


def _fit_predict(kind: str, X_tr, y_tr, X_te) -> np.ndarray:
    """Trả về biến động ngày (mức, không phải log), đã hiệu chỉnh lệch.

    Mô hình học trên log-vol nên exp(dự báo) là *trung vị*, thấp hơn mức RMS thực tế
    (bất đẳng thức Jensen, rất nặng khi horizon ngắn). Hiệu chỉnh kiểu Duan smearing:
    nhân với sqrt(mean(exp(2·residual))) để ra biến động RMS, dùng được cho ±σ và vol-targeting.
    """
    if kind == "har":
        cols = HAR_COLS
        m = LinearRegression().fit(X_tr[cols], y_tr)
        fit_tr, pred = m.predict(X_tr[cols]), m.predict(X_te[cols])
    else:
        m = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=50,
            l2_regularization=1.0, random_state=42,
        ).fit(X_tr, y_tr)
        fit_tr, pred = m.predict(X_tr), m.predict(X_te)
    smear = np.sqrt(np.mean(np.exp(2 * (y_tr.values - fit_tr))))
    return np.exp(pred) * smear


def walk_forward_vol(
    X: pd.DataFrame, y: pd.Series, horizon: int, min_train: int = 500, retrain_every: int = 30
) -> pd.DataFrame:
    """Dự báo ngoài mẫu cho mọi mô hình. Cùng logic purge như mô hình xu hướng:
    dự báo cho ngày s chỉ được train trên dòng i <= s - horizon (nhãn đã biết)."""
    ok = X[HAR_COLS + ["lrv_66"]].notna().all(axis=1).values
    first = int(np.argmax(ok))
    X, y = X.iloc[first:], y.iloc[first:]
    n = len(X)

    # Tất cả cột là biến động ngày ở dạng mức (RMS)
    preds = {k: pd.Series(np.nan, index=X.index) for k in MODELS}
    preds["naive"] = np.exp(X["lrv_22"])
    preds["ewma"] = np.exp(X["lrv_ewma"])

    for s in range(min_train + horizon, n, retrain_every):
        train_end = s - horizon + 1
        y_tr = y.iloc[:train_end]
        mask = y_tr.notna() & X.iloc[:train_end][HAR_COLS].notna().all(axis=1)
        X_tr, y_tr = X.iloc[:train_end][mask], y_tr[mask]
        block = X.iloc[s:min(s + retrain_every, n)]
        for kind in ("har", "gbm"):
            preds[kind].loc[block.index] = _fit_predict(kind, X_tr, y_tr, block)

    out = pd.DataFrame(preds)
    out["actual"] = np.exp(y)
    start = X.index[min_train + horizon] if n > min_train + horizon else X.index[-1]
    return out.loc[start:].dropna(subset=["har", "gbm"])


def qlike(actual: pd.Series, pred: pd.Series) -> pd.Series:
    """Hàm mất mát QLIKE trên phương sai: chuẩn để so sánh dự báo biến động (Patton 2011).
    = 0 khi dự báo đúng; phạt dự báo *thấp* nặng hơn dự báo cao."""
    ratio = actual**2 / pred**2
    return ratio - np.log(ratio) - 1


def vol_scores(oos: pd.DataFrame) -> pd.DataFrame:
    """Chỉ tính trên các dòng đã biết kết quả."""
    d = oos.dropna(subset=["actual"])
    y = d["actual"]
    base = qlike(y, d["naive"]).mean()
    rows = {}
    for k, label in MODELS.items():
        q = qlike(y, d[k]).mean()
        rows[label] = {
            "QLIKE": q,
            "Tốt hơn naive": 1 - q / base,
            "Sai số điển hình": np.exp(np.log(d[k] / y).abs().median()) - 1,
            "Tương quan": np.corrcoef(np.log(d[k]), np.log(y))[0, 1],
        }
    return pd.DataFrame(rows).T


@dataclass
class VolForecast:
    oos: pd.DataFrame               # biến động ngày dự báo ngoài mẫu từng mô hình + actual
    scores: pd.DataFrame
    best: str                       # key mô hình có MSE thấp nhất ngoài mẫu
    latest: dict                    # key -> biến động ngày dự báo cho phiên tiếp theo
    history_ann: pd.Series          # biến động thực tế N phiên (năm hóa), để xếp hạng
    percentile: float               # vị trí của dự báo hiện tại trong lịch sử
    current_ann: float              # biến động 22 phiên vừa qua (năm hóa)


def forecast_vol(df: pd.DataFrame, horizon: int, periods_per_year: int, extras: dict | None = None,
                 retrain_every: int = 30) -> VolForecast:
    X = vol_features(df, extras)
    y = vol_target(df, horizon)
    oos = walk_forward_vol(X, y, horizon, retrain_every=retrain_every)
    scores = vol_scores(oos)
    keys = list(MODELS)
    best = keys[int(np.argmin(scores["QLIKE"].values))]

    # Mô hình cuối train trên toàn bộ nhãn đã biết -> dự báo cho phiên mới nhất
    mask = y.notna() & X[HAR_COLS + ["lrv_66"]].notna().all(axis=1)
    latest = {
        "naive": float(np.exp(X["lrv_22"].iloc[-1])),
        "ewma": float(np.exp(X["lrv_ewma"].iloc[-1])),
    }
    for kind in ("har", "gbm"):
        latest[kind] = float(_fit_predict(kind, X[mask], y[mask], X.iloc[[-1]])[0])

    ann = np.sqrt(periods_per_year)
    history = (np.exp(y.dropna()) * ann)
    pct = float((history < latest[best] * ann).mean())
    return VolForecast(oos, scores, best, latest, history, pct, float(np.exp(X["lrv_22"].iloc[-1]) * ann))


def regime_label(pct: float) -> tuple[str, str]:
    if pct >= 0.9:
        return "Rất cao", "🔴"
    if pct >= 0.67:
        return "Cao", "🟠"
    if pct >= 0.33:
        return "Bình thường", "🟢"
    return "Thấp", "🔵"


def vol_target_position(pred_daily: pd.Series, target_ann: float, periods_per_year: int, max_exposure: float = 1.0) -> pd.Series:
    """Tỉ trọng nắm giữ = biến động mục tiêu / biến động dự báo (không dùng đòn bẩy)."""
    pred_ann = pred_daily * np.sqrt(periods_per_year)
    return (target_ann / pred_ann).clip(upper=max_exposure)
