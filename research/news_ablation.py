"""Ablation: feature tin tức (GDELT, Fear & Greed) có giúp dự báo biến động / xu hướng không?

Chạy từ thư mục gốc: python research/news_ablation.py [BTC-USD,GC=F,...]  (mất ~15-25 phút)
So sánh trên giai đoạn kiểm định ngoài mẫu từ 06/2019. Cột HAR/GBM = % giảm QLIKE so với naive.
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from pythia.data import get_asset, load_prices, load_extras
from pythia.news import load_news_history, load_fear_greed, news_features
from pythia.volatility import vol_features, vol_target, walk_forward_vol, qlike, HAR_COLS
from pythia.model import prepare, walk_forward

CUT = "2019-06-01"
assets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["BTC-USD", "ETH-USD", "GC=F", "E1VFVN30.VN", "FPT.VN", "VCB.VN"]
fng = load_fear_greed()


def harx(X, y, h, cols, min_train=500, every=30):
    ok = X[HAR_COLS + ["lrv_66"]].notna().all(axis=1).values
    first = int(np.argmax(ok)); X, y = X.iloc[first:], y.iloc[first:]
    Z = X[HAR_COLS + cols].copy(); Z[cols] = Z[cols].fillna(0)
    pred = pd.Series(np.nan, index=X.index)
    for s in range(min_train + h, len(X), every):
        te = s - h + 1
        m = y.iloc[:te].notna() & Z.iloc[:te][HAR_COLS].notna().all(axis=1)
        lr = LinearRegression().fit(Z.iloc[:te][m], y.iloc[:te][m])
        fit = lr.predict(Z.iloc[:te][m])
        smear = np.sqrt(np.mean(np.exp(2 * (y.iloc[:te][m].values - fit))))
        b = Z.iloc[s:s + every]
        pred.loc[b.index] = np.exp(lr.predict(b)) * smear
    return pred


rows = []
for t in assets:
    cfg = get_asset(t)
    df = load_prices(cfg.ticker); ex = load_extras(cfg)
    news = load_news_history(cfg.news_query)
    nf = news_features(df.index, news, fng if cfg.fear_greed else None)
    for h in (5, 20):
        Xb = vol_features(df, ex); y = vol_target(df, h)
        Xn = pd.concat([Xb, nf], axis=1)
        ob = walk_forward_vol(Xb, y, h); on = walk_forward_vol(Xn, y, h)
        idx = ob.index[ob.index >= CUT].intersection(on.index)
        cols = ["news_attn_z90", "news_tone_z90"] + (["fng_extreme"] if "fng" in nf else [])
        hx = harx(Xn, y, h, cols).reindex(idx)
        a = ob.loc[idx, "actual"]
        q = lambda p: qlike(a, p).mean()
        base_n = q(ob.loc[idx, "naive"])
        r = dict(asset=t, h=h, n=len(idx),
                 HAR=1 - q(ob.loc[idx, "har"]) / base_n, HARX_news=1 - q(hx) / base_n,
                 GBM=1 - q(ob.loc[idx, "gbm"]) / base_n, GBM_news=1 - q(on.loc[idx, "gbm"]) / base_n)
        # Xu hướng
        Xt, yt = prepare(df, h)
        Xtn = pd.concat([Xt, nf], axis=1)
        tb, tn = walk_forward(Xt, yt, h), walk_forward(Xtn, yt, h)
        ii = tb.index[tb.index >= CUT].intersection(tn.index); ii = ii[tb.loc[ii, "target"].notna()]
        r["AUC"] = roc_auc_score(tb.loc[ii, "target"], tb.loc[ii, "prob_up"])
        r["AUC_news"] = roc_auc_score(tn.loc[ii, "target"], tn.loc[ii, "prob_up"])
        # Tương quan thô feature tin tức với biến động tương lai (đã trừ hiệu ứng lrv_22) và lợi suất tương lai
        resid = (y - Xb["lrv_22"]).rename("resid")
        fut = (df["close"].shift(-h) / df["close"] - 1).rename("fut")
        j = pd.concat([nf, resid, fut], axis=1).loc[CUT:].dropna(subset=["resid", "fut"])
        for c in nf.columns:
            r[f"ρvol:{c}"] = j[c].corr(j["resid"], method="spearman")
            r[f"ρret:{c}"] = j[c].corr(j["fut"], method="spearman")
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

pd.DataFrame(rows).to_csv("research/news_ablation.csv", index=False)
