"""Crypto next-day direction model: data, features, training and evaluation.

Class project (BS Artificial Intelligence). Not trading advice.
"""
import json
import time
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATASET_REPO = "rogerdehe/klines-binance"
COINS = ["BTC", "ETH", "BNB", "XRP", "ADA", "SOL", "DOGE", "LINK", "LTC", "AVAX", "DOT", "TRX"]

TRAIN_END = "2022-12-31"   # train: start .. 2022-12-31
VAL_END = "2023-12-31"     # validation (model choice): 2023
                           # test (reported once): 2024-01-01 .. end of data
FEE = 0.001                # 0.1% per position change, for the toy strategy
N_JOBS = -1                # set to 1 in the browser (Pyodide has no threads)

FEATURES = [
    "ret_1", "ret_3", "ret_7", "ret_14", "ret_30",
    "dist_sma7", "dist_sma21", "dist_sma50", "sma7_sma21",
    "rsi14", "vol_7", "vol_30", "vol_ratio", "volume_ratio",
    "hl_range", "close_pos", "btc_ret_1", "btc_ret_7", "btc_dist_sma21",
]


# ----------------------------------------------------------------- data

def load_binance(coins=COINS):
    """Daily spot candles from the public rogerdehe/klines-binance dataset."""
    from huggingface_hub import HfApi, hf_hub_download

    sha = None
    try:
        sha = HfApi().dataset_info(DATASET_REPO).sha
    except Exception:
        pass
    frames = {}
    for c in coins:
        path = hf_hub_download(DATASET_REPO, f"spot/1d/{c}_USDT.parquet",
                               repo_type="dataset", revision=sha)
        df = pd.read_parquet(path)
        frames[c] = clean(df)
    return frames, sha


def clean(df):
    df = df.rename(columns=str.lower)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.normalize()
    df = df[["date", "open", "high", "low", "close", "volume"]].astype(
        {"open": float, "high": float, "low": float, "close": float, "volume": float})
    df = df.drop_duplicates("date").sort_values("date").set_index("date")
    df = df[(df["close"] > 0)]
    return df


GEMINI_SYMBOLS = {"BTC": "btcusd", "ETH": "ethusd", "SOL": "solusd", "XRP": "xrpusd",
                  "DOGE": "dogeusd", "LINK": "linkusd", "LTC": "ltcusd", "AVAX": "avaxusd",
                  "DOT": "dotusd", "ADA": "adausd"}


def load_gemini(coin, drop_partial=True):
    """Last ~year of daily candles from Gemini's public API (no key needed)."""
    url = f"https://api.gemini.com/v2/candles/{GEMINI_SYMBOLS[coin]}/1day"
    req = urllib.request.Request(url, headers={"User-Agent": "class-project-demo"})
    with urllib.request.urlopen(req, timeout=20) as r:
        rows = json.loads(r.read().decode())
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df = clean(df.drop(columns="ts"))
    if drop_partial:
        today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        df = df[df.index < today]   # the candle for today is still open
    return df


# ------------------------------------------------------------- features

def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(up.notna())


def coin_features(df):
    """Every feature on day t uses data up to and including day t's close only."""
    c, v = df["close"], df["volume"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 7, 14, 30):
        f[f"ret_{n}"] = np.log(c / c.shift(n))
    sma7, sma21, sma50 = c.rolling(7).mean(), c.rolling(21).mean(), c.rolling(50).mean()
    f["dist_sma7"] = c / sma7 - 1
    f["dist_sma21"] = c / sma21 - 1
    f["dist_sma50"] = c / sma50 - 1
    f["sma7_sma21"] = sma7 / sma21 - 1
    f["rsi14"] = rsi(c)
    f["vol_7"] = lr.rolling(7).std()
    f["vol_30"] = lr.rolling(30).std()
    f["vol_ratio"] = f["vol_7"] / f["vol_30"]
    f["volume_ratio"] = v / v.rolling(20).mean().replace(0, np.nan)
    f["hl_range"] = (df["high"] - df["low"]) / c
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    f["close_pos"] = ((c - df["low"]) / rng).fillna(0.5)
    # label: did the NEXT day's close finish above today's close?
    nxt = c.shift(-1)
    f["next_ret"] = np.log(nxt / c)
    f["target"] = (nxt > c).astype(float).where(nxt.notna())
    return f


def build_table(frames):
    btc = coin_features(frames["BTC"])[["ret_1", "ret_7", "dist_sma21"]]
    btc.columns = ["btc_ret_1", "btc_ret_7", "btc_dist_sma21"]
    out = []
    for coin, df in frames.items():
        f = coin_features(df).join(btc, how="left")
        f["coin"] = coin
        out.append(f)
    t = pd.concat(out).reset_index().rename(columns={"index": "date"})
    t = t.replace([np.inf, -np.inf], np.nan)
    return t


def labelled(t):
    return t.dropna(subset=FEATURES + ["target"]).copy()


# --------------------------------------------------------------- models

def candidates():
    out = {}
    for d in (4, 6, 8):
        out[f"random_forest_d{d}"] = lambda d=d: RandomForestClassifier(
            n_estimators=200, max_depth=d, min_samples_leaf=40, max_features="sqrt",
            n_jobs=N_JOBS, random_state=42)
    for lr in (0.03, 0.1):
        for d in (2, 3):
            out[f"grad_boost_lr{lr}_d{d}"] = lambda lr=lr, d=d: HistGradientBoostingClassifier(
                learning_rate=lr, max_depth=d, max_iter=200, min_samples_leaf=60,
                l2_regularization=1.0, random_state=42)
    out["logistic_regression"] = lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    return out


def family(name):
    return name.split("_d")[0].split("_lr")[0]


def score(y, p, prev_dir=None):
    pred = (p >= 0.5).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "n": int(len(y)),
    }
    conf = (p >= 0.55) | (p <= 0.45)
    out["confident_share"] = float(conf.mean())
    out["confident_accuracy"] = float(accuracy_score(y[conf], pred[conf])) if conf.any() else float("nan")
    return out


def strategy(df, p):
    """Toy backtest per coin: hold the coin on days the model says up, cash otherwise."""
    d = df[["coin", "date", "next_ret"]].copy()
    d["pos"] = (p >= 0.5).astype(float)
    res = {}
    for coin, g in d.sort_values("date").groupby("coin"):
        switches = g["pos"].diff().abs().fillna(g["pos"].iloc[0])
        strat = (g["pos"] * g["next_ret"] - switches * FEE).sum()
        res[coin] = {"model": float(np.expm1(strat)), "buy_and_hold": float(np.expm1(g["next_ret"].sum()))}
    return res


def run(frames, sha=None, log=print):
    t0 = time.time()
    table = build_table(frames)
    data = labelled(table)
    tr = data[data["date"] <= TRAIN_END]
    va = data[(data["date"] > TRAIN_END) & (data["date"] <= VAL_END)]
    te = data[data["date"] > VAL_END]
    # purge the last day of each block (its label uses the next block's first close)
    tr = tr[tr["date"] < pd.Timestamp(TRAIN_END)]
    trva = data[data["date"] < pd.Timestamp(VAL_END)]
    log(f"rows train={len(tr)} val={len(va)} test={len(te)}")

    y_tr, y_va, y_te = tr["target"].astype(int).values, va["target"].astype(int).values, te["target"].astype(int).values

    # model choice on the 2023 validation year only
    val = {}
    for name, make in candidates().items():
        m = make().fit(tr[FEATURES], y_tr)
        val[name] = score(y_va, m.predict_proba(va[FEATURES])[:, 1])
        log(f"val {name}: acc={val[name]['accuracy']:.4f} auc={val[name]['auc']:.4f}")
    best_per_family = {}
    for name, s in val.items():
        fam = family(name)
        if fam not in best_per_family or s["auc"] > val[best_per_family[fam]]["auc"]:
            best_per_family[fam] = name
    chosen = max(best_per_family.values(), key=lambda n: val[n]["auc"])

    # refit each family's best on train+val, then score the untouched test period once
    test, models = {}, {}
    makers = candidates()
    for fam, name in best_per_family.items():
        m = makers[name]().fit(trva[FEATURES], trva["target"].astype(int).values)
        p = m.predict_proba(te[FEATURES])[:, 1]
        test[name] = score(y_te, p)
        test[name]["strategy"] = strategy(te, p)
        models[name] = m
        log(f"test {name}: acc={test[name]['accuracy']:.4f} auc={test[name]['auc']:.4f}")

    up_rate_train = float(trva["target"].mean())
    always = 1 if up_rate_train >= 0.5 else 0
    baselines = {
        "always_" + ("up" if always else "down"): float((y_te == always).mean()),
        "repeat_yesterday": float(((te["ret_1"] > 0).astype(int).values == y_te).mean()),
        "test_up_rate": float(y_te.mean()),
    }
    per_coin = {}
    p_best = models[chosen].predict_proba(te[FEATURES])[:, 1]
    for coin in te["coin"].unique():
        mask = (te["coin"] == coin).values
        per_coin[coin] = {"accuracy": float(((p_best[mask] >= 0.5) == y_te[mask]).mean()),
                          "up_rate": float(y_te[mask].mean()), "n": int(mask.sum())}

    imp = {}
    m = models[chosen]
    if hasattr(m, "feature_importances_"):
        imp = dict(zip(FEATURES, map(float, m.feature_importances_)))
    elif hasattr(m, "named_steps"):
        imp = dict(zip(FEATURES, map(float, np.abs(m[-1].coef_[0]))))
    else:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(m, te[FEATURES], y_te, scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=N_JOBS)
        imp = dict(zip(FEATURES, map(float, r.importances_mean)))

    results = {
        "dataset": DATASET_REPO, "dataset_revision": sha, "coins": list(frames),
        "periods": {
            "train": [str(tr["date"].min().date()), str(tr["date"].max().date())],
            "validation": [str(va["date"].min().date()), str(va["date"].max().date())],
            "test": [str(te["date"].min().date()), str(te["date"].max().date())],
        },
        "rows": {"train": len(tr), "validation": len(va), "test": len(te)},
        "features": FEATURES, "target": "next day's close above today's close (1) or not (0)",
        "validation": val, "chosen_model": chosen, "test": test, "baselines": baselines,
        "per_coin_test": per_coin, "feature_importance": imp, "fee_per_switch": FEE,
        "train_seconds": round(time.time() - t0, 1),
    }
    return results, models, chosen


def live_frame(coin_df, btc_df):
    btc = coin_features(btc_df)[["ret_1", "ret_7", "dist_sma21"]]
    btc.columns = ["btc_ret_1", "btc_ret_7", "btc_dist_sma21"]
    f = coin_features(coin_df).join(btc, how="left").replace([np.inf, -np.inf], np.nan)
    return f.dropna(subset=FEATURES)


# ------------------------------------------------- browser (Pyodide) helpers

def frames_from_columns(cols):
    """cols: {coin: {"t": [ms...], "open": [...], ...}} as passed in from JavaScript."""
    frames = {}
    for coin, c in cols.items():
        df = pd.DataFrame({k: c[k] for k in ("open", "high", "low", "close", "volume")})
        df["date"] = pd.to_datetime(pd.Series(c["t"], dtype="float64"), unit="ms")
        frames[coin] = clean(df)
    return frames


def fresh_check(model, frames_new, after):
    """Accuracy on candles that start after the training dataset ends (never seen)."""
    after = pd.Timestamp(after)
    btc = frames_new.get("BTC")
    rows = []
    for coin, df in frames_new.items():
        if btc is None:
            break
        f = live_frame(df, btc).dropna(subset=["target"])
        f = f[f.index > after]
        if len(f) < 20:
            continue
        p = model.predict_proba(f[FEATURES])[:, 1]
        y = f["target"].astype(int).values
        rows.append({"coin": coin, "days": int(len(y)), "from": str(f.index.min().date()),
                     "to": str(f.index.max().date()),
                     "model_accuracy": float(((p >= 0.5) == y).mean()),
                     "always_up": float(y.mean()),
                     "repeat_yesterday": float(((f["ret_1"] > 0).astype(int).values == y).mean())})
    if not rows:
        return None
    t = pd.DataFrame(rows)
    w = t["days"] / t["days"].sum()
    total = {k: float((t[k] * w).sum()) for k in ("model_accuracy", "always_up", "repeat_yesterday")}
    total["days"] = int(t["days"].sum())
    return {"per_coin": rows, "total": total}


def live_signals(model, frames_new):
    btc = frames_new.get("BTC")
    out = []
    for coin, df in frames_new.items():
        if btc is None:
            break
        f = live_frame(df, btc)
        if f.empty:
            continue
        p = model.predict_proba(f[FEATURES])[:, 1]
        f = f.assign(p_up=p)
        hist = f.dropna(subset=["target"]).tail(90)
        hit = float(((hist["p_up"] >= 0.5) == (hist["target"] == 1)).mean()) if len(hist) else float("nan")
        last = f.iloc[-1]
        out.append({"coin": coin, "last_day": str(f.index[-1].date()),
                    "for_day": str((f.index[-1] + pd.Timedelta(days=1)).date()),
                    "close": float(df.loc[f.index[-1], "close"]), "p_up": float(last["p_up"]),
                    "hit_90d": hit, "n_90d": int(len(hist))})
    return out


def export_model(model, name):
    import io
    import joblib
    import sklearn
    buf = io.BytesIO()
    joblib.dump({"model": model, "features": FEATURES, "name": name,
                 "sklearn": sklearn.__version__}, buf, compress=3)
    return buf.getvalue()


def to_json(obj):
    """JSON for the browser: NaN/inf become null."""
    import json, math

    def fix(o):
        if isinstance(o, float):
            return None if (math.isnan(o) or math.isinf(o)) else o
        if isinstance(o, dict):
            return {str(k): fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [fix(v) for v in o]
        if isinstance(o, (np.floating,)):
            return fix(float(o))
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    return json.dumps(fix(obj))
