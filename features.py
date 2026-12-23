# -*- coding: utf-8 -*-
"""特徵與目標。

時間軸：第 D 列 = 台股 D 日收盤後的狀態，要預測下一個交易日 N。
預測時間是 N 日早上開盤前，所以可以用「日期 < N」的美股與新聞；台股資料只用到 D 日收盤。
"""
import numpy as np
import pandas as pd

import config as C


def last_before(series, cutoffs):
    """每個 cutoff 取 series 中「日期嚴格早於 cutoff」的最後一個位置；沒有則 -1。"""
    return series.index.searchsorted(pd.DatetimeIndex(cutoffs), side="left") - 1


def take(series, pos, max_age_days=10, cutoffs=None):
    v = series.to_numpy(dtype=float)
    out = np.where(pos >= 0, v[np.clip(pos, 0, None)], np.nan)
    if cutoffs is not None:                                    # 太舊的資料視為缺值
        age = (pd.DatetimeIndex(cutoffs) - series.index[np.clip(pos, 0, None)]).days
        out = np.where(age <= max_age_days, out, np.nan)
    return out


def zscore(s, w):
    return (s - s.rolling(w, min_periods=w // 2).mean()) / s.rolling(w, min_periods=w // 2).std().replace(0, np.nan)


def tech_features(tw, twii):
    o, h, l, c, v = (tw[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    r = c.pct_change()
    f = pd.DataFrame(index=tw.index)
    for n in (1, 2, 5, 10):
        f[f"Return_{n}"] = c.pct_change(n)
    for n in (5, 10, 20, 50, 100, 200):
        f[f"MA{n}_Ratio"] = c / c.rolling(n).mean() - 1
    d = c.diff()
    gain, loss = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    f["RSI_14"] = 100 * gain / (gain + loss).replace(0, np.nan)
    f["Vol_5"], f["Vol_20"] = r.rolling(5).std(), r.rolling(20).std()
    f["Range"] = (h - l) / c
    f["Gap"] = o / c.shift(1) - 1
    f["Intraday"] = c / o - 1
    f["Close_Pos"] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    f["Volume_Chg"] = np.log(v).diff()
    f["Volume_Z60"] = zscore(np.log(v), 60)
    f["OBV_5"] = (np.sign(d).fillna(0) * v).rolling(5).sum() / v.rolling(20).mean()
    f["Up_Ratio_10"] = (r > 0).astype(float).rolling(10).mean()
    f["Drawdown_60"] = c / c.rolling(60).max() - 1
    if twii is not None:
        t = twii.reindex(twii.index.union(tw.index)).ffill(limit=3).reindex(tw.index)
        f["TWII_Return_1"], f["TWII_Return_5"] = t.pct_change(fill_method=None), t.pct_change(5, fill_method=None)
        f["Rel_Strength_5"] = f["Return_5"] - f["TWII_Return_5"]
    return f


def us_features(tw, us, nxt):
    """*_Overnight = 從「上一次預測時的美股收盤」到「這次預測時的美股收盤」的變化。
    台股放長假時會累積假期間全部的美股漲跌；美股休市時則是 0。"""
    f = pd.DataFrame(index=tw.index)
    for k, s in us.items():
        pos = last_before(s, nxt)
        lv = pd.Series(take(s, pos, cutoffs=nxt), index=tw.index)
        diff = k in ("VIX", "TNX")                             # 這兩個本身就是百分比，用差值
        f[f"{k}_Overnight"] = lv.diff() if diff else lv / lv.shift(1) - 1
        if k in ("ADR", "SOX", "NDX", "NVDA", "USDTWD"):
            f[f"{k}_5d"] = lv / lv.shift(5) - 1
        if k == "VIX":
            f["VIX_Z"] = zscore(lv, 252)
        if k == "SOX":
            f["SOX_MA50"] = pd.Series(take(s / s.rolling(50).mean() - 1, pos), index=tw.index)
    if "USDTWD" in us:                                         # ADR 溢價：1 ADR = 5 股
        adr = pd.Series(take(us["ADR"], last_before(us["ADR"], nxt), cutoffs=nxt), index=tw.index)
        fx = pd.Series(take(us["USDTWD"], last_before(us["USDTWD"], nxt), cutoffs=nxt), index=tw.index)
        f["ADR_Premium_Z"] = zscore(np.log(adr * fx / 5 / tw["Close"]), 60)
    return f


def chip_features(tw, chips):
    """當天晚上公布，隔天早上已可取得。最新一天若還沒公布，最多沿用 2 天。"""
    f = pd.DataFrame(index=tw.index)
    c = chips.reindex(tw.index).ffill(limit=2)
    if "Foreign_Investor" in c:
        f["Foreign_Net"] = c["Foreign_Investor"] / tw["Volume"]
        f["Foreign_Net_5"] = f["Foreign_Net"].rolling(5).mean()
    if "Investment_Trust" in c:
        f["Trust_Net"] = c["Investment_Trust"] / tw["Volume"]
    for a, b in (("MarginPurchaseTodayBalance", "Margin_Chg_5"), ("ShortSaleTodayBalance", "Short_Chg_5")):
        if a in c:
            f[b] = c[a].pct_change(5, fill_method=None)
    return f


def event_features(idx, nxt):
    """只用日曆就能算的事件。法說會日期是「1/4/7/10 月中旬」的近似窗口，不是實際日期。"""
    f = pd.DataFrame(index=idx)
    f["Days_To_Next"] = (nxt - idx).days.astype(float)          # 長假後第一天的值會很大
    f["Is_Monday"] = (nxt.weekday == 0).astype(float)
    d10 = pd.DatetimeIndex([pd.Timestamp(n.year, n.month, 10) for n in nxt])
    f["After_Revenue"] = ((idx <= d10) & (nxt > d10)).astype(float)   # 每月 10 日公布營收後第一個交易日
    f["Earnings_Window"] = (np.isin(nxt.month, [1, 4, 7, 10]) & (nxt.day >= 12) & (nxt.day <= 21)).astype(float)
    return f


def build(tw, twii, us, chips, news_daily=None, next_date=None):
    """回傳 (特徵表, 目標表, {群組: 欄位})。最後一列沒有目標，留給實際預測用。"""
    idx = tw.index
    if next_date is None:
        next_date = idx[-1] + pd.offsets.BDay()
    nxt = pd.DatetimeIndex(list(idx[1:]) + [pd.Timestamp(next_date)])
    parts = {"技術": tech_features(tw, twii), "美股隔夜": us_features(tw, us, nxt), "事件": event_features(idx, nxt)}
    if chips is not None:
        parts["籌碼"] = chip_features(tw, chips)
    if news_daily is not None and len(news_daily):
        parts["新聞"] = news_features(news_daily, idx, nxt)
    X = pd.concat(parts.values(), axis=1).replace([np.inf, -np.inf], np.nan)
    groups = {k: list(v.columns) for k, v in parts.items()}

    o1, c1 = tw["Open"].shift(-1), tw["Close"].shift(-1)
    Y = pd.DataFrame({"next_date": nxt, "c2c": c1 / tw["Close"] - 1, "o2c": c1 / o1 - 1,
                      "gap": o1 / tw["Close"] - 1, "o2o": tw["Open"].shift(-2) / o1 - 1}, index=idx)
    bad = (Y[["c2c", "gap"]].abs() > 0.105).any(axis=1)         # 台股漲跌幅上限 10%，超過代表資料有誤
    Y.loc[bad, ["c2c", "o2c", "gap", "o2o"]] = np.nan

    need = ["MA200_Ratio", "ADR_Overnight", "SOX_Overnight"]    # 其餘缺值標準化後補 0（訓練期平均）
    ok = X[need].notna().all(axis=1)
    return X[ok], Y[ok], groups


def news_features(daily, idx, nxt):
    """daily：每日（UTC 日期）的語氣與數量。日期 < N 的新聞在 N 日台北 08:00 前都已發布。"""
    g = pd.DataFrame(index=daily.index)
    for c in daily:
        x = daily[c].astype(float)
        if c.endswith("_vol"):
            lv = np.log1p(x)
            g[f"News_{c}_Spike"] = lv - lv.rolling(30, min_periods=10).mean()
        else:
            x = x.ffill(limit=3)
            m3 = x.rolling(3, min_periods=1).mean()
            g[f"News_{c}_Z"] = (m3 - x.rolling(60, min_periods=30).mean()) / x.rolling(60, min_periods=30).std().replace(0, np.nan)
            g[f"News_{c}_Chg"] = m3 - x.rolling(14, min_periods=7).mean()
    pos = last_before(g, nxt)
    return pd.DataFrame({c: take(g[c], pos, 5, nxt) for c in g}, index=idx)


def prune(cols, train_frame, thr=C.PRUNE_CORR):
    """移除幾乎重複的特徵、訓練期幾乎沒資料或沒變化的特徵（只看訓練期）。"""
    ok = [c for c in cols if train_frame[c].notna().mean() > 0.3 and train_frame[c].std() > 0]
    cor = train_frame[ok].corr().abs()
    keep = []
    for c in ok:
        if not any(cor.loc[c, k] >= thr for k in keep):
            keep.append(c)
    return keep
