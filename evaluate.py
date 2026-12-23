# -*- coding: utf-8 -*-
"""評估指標、統計檢定、校準、回測（只用 numpy / pandas）。"""
import math

import numpy as np
import pandas as pd

import config as C
from models import GBDT, LogReg, Scaler, log_loss, tabular


def auc(y, s):
    y = np.asarray(y)
    r = pd.Series(s).rank().to_numpy()
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    return float("nan") if n1 * n0 == 0 else float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def binom_p(k, n, p):
    """單尾二項檢定 P(X ≥ k)。"""
    if n == 0 or p >= 1:
        return 1.0
    lg = math.lgamma
    t = [lg(n + 1) - lg(i + 1) - lg(n - i + 1) + i * math.log(p) + (n - i) * math.log(1 - p) for i in range(k, n + 1)]
    return min(1.0, math.fsum(math.exp(a) for a in t))


def acc_ci(k, n):
    """準確率的 95% 信賴區間（Wilson）。"""
    p, z = k / n, 1.96
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return c - h, c + h


def row(name, y, p, major, rule_hit=None):
    y = np.asarray(y).astype(int)
    up = (np.asarray(p) > 0.5).astype(int)
    hit = up == y
    k, n = int(hit.sum()), len(y)
    lo, hi = acc_ci(k, n)
    rec = [hit[y == v].mean() if (y == v).any() else np.nan for v in (0, 1)]
    d = {"模型": name, "準確率": k / n, "95%下限": lo, "95%上限": hi, "平衡準確率": float(np.nanmean(rec)),
         "AUC": auc(y, p), "預測漲比例": up.mean(), "p值_對多數類": binom_p(k, n, major)}
    if rule_hit is not None:                                   # McNemar：只看兩者答案不同的日子，誰對得多
        a, b = int((hit & ~rule_hit).sum()), int((~hit & rule_hit).sum())
        d["p值_對ADR規則"] = binom_p(a, a + b, 0.5)
    return d


def compare(y, probs, adr):
    """probs：{模型: 機率}；adr：前一晚 ADR 漲跌幅（簡單規則）。"""
    major = max(np.mean(y), 1 - np.mean(y))
    rule = np.where(adr > 0, 0.75, 0.25)
    rows = [{"模型": "永遠猜多數類", "準確率": major, "平衡準確率": 0.5, "AUC": 0.5}]
    r = row("規則：ADR漲就猜漲", y, rule, major)
    r["AUC"] = auc(y, adr)
    rows.append(r)
    hit = (rule > 0.5).astype(int) == np.asarray(y).astype(int)
    rows += [row(k, y, p, major, hit) for k, p in probs.items()]
    return pd.DataFrame(rows)


def confidence(y, p):
    rows = []
    for t in (0, .05, .10, .15, .20, .25):
        m = np.abs(p - 0.5) >= t
        n = int(m.sum())
        if n:
            hit = int(((p[m] > 0.5) == (y[m] > 0.5)).sum())
            lo, hi = acc_ci(hit, n)
            rows.append({"信心門檻": t, "天數": n, "涵蓋率": n / len(y), "準確率": hit / n, "95%下限": lo, "95%上限": hi})
    return pd.DataFrame(rows)


def calibration(y, p, bins=8):
    """把預測機率由低到高分成幾組，比較平均預測機率和實際上漲比例。"""
    if np.ptp(p) < 1e-6:
        return pd.DataFrame([{"平均預測機率": p.mean(), "實際上漲比例": y.mean(), "天數": len(y)}])
    q = pd.qcut(pd.Series(p), bins, duplicates="drop", labels=False)
    g = pd.DataFrame({"平均預測機率": p, "實際上漲比例": y}).groupby(q.to_numpy())
    t = g.mean()
    t["天數"] = g.size()
    return t.reset_index(drop=True)


def ece(t):
    return float((t["天數"] * (t["平均預測機率"] - t["實際上漲比例"]).abs()).sum() / t["天數"].sum())


# ---------- 走勢檢驗與消融（用快的模型）----------
def quick_fit(X, r, tr, va, deadzone):
    sc = Scaler().fit(X[: tr[-1] + 1])
    Z = sc(X)
    k = tr[(np.abs(r[tr]) >= deadzone) & (tr >= 5)]
    y, yv = (r[k] > 0).astype(float), (r[va] > 0).astype(float)
    A, Av = tabular(Z, k), tabular(Z, va)
    return Z, LogReg().fit(A, y, Av, yv), GBDT().fit(A, y, Av, yv)


def walk_forward(X, r, pos, dates, deadzone):
    """後 50% 切成幾折；每折只用之前的資料訓練（其中最後 15% 當驗證）。"""
    e = np.linspace(len(pos) // 2, len(pos), C.WF_FOLDS + 1).astype(int)
    rows, P, T = [], [], []
    for i in range(C.WF_FOLDS):
        past, te = pos[: e[i]], pos[e[i]: e[i + 1]]
        c = int(len(past) * 0.85)
        Z, lr, gb = quick_fit(X, r, past[:c], past[c:], deadzone)
        A = tabular(Z, te)
        a, b = lr.predict(A), gb.predict(A)
        y, m = (r[te] > 0).astype(int), (a + b) / 2
        rows.append({"期間": f"{dates[te[0]]:%Y-%m-%d} ~ {dates[te[-1]]:%Y-%m-%d}", "天數": len(te),
                     "多數類": max(y.mean(), 1 - y.mean()), "邏輯迴歸": ((a > .5) == y).mean(),
                     "GBDT": ((b > .5) == y).mean(), "兩者平均": ((m > .5) == y).mean(), "AUC": auc(y, m)})
        P.append(m)
        T.append(te)
    return pd.DataFrame(rows), np.concatenate(P), np.concatenate(T)


def importance(ens, X, r, pos, names, reps=5):
    """排列重要性：在驗證集把一個特徵打亂，看 AUC 掉多少（用整個組合模型）。"""
    rng = np.random.default_rng(0)
    y = (r[pos] > 0).astype(int)
    base = auc(y, ens.members(X, pos)[0] @ ens.w)
    lo = pos[0] - 60
    out = []
    for j in range(len(names)):
        d = []
        for _ in range(reps):
            Xp = X.copy()
            seg = slice(max(lo, 0), pos[-1] + 1)
            Xp[seg, j] = rng.permutation(Xp[seg, j])
            d.append(base - auc(y, ens.members(Xp, pos)[0] @ ens.w))
        out.append((names[j], np.mean(d), np.std(d)))
    return pd.DataFrame(out, columns=["特徵", "AUC下降", "標準差"]).sort_values("AUC下降", ascending=False)


# ---------- 回測 ----------
def cost(tax):
    return 2 * C.FEE * C.FEE_DISCOUNT + tax + 2 * C.SLIPPAGE


def stats(name, ret, n_trades, invested):
    eq = np.cumprod(1 + ret)
    dd = (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min()
    sd = ret.std()
    return {"策略": name, "累積報酬": eq[-1] - 1, "最大回撤": dd, "年化夏普": ret.mean() / sd * 252 ** .5 if sd > 0 else 0.0,
            "交易次數": int(n_trades), "持有天數比例": invested}


def day_trade(p, o2c, thr, c):
    s = (p >= thr).astype(float)
    return s * o2c - s * c, s


def swing(p, o2o, thr):
    """開盤時依訊號決定持有或空手，訊號不變就不交易。成本：買進與賣出各扣一次。"""
    s = (p >= thr).astype(float)
    prev = np.r_[0, s[:-1]]
    fee = C.FEE * C.FEE_DISCOUNT + C.SLIPPAGE
    return s * o2o - np.clip(s - prev, 0, 1) * fee - np.clip(prev - s, 0, 1) * (fee + C.TAX_NORMAL), s


def pick_threshold(p, o2c, c):
    """只用驗證集挑「機率多高才進場」，讓扣成本後的報酬最高；若都賠錢就回傳 None（不交易）。"""
    best, thr = 0.0, None
    for t in np.unique(np.quantile(p, np.linspace(.3, .95, 14))):
        r, s = day_trade(p, o2c, t, c)
        if s.sum() >= 20 and r.sum() > best:
            best, thr = r.sum(), float(t)
    return thr


def backtest(p_c2c, p_o2c, Y, thr):
    """Y 需含 c2c / o2c / o2o（測試期）。回傳 (表格, {名稱: 資金曲線})。"""
    c = cost(C.TAX_DAYTRADE)
    o2c, c2c, o2o = (np.nan_to_num(Y[k].to_numpy()) for k in ("o2c", "c2c", "o2o"))
    n = len(Y)
    S, eq = [], {}

    def add(name, r, k, inv, key):
        S.append(stats(name, r, k, inv))
        eq[key] = np.cumprod(1 + r)

    add("一直持有（參考）", c2c, 1, 1.0, "Buy & hold")
    r, s = day_trade(p_o2c, o2c, .5, 0)
    add("當沖：機率≥50%，不計成本", r, s.sum(), s.mean(), "Day trade, no cost")
    r, s = day_trade(p_o2c, o2c, .5, c)
    add(f"當沖：機率≥50%，扣成本 {c:.2%}/次", r, s.sum(), s.mean(), "Day trade, net")
    if thr is None:
        S.append({"策略": "當沖：驗證集挑門檻 → 找不到能獲利的門檻，不交易", "累積報酬": 0.0, "最大回撤": 0.0, "年化夏普": 0.0,
                  "交易次數": 0, "持有天數比例": 0.0})
    else:
        r, s = day_trade(p_o2c, o2c, thr, c)
        add(f"當沖：機率≥{thr:.1%}（驗證集挑的），扣成本", r, s.sum(), s.mean(), "Day trade, val threshold, net")
    r, s = swing(p_o2c, o2o, .5)
    add("波段：開盤換手，扣成本", r, np.abs(np.diff(np.r_[0, s])).sum(), s.mean(), "Swing at open, net")
    s = (p_c2c > .5).astype(float)
    S.append(stats("✗ 舊算法：假設前一天收盤就買到（做不到，只供對照）", s * c2c, np.abs(np.diff(np.r_[0, s])).sum(), s.mean()))
    return pd.DataFrame(S), eq
