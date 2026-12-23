# -*- coding: utf-8 -*-
"""訓練、評估、存模型。用法：python train.py  [--offline]  [--fast]"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

import config as C
import data
import evaluate as E
import features
import news
import plots
from models import DEVICE, Ensemble, Scaler, fit_net, log_loss, net_predict, tabular, windows


def show(df, name=None):
    """印出表格並存成 CSV。"""
    d = df.copy()
    for c in d.select_dtypes("number"):
        if c in ("天數", "交易次數"):
            d[c] = d[c].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}")
        elif c in ("AUC", "年化夏普", "AUC下降", "標準差", "log loss") or c.startswith("p值") or c.startswith("AUC"):
            d[c] = d[c].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
        else:
            d[c] = d[c].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}")
    print(d.to_string(index=False))
    if name:
        df.to_csv(C.RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")


def head(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def split(n):
    a, b = int(n * C.TRAIN_RATIO), int(n * (C.TRAIN_RATIO + C.VAL_RATIO))
    p = np.arange(n)
    return p[:a], p[a:b], p[b:]


def quick_probs(X, r, tr, va, te):
    Z, lr, gb = E.quick_fit(X, r, tr, va, C.PARAMS["deadzone"])
    return [(lr.predict(tabular(Z, p)) + gb.predict(tabular(Z, p))) / 2 for p in (va, te)]


def news_helps(F, Y, base, extra, tr, va):
    """只看驗證集：加入新聞後 log loss 有沒有下降。"""
    g = []
    for t in C.TARGETS:
        r = Y[t].to_numpy()
        yv = (r[va] > 0).astype(float)
        a = log_loss(yv, quick_probs(F[base].to_numpy(float), r, tr, va, va)[0])
        b = log_loss(yv, quick_probs(F[base + extra].to_numpy(float), r, tr, va, va)[0])
        g.append(a - b)
        print(f"  {C.TARGET_NAME[t]}：驗證集 log loss {a:.4f} → {b:.4f}")
    return np.mean(g) >= C.NEWS_AUTO_MIN_GAIN


def ablation(F, r, groups, tr, va, te, seeds):
    rows, cols = [], []
    y = (r[te] > 0).astype(int)
    for g in ["技術", "美股隔夜", "籌碼", "事件", "新聞"]:
        if not groups.get(g):
            continue
        cols = cols + groups[g]
        X = F[cols].to_numpy(float)
        q = quick_probs(X, r, tr, va, te)[1]
        Z, w = Scaler().fit(X[: tr[-1] + 1])(X), C.PARAMS["window"]
        k = tr[(tr >= w - 1) & (np.abs(r[tr]) >= C.PARAMS["deadzone"])]
        sc = float(np.std(r[tr]))
        a, u = [], []
        for s in seeds:
            m, _ = fit_net("LNN", windows(Z, k, w), r[k], windows(Z, va, w), r[va], s, C.PARAMS, sc)
            p = net_predict(m, windows(Z, te, w), sc)[1]
            a.append(((p > .5) == y).mean())
            u.append(E.auc(y, p))
        rows.append({"特徵": ("" if not rows else "＋") + g, "特徵數": len(cols), "LR+GBDT 準確率": ((q > .5) == y).mean(), "AUC (LR+GBDT)": E.auc(y, q),
                     "LNN 準確率": np.mean(a), "LNN 種子間標準差": np.std(a), "AUC (LNN)": np.mean(u)})
    d = pd.DataFrame(rows)
    d["特徵數"] = d["特徵數"].astype(str)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="只用快取資料，不連網")
    ap.add_argument("--fast", action="store_true", help="少量種子、略過消融與重要性，用來確認程式能跑")
    a = ap.parse_args()
    seeds, t0 = (C.SEEDS[:1] if a.fast else C.SEEDS), time.time()
    print(f"運算裝置：{DEVICE}；參數：{C.PARAMS}")

    head("1. 資料與特徵")
    now = data.now_tw()
    tw, twii, us, chips = data.load_all(a.offline, now)
    _, daily = news.load_news(a.offline)
    F, Y, groups = features.build(tw, twii, us, chips, daily if C.NEWS_IN_TRAINING is not False else None)
    ok = Y[["c2c", "o2c"]].notna().all(axis=1)
    F, Y = F[ok], Y[ok]
    dates = pd.DatetimeIndex(Y["next_date"])                    # 用「被預測的那一天」標示
    tr, va, te = split(len(F))
    keep = features.prune(list(F.columns), F.iloc[tr])
    groups = {g: [c for c in v if c in keep] for g, v in groups.items()}
    if groups.get("新聞") and C.NEWS_IN_TRAINING == "auto":
        print("新聞特徵是否加入（只看驗證集）：")
        base = [c for c in keep if c not in groups["新聞"]]
        used = news_helps(F, Y, base, groups["新聞"], tr, va)
        print("  →", "有改善，加入" if used else "沒有明顯改善，不加入最終模型（消融表仍會列出）")
    else:
        used = bool(groups.get("新聞")) and C.NEWS_IN_TRAINING is True
        if not groups.get("新聞"):
            print("  目前沒有足夠歷史的新聞可以當特徵。")
    cols = [c for c in keep if used or c not in groups.get("新聞", [])]
    print(f"樣本 {len(F)} 筆；特徵 {len(cols)} 個（" + "、".join(f"{g} {len(v)}" for g, v in groups.items() if g != "新聞" or used) + "）")
    for n, p in (("訓練", tr), ("驗證", va), ("測試", te)):
        print(f"  {n}：{dates[p[0]].date()} ~ {dates[p[-1]].date()}，{len(p)} 筆")
    X = F[cols].to_numpy(float)
    ic = pd.DataFrame({C.TARGET_NAME[t]: F.iloc[tr][cols].rank().corrwith(Y.iloc[tr][t].rank()) for t in C.TARGETS})
    ic["開盤跳空"] = F.iloc[tr][cols].rank().corrwith(Y.iloc[tr]["gap"].rank())
    ic = ic.reindex(ic["收盤到收盤"].abs().sort_values(ascending=False).index)
    print("\n和目標的等級相關（訓練期，前 10 名）：")
    print(ic.head(10).round(3).to_string())
    ic.to_csv(C.RESULTS / "feature_corr.csv", encoding="utf-8-sig")
    plots.price(tw)

    models, ptest, pval, cal, wf, imps, hist = {}, {}, {}, {}, {}, {}, {}
    metrics = {"trained_at": str(now)[:19], "test_period": [str(dates[te[0]].date()), str(dates[te[-1]].date())], "n_test": len(te)}
    pred = pd.DataFrame({"date": dates[te].strftime("%Y-%m-%d")})
    for t in C.TARGETS:
        head(f"2. 目標：{C.TARGET_NAME[t]}（{t}）")
        r = Y[t].to_numpy()
        y = (r[te] > 0).astype(int)
        m = models[t] = Ensemble().fit(X, r, tr, va, C.PARAMS, seeds)
        hist[t] = m.hist
        p, ret, P = m.predict(X, te)
        ptest[t], pval[t] = p, m.predict(X, va)[0]
        print("  組合權重：", {k: round(float(w), 2) for k, w in zip(m.KINDS, m.w)}, f"；校準 a={m.platt[0]:.2f}, b={m.platt[1]:.2f}")
        tab = E.compare(y, {**{k: P[:, i] for i, k in enumerate(m.KINDS)}, "加權組合（最終）": p}, F.iloc[te]["ADR_Overnight"].to_numpy())
        print("\n測試集比較：")
        show(tab, f"compare_{t}")
        z = r[te]
        print(f"報酬率預測 R²（對照：永遠猜 0）= {1 - ((z - ret) ** 2).sum() / (z ** 2).sum():.3f}")
        print("\n信心門檻：")
        show(E.confidence(y, p), f"confidence_{t}")
        cal[t] = E.calibration(y, p)
        print(f"\n機率校準（平均誤差 {E.ece(cal[t]):.1%}）：")
        show(cal[t], f"calibration_{t}")
        print("\nWalk-forward：")
        wf[t], wp, wi = E.walk_forward(X, r, np.arange(len(X)), dates, C.PARAMS["deadzone"])
        show(wf[t], f"walk_forward_{t}")
        wy = (r[wi] > 0).astype(int)
        print(f"  全部折合併：準確率 {((wp > .5) == wy).mean():.1%}、AUC {E.auc(wy, wp):.3f}（{len(wy)} 天）")
        if not a.fast:
            print("\n消融實驗（逐步加入特徵）：")
            show(ablation(F, r, groups, tr, va, te, C.ABLATION_SEEDS), f"ablation_{t}")
            imps[t] = E.importance(m, X, r, va, cols)
            print("\n最重要的 8 個特徵（驗證集）：")
            show(imps[t].head(8))
            imps[t].to_csv(C.RESULTS / f"importance_{t}.csv", index=False, encoding="utf-8-sig")
        f = tab.iloc[-1]
        metrics[t] = {"acc": f["準確率"], "acc_lo": f["95%下限"], "acc_hi": f["95%上限"], "auc": f["AUC"], "p_major": f["p值_對多數類"],
                      "p_rule": f["p值_對ADR規則"], "rule_acc": tab.iloc[1]["準確率"], "major": tab.iloc[0]["準確率"], "ece": E.ece(cal[t]),
                      "wf_acc": float(((wp > .5) == wy).mean()), "wf_auc": E.auc(wy, wp)}
        pred[f"p_{t}"], pred[f"actual_{t}"] = p, r[te]

    head("3. 準確率從哪裡來、能不能操作")
    up = ptest["c2c"] > .5
    gap = Y["gap"].to_numpy()[te]
    print(f"「收盤到收盤」模型猜的方向，和當天「開盤跳空」方向一致的比例：{(up == (gap > 0)).mean():.1%}")
    print(f"　　　　　　　　　　　　　　和「開盤到收盤」方向一致的比例：{(up == (Y['o2c'].to_numpy()[te] > 0)).mean():.1%}")
    print("前者高、後者接近 50% 時，代表預測力多半在開盤那一刻就反映完，早上看到預測再買已經來不及。\n")
    thr = E.pick_threshold(pval["o2c"], Y["o2c"].to_numpy()[va], E.cost(C.TAX_DAYTRADE))
    bt, eq = E.backtest(ptest["c2c"], ptest["o2c"], Y.iloc[te], thr)
    show(bt, "backtest")
    pred.to_csv(C.RESULTS / "test_predictions.csv", index=False, encoding="utf-8-sig")
    metrics["threshold_o2c"] = thr
    (C.RESULTS / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    plots.losses(hist)
    plots.calib(cal)
    plots.walk(wf)
    plots.equity(dates[te], eq)
    if imps:
        plots.imp(imps)

    head("4. 用全部資料重新訓練並存檔（給每天預測用）")
    n = len(X)
    c = int(n * (1 - C.VAL_RATIO))
    final = {t: Ensemble().fit(X, Y[t].to_numpy(), np.arange(c), np.arange(c, n), C.PARAMS, seeds, verbose=False).state() for t in C.TARGETS}
    C.ARTIFACT.parent.mkdir(exist_ok=True)
    torch.save({"cols": cols, "models": final, "metrics": json.dumps(metrics, default=float), "data_until": str(dates[-1].date())}, C.ARTIFACT)
    print(f"模型：{C.ARTIFACT}\n表格與圖：{C.RESULTS}\n總時間 {(time.time() - t0) / 60:.1f} 分鐘。接著執行 python predict.py")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
