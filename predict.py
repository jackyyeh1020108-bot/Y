# -*- coding: utf-8 -*-
"""載入存好的模型做預測，不重新訓練。
python predict.py                      預測下一個交易日（開盤日早上 05:30–08:50 執行）
python predict.py --date 2026-12-18    查測試期某一天當時的預測與實際結果
python predict.py --check              對照每天早上的正式預測與實際結果"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch

import config as C
import data
import evaluate as E
import features
import news
from models import DEVICE, Ensemble


def verdict(p):
    return "偏漲" if p >= .55 else "偏跌或持平" if p <= .45 else "沒有明確方向"


def load():
    if not C.ARTIFACT.exists():
        raise SystemExit("還沒有模型，請先執行 python train.py")
    s = torch.load(C.ARTIFACT, map_location="cpu", weights_only=True)
    return s["cols"], {t: Ensemble.load(m) for t, m in s["models"].items()}, json.loads(s["metrics"]), s["data_until"]


def forecast(offline=False, now=None):
    """回傳一個 dict，網頁或 API 可以直接用。"""
    now = now or data.now_tw()
    cols, models, metrics, until = load()
    tw, twii, us, chips = data.load_all(offline, now)
    art, daily = news.load_news(offline)
    target = data.next_session(tw.index[-1], now)
    F, _, _ = features.build(tw, twii, us, chips, daily, target)
    if F.index[-1] != tw.index[-1]:
        raise SystemExit("最新一天缺少必要的美股資料，請稍後再試。")
    miss = [c for c in cols if c not in F or pd.isna(F[c].iloc[-1])]
    X = F.reindex(columns=cols).to_numpy(float)
    status, why = data.forecast_status(target, us["ADR"].index[-1], now)
    out = {"run_time": f"{now:%Y-%m-%d %H:%M}", "last_date": str(tw.index[-1].date()), "last_close": float(tw["Close"].iloc[-1]),
           "target_date": str(target.date()), "status": status, "status_note": why, "missing": miss, "model_until": until,
           "adr": float(F["ADR_Overnight"].iloc[-1]), "sox": float(F["SOX_Overnight"].iloc[-1]), "metrics": metrics}
    last = np.array([len(X) - 1])
    for t, m in models.items():
        p, ret, _ = m.predict(X, last)
        seeds = m.members(X, last)[2]
        out[f"p_{t}"], out[f"ret_{t}"], out[f"sd_{t}"] = float(p[0]), float(ret[0]), float(seeds.std())
    recent = art[art["published_utc"] >= now.tz_convert("UTC").tz_localize(None) - pd.Timedelta(days=3)] if len(art) else art
    out["news"] = recent.tail(8)[["title", "score"]].to_dict("records")
    out["news_n"], out["news_score"] = len(recent), float(recent["score"].mean()) if len(recent) else None
    return out


def log(o):
    """只有 official 的預測才算數；同一個目標日保留最後一次。"""
    if o["status"] != "official":
        print("（這次不是正式預測，不寫入紀錄）")
        return
    keys = ["target_date", "run_time", "last_close", "p_c2c", "p_o2c", "news_n", "news_score"]
    new = pd.DataFrame([{k: o[k] for k in keys}])
    if C.LOG.exists():
        old = pd.read_csv(C.LOG)
        old = old[old["target_date"] != o["target_date"]]
        new = pd.concat([old, new], ignore_index=True) if len(old) else new
    new.to_csv(C.LOG, index=False)
    print(f"已寫入 {C.LOG.name}（累積 {len(new)} 天）")


def show(o):
    tag = {"official": "正式預測", "early": "初步預測", "late": "僅供參考"}[o["status"]]
    line = "=" * 62
    print(f"\n{line}\n 台積電 {o['target_date']} 預測　【{tag}】\n{line}")
    print(f" 狀態：{o['status_note']}")
    print(f" 前一次收盤 {o['last_close']:,.0f}（{o['last_date']}）；前一晚 ADR {o['adr']:+.2%}、費半 {o['sox']:+.2%}\n")
    for t in C.TARGETS:
        m = o["metrics"][t]
        q = "當天收盤比前一天收盤高的機率" if t == "c2c" else "當天收盤比當天開盤高的機率　"
        print(f" {q}：{o[f'p_{t}']:.1%}　→ {verdict(o[f'p_{t}']) if m['p_major'] <= .05 else '測試期未證實有預測力，不判斷方向'}")
        print(f"     預測報酬 {o[f'ret_{t}']:+.2%}；神經網路之間差異 ±{o[f'sd_{t}']:.1%}")
        print(f"     測試期準確率 {m['acc']:.1%}（95% 區間 {m['acc_lo']:.1%}–{m['acc_hi']:.1%}），AUC {m['auc']:.3f}，多數類 {m['major']:.1%}、ADR 規則 {m['rule_acc']:.1%}")
    if o["missing"]:
        print(f" 今天缺少的特徵（以平均值代替）：{', '.join(o['missing'])}")
    if o["news_n"]:
        print(f"\n 最近 3 天台積電新聞 {o['news_n']} 則，平均情緒 {o['news_score']:+.2f}（-1 負面 ~ +1 正面）")
        for a in o["news"]:
            print(f"   [{a['score']:+.1f}] {a['title'][:56]}")
    print(line)


def by_date(d):
    p = C.RESULTS / "test_predictions.csv"
    if not p.exists():
        raise SystemExit("請先執行 python train.py")
    t = pd.read_csv(p)
    r = t[t["date"] == d]
    if r.empty:
        raise SystemExit(f"{d} 不是測試期的交易日，可查範圍 {t['date'].iloc[0]} ~ {t['date'].iloc[-1]}")
    r = r.iloc[0]
    print(f"\n{d}（這一天沒有被拿去訓練這個評估用模型）")
    for k in C.TARGETS:
        up, act = r[f"p_{k}"] > .5, r[f"actual_{k}"]
        print(f"  {C.TARGET_NAME[k]}：上漲機率 {r[f'p_{k}']:.1%}；實際 {act:+.2%}　{'✓ 猜對' if up == (act > 0) else '✗ 猜錯'}")


def check(offline=False):
    if not C.LOG.exists():
        raise SystemExit("還沒有正式預測紀錄。請在開盤日早上 05:30–08:50 執行 python predict.py")
    g = pd.read_csv(C.LOG, parse_dates=["target_date"]).set_index("target_date")
    tw = data.clean_tw(data.fetch_ohlcv(C.TICKER, offline=offline))
    act = pd.DataFrame({"c2c": tw["Close"].pct_change(), "o2c": tw["Close"] / tw["Open"] - 1})
    g = g.join(act, how="inner").dropna(subset=["c2c", "o2c"])
    if g.empty:
        raise SystemExit("已有預測，但目標日還沒收盤。")
    print(f"\n真正的事前預測，共 {len(g)} 天（{g.index[0].date()} ~ {g.index[-1].date()}）")
    for t in C.TARGETS:
        hit = (g[f"p_{t}"] > .5) == (g[t] > 0)
        lo, hi = E.acc_ci(int(hit.sum()), len(g))
        print(f"  {C.TARGET_NAME[t]}：猜對 {hit.sum()}/{len(g)} = {hit.mean():.1%}（95% 區間 {lo:.1%}–{hi:.1%}）")
    if len(g) < 60:
        print("  天數還少，區間很寬，至少累積 60 個交易日再下結論。")
    s = g.dropna(subset=["news_score"])
    if len(s) >= 30:
        print(f"  新聞分數與當天漲跌的等級相關：{s['news_score'].rank().corr(s['c2c'].rank()):+.2f}（{len(s)} 天）")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if a.date:
        by_date(a.date)
    elif a.check:
        check(a.offline)
    else:
        o = forecast(a.offline)
        show(o)
        log(o)
