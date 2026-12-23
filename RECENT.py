# -*- coding: utf-8 -*-
"""回測：整個測試期 vs 近一個月。先跑過 python train.py，再執行 python recent.py（不會重新訓練）。"""
import sys

import numpy as np
import pandas as pd

import config as C
import data
import evaluate as E

RECENT_DAYS = 21          # 近一個月約 21 個交易日
CAPITAL = 1_000_000       # 本金（元）

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
t = pd.read_csv(C.RESULTS / "test_predictions.csv", parse_dates=["date"]).set_index("date")
tw = data.clean_tw(data.fetch_ohlcv(C.TICKER, offline=True))
t["o2o"] = (tw["Open"].shift(-1) / tw["Open"] - 1).reindex(t.index)

rows = []
for period, d in (("長期（測試期）", t), ("近一個月", t.tail(RECENT_DAYS))):
    c2c, o2c, o2o = (np.nan_to_num(d[k].to_numpy(float)) for k in ("actual_c2c", "actual_o2c", "o2o"))
    p = d["p_o2c"].to_numpy()
    day, s_day = E.day_trade(p, o2c, .5, E.cost(C.TAX_DAYTRADE))
    sw, s_sw = E.swing(p, o2o, .5)
    for name, ret, n, inv in (("一直持有", c2c, 1, 1.0),
                              ("模型波段（扣成本）", sw, np.abs(np.diff(np.r_[0, s_sw])).sum(), s_sw.mean()),
                              ("模型當沖（扣成本）", day, s_day.sum(), s_day.mean())):
        r = E.stats(name, ret, n, inv)
        rows.append({"期間": period, "策略": name, "天數": len(d), "累積報酬": r["累積報酬"],
                     "損益(元)": r["累積報酬"] * CAPITAL, "最大回撤": r["最大回撤"], "交易次數": r["交易次數"]})
    print(f"{period}：{d.index[0].date()} ~ {d.index[-1].date()}（{len(d)} 個交易日）")

out = pd.DataFrame(rows)
out.to_csv(C.RESULTS / "backtest_recent.csv", index=False, encoding="utf-8-sig")
show = out.copy()
for k in ("累積報酬", "最大回撤"):
    show[k] = show[k].map("{:.1%}".format)
show["損益(元)"] = show["損益(元)"].map("{:+,.0f}".format)
print(show.to_string(index=False))