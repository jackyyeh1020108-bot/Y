# -*- coding: utf-8 -*-
"""下載資料、處理「還沒收完的 K 棒」、失敗時改用快取。"""
import numpy as np
import pandas as pd

import config as C


def now_tw():
    return pd.Timestamp.now(tz="Asia/Taipei")


def _t(hhmm):
    return pd.Timestamp(hhmm).time()


def _raw_download(symbol, start):
    import yfinance as yf
    return yf.download(symbol, start=start, end=None, auto_adjust=True, progress=False)


def fetch_ohlcv(symbol, start=C.START_DATE, offline=False):
    """回傳 Open/High/Low/Close/Volume。下載失敗就讀快取；都沒有回傳 None。"""
    path = C.CACHE / (symbol.replace("^", "_").replace("=", "_") + ".csv")
    if not offline:
        try:
            d = _raw_download(symbol, start)
            if d is not None and len(d):
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                d.columns = [str(c).title() for c in d.columns]
                d = d[["Open", "High", "Low", "Close", "Volume"]].astype(float)
                d.index = pd.DatetimeIndex(pd.to_datetime(d.index)).tz_localize(None).normalize()
                d.index.name = "Date"
                d = d[~d.index.duplicated(keep="last")].sort_index()
                d.to_csv(path)
                return d
        except Exception as e:
            print(f"  {symbol} 下載失敗：{type(e).__name__}: {str(e)[:80]}")
    if path.exists():
        d = pd.read_csv(path, index_col=0, parse_dates=True)
        if not offline:
            print(f"  ⚠ {symbol} 改用快取，資料只到 {d.index[-1].date()}")
        return d
    return None


def clean_tw(d, now=None):
    """台股：去掉沒有成交的假日列、還沒收完的今天。"""
    now = now or now_tw()
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d[(d["Volume"] > 0) & (d["Open"] > 0) & (d["Close"] > 0)]
    if len(d) and d.index[-1].date() == now.date() and now.time() < _t("13:45"):
        d = d.iloc[:-1]
    return d


def clean_us(d, now=None):
    """美股：美東 16:15 以前，當天那根 K 棒還沒收完，去掉。"""
    et = (now or now_tw()).tz_convert("America/New_York")
    d = d[d["Close"].notna() & (d["Close"] > 0)]
    if et.time() < _t("16:15"):
        d = d[d.index < pd.Timestamp(et.date())]
    return d


def next_session(last_date, now=None):
    """最新一列要預測的是哪一天。只能避開週末，無法事先知道國定假日或颱風假。"""
    now = now or now_tw()
    bday = pd.offsets.BDay()
    n = last_date + bday
    today = pd.Timestamp(now.date())
    if today > last_date:
        if today.weekday() < 5 and now.time() < _t("13:45"):
            n = max(n, today)
        else:
            n = max(n, today + bday)
    return pd.Timestamp(n)


def forecast_status(target, us_last, now=None):
    """official：美股已收盤且台股未開盤；其他情況只能參考。"""
    now = now or now_tw()
    open_t = target.tz_localize("Asia/Taipei") + pd.Timedelta(hours=9)
    if now >= open_t:
        return "late", "目標日已經開盤，這個預測來不及用了"
    expected = target - pd.offsets.BDay()                     # 目標日之前最後一個美股平日
    close_et = expected.tz_localize("America/New_York") + pd.Timedelta(hours=16, minutes=15)
    if now < close_et:
        return "early", "目標日前一晚的美股還沒收盤，請在開盤日早上 05:30–08:50 再跑一次"
    if us_last < expected:
        return "official", f"美股資料只到 {us_last.date()}（可能是美股休市，或 Yahoo 尚未更新）"
    return "official", "美股已收盤、台股未開盤，資料齊全"


def finmind(dataset, start=C.START_DATE):
    import requests
    p = {"dataset": dataset, "data_id": C.TICKER.split(".")[0], "start_date": start}
    if C.FINMIND_TOKEN:
        p["token"] = C.FINMIND_TOKEN
    r = requests.get("https://api.finmindtrade.com/api/v4/data", params=p, timeout=60)
    r.raise_for_status()
    j = r.json()
    if j.get("status") != 200 or not j.get("data"):
        raise RuntimeError(j.get("msg"))
    d = pd.DataFrame(j["data"])
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d


def fetch_chips(offline=False):
    """三大法人買賣超（股數）與融資融券餘額。"""
    path = C.CACHE / "chips.csv"
    parts = []
    if C.USE_FINMIND and not offline:
        try:
            i = finmind("TaiwanStockInstitutionalInvestorsBuySell")
            i["net"] = i["buy"].astype(float) - i["sell"].astype(float)
            p = i.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
            parts.append(p[[c for c in ["Foreign_Investor", "Investment_Trust"] if c in p]])
        except Exception as e:
            print("  三大法人資料失敗：", str(e)[:80])
        try:
            m = finmind("TaiwanStockMarginPurchaseShortSale").drop_duplicates("date").set_index("date")
            parts.append(m[["MarginPurchaseTodayBalance", "ShortSaleTodayBalance"]].astype(float))
        except Exception as e:
            print("  融資融券資料失敗：", str(e)[:80])
    if len(parts) == 2:
        d = pd.concat(parts, axis=1).sort_index()
        d.to_csv(path)
        return d
    if path.exists() and C.USE_FINMIND:
        if not offline:
            print("  ⚠ 籌碼面改用快取")
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return pd.concat(parts, axis=1).sort_index() if parts else None


def load_all(offline=False, now=None):
    """回傳 (台積電 K 線, 加權指數收盤, {美股代號: 收盤}, 籌碼)。"""
    print("讀取行情……")
    tw = fetch_ohlcv(C.TICKER, offline=offline)
    if tw is None:
        raise RuntimeError("沒有台積電股價資料，請確認網路後重試。")
    tw = clean_tw(tw, now)
    twii = fetch_ohlcv("^TWII", offline=offline)
    twii = None if twii is None else twii["Close"].dropna()
    us = {}
    for k, sym in C.US_TICKERS.items():
        d = fetch_ohlcv(sym, offline=offline)
        if d is None or len(d) < 300:
            print(f"  略過 {k}（{sym}）")
            continue
        us[k] = clean_us(d, now)["Close"]
    miss = [k for k in C.CORE_US if k not in us]
    if miss:
        raise RuntimeError(f"缺少必要的美股資料 {miss}，請稍後重試。")
    chips = fetch_chips(offline)
    print(f"  台積電 {tw.index[0].date()} ~ {tw.index[-1].date()}，{len(tw)} 個交易日；"
          f"美股到 {us['ADR'].index[-1].date()}；籌碼面 {'有' if chips is not None else '無'}")
    return tw, twii, us, chips
