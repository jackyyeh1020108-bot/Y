# -*- coding: utf-8 -*-
"""新聞：Yahoo、Google News（近期標題）與 GDELT（2017 年起的每日語氣與數量）。"""
import email.utils
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote

import pandas as pd

import config as C

RELEVANT = r"TSM|Taiwan Semi|台積|台积|2330|晶圓代工|先進製程|CoWoS"
HEAD = {"User-Agent": "Mozilla/5.0 (student research project)"}
GDELT_QUERY = '(TSMC OR "Taiwan Semiconductor")'
COLS = ["published_utc", "title", "source", "score"]

# 搜尋關鍵字：要多抓就加一行
RSS_QUERIES = [
    ("台積電 OR 2330", "zh-TW", "TW", "TW:zh-Hant"),
    ("台積電 法說會 OR 營收 OR 財報", "zh-TW", "TW", "TW:zh-Hant"),
    ("台積電 先進製程 OR CoWoS OR 2奈米 OR 擴產", "zh-TW", "TW", "TW:zh-Hant"),
    ("台積電 外資 OR 目標價 OR 評等", "zh-TW", "TW", "TW:zh-Hant"),
    ("晶圓代工 OR 半導體 輝達 OR 美國 管制 OR 關稅", "zh-TW", "TW", "TW:zh-Hant"),
    ("TSMC OR \"Taiwan Semiconductor\"", "en-US", "US", "US:en"),
    ("TSMC earnings OR revenue OR guidance", "en-US", "US", "US:en"),
    ("TSMC price target OR upgrade OR downgrade", "en-US", "US", "US:en"),
    ("TSMC export controls OR tariff OR Nvidia OR Apple", "en-US", "US", "US:en"),
]

# 情緒詞典：要加分／扣分的詞就加在這裡
POS_ZH = ["利多", "看好", "上調", "調升", "上修", "創高", "新高", "大漲", "暴漲", "飆漲", "走強", "強勁", "成長", "增長",
          "超預期", "優於預期", "優於市場預期", "買超", "加碼", "樂觀", "擴產", "擴廠", "訂單滿", "滿載", "獲利", "賺",
          "回升", "反彈", "亮眼", "旺", "受惠", "突破", "漲停", "強勢", "喜訊", "捷報", "大單", "搶單", "供不應求",
          "需求強", "需求旺", "調高目標價", "目標價上調", "買進", "強力買進", "升評", "營收創", "稅後純益創", "毛利率提升",
          "漲價", "價格調漲", "AI 需求", "AI需求", "領先", "護國神山", "法人看多", "多頭", "站上", "漲勢", "攀升", "大增"]
NEG_ZH = ["利空", "看壞", "不看好", "下調", "調降", "下修", "崩跌", "重挫", "大跌", "暴跌", "走弱", "下滑", "衰退", "疲弱",
          "低於預期", "不如預期", "不及預期", "賣超", "減碼", "悲觀", "裁員", "制裁", "管制", "出口管制", "關稅", "禁令",
          "疑慮", "擔憂", "風險", "衝擊", "減產", "停工", "虧損", "警告", "恐慌", "跌停", "弱勢", "壞消息", "砍單", "庫存過剩",
          "需求疲軟", "需求轉弱", "調降目標價", "目標價下調", "賣出", "降評", "毛利率下滑", "漲幅收斂", "空頭", "跌破", "失守",
          "跌勢", "大減", "地震", "停電", "調查", "罰款", "訴訟", "地緣政治", "兩岸緊張", "台海"]
POS_EN = {"surge", "surges", "soar", "soars", "beat", "beats", "record", "growth", "strong", "stronger", "rally", "rallies",
          "upgrade", "upgrades", "upgraded", "bullish", "gain", "gains", "rise", "rises", "boost", "boosts", "optimistic",
          "expands", "expansion", "outperform", "jump", "jumps", "rebound", "rebounds", "tops", "robust", "accelerate",
          "breakthrough", "milestone", "profit", "profits", "raises", "raised", "overweight"}
NEG_EN = {"plunge", "plunges", "fall", "falls", "drop", "drops", "miss", "misses", "weak", "weaker", "slump", "downgrade",
          "downgrades", "downgraded", "bearish", "loss", "losses", "cut", "cuts", "tariff", "tariffs", "sanction",
          "sanctions", "ban", "bans", "risk", "risks", "fear", "fears", "decline", "declines", "probe", "tumble", "tumbles",
          "selloff", "warn", "warns", "warning", "concern", "concerns", "slowdown", "delay", "delays", "lawsuit",
          "restrict", "restrictions", "shortage", "crisis", "underweight", "lowers", "lowered", "retreat", "retreats"}
# 英文片語（先比對，命中後從文字移除，避免被單字重複計算）
POS_EN_PHRASES = ["all-time high", "record high", "beats estimates", "beat expectations", "raises price target",
                  "price target raised", "raises guidance", "strong demand", "ahead of expectations"]
NEG_EN_PHRASES = ["export control", "export controls", "price target cut", "cuts price target", "lowers price target",
                  "misses estimates", "missed expectations", "below expectations", "supply chain disruption", "trade war"]


def score_text(text):
    """回傳 -1~1 的情緒分數：(正面詞數 - 負面詞數) / (正面詞數 + 負面詞數)；沒有命中詞則為 0。
    中文／英文片語都「由長到短」比對，命中後就從文字中拿掉，所以『不看好』不會被拆成『看好』算成正面。"""
    if not isinstance(text, str) or not text:
        return 0.0
    t = text.lower()
    pos = neg = 0
    lex = ([(w.lower(), 1) for w in POS_ZH] + [(w.lower(), -1) for w in NEG_ZH]
           + [(w, 1) for w in POS_EN_PHRASES] + [(w, -1) for w in NEG_EN_PHRASES])
    for w, sign in sorted(lex, key=lambda x: len(x[0]), reverse=True):
        c = t.count(w)
        if c:
            t = t.replace(w, " ")
            if sign > 0:
                pos += c
            else:
                neg += c
    words = re.findall(r"[a-z']+", t)
    pos += sum(w in POS_EN for w in words)
    neg += sum(w in NEG_EN for w in words)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


# ---------- 近期標題 ----------
def google_news():
    import requests
    rows = []
    for q, hl, gl, ceid in RSS_QUERIES:
        try:
            r = requests.get(f"https://news.google.com/rss/search?q={quote(q + ' when:7d')}&hl={hl}&gl={gl}&ceid={ceid}",
                             headers=HEAD, timeout=30)
            r.raise_for_status()
            for it in ET.fromstring(r.content).iter("item"):
                src = it.findtext("source") or ""
                title = (it.findtext("title") or "").strip()
                if src and title.endswith(" - " + src):
                    title = title[: -len(src) - 3]
                ts = pd.Timestamp(email.utils.parsedate_to_datetime(it.findtext("pubDate"))).tz_convert("UTC").tz_localize(None)
                rows.append((ts, title, "google:" + src))
        except Exception as e:
            print(f"  Google News「{q[:20]}」失敗：{type(e).__name__}: {str(e)[:60]}")
    return rows


def yahoo_news():
    import yfinance as yf
    rows = []
    for sym in (C.TICKER, "TSM"):
        try:
            for it in yf.Ticker(sym).news or []:
                c = it.get("content") or it
                pub = c.get("pubDate") or it.get("providerPublishTime")
                if c.get("title") and pub:
                    ts = pd.to_datetime(pub, unit="s" if isinstance(pub, (int, float)) else None, utc=True)
                    rows.append((ts.tz_localize(None), c["title"].strip(), "yahoo"))
        except Exception as e:
            print(f"  Yahoo {sym} 新聞失敗：{type(e).__name__}: {str(e)[:60]}")
    return rows


def update_articles(offline=False):
    """抓新標題，和之前累積的合併、去重，只留與台積電有關的。"""
    path = C.CACHE / "articles.csv"
    old = pd.read_csv(path, parse_dates=["published_utc"]) if path.exists() else pd.DataFrame(columns=COLS)
    rows = []
    if not offline:
        rows += google_news() if "rss" in C.NEWS_SOURCES else []
        rows += yahoo_news() if "yahoo" in C.NEWS_SOURCES else []
    new = pd.DataFrame(rows, columns=COLS[:3])
    art = pd.concat([d for d in (old, new) if len(d)], ignore_index=True) if len(old) + len(new) else old
    if art.empty:
        return art
    art = art[art["title"].str.contains(RELEVANT, case=False, regex=True)].copy()
    art["published_utc"] = pd.to_datetime(art["published_utc"])
    art["score"] = [score_text(t) for t in art["title"]]       # 每次重算，改詞典後舊標題也會更新
    art["_k"] = art["title"].str.lower().str.replace(r"\W", "", regex=True)
    art = art.sort_values("published_utc").drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
    art.to_csv(path, index=False)
    return art


# ---------- GDELT ----------
def _gdelt_get(mode, start, end):
    import requests
    p = {"query": GDELT_QUERY, "mode": mode, "format": "json",
         "startdatetime": f"{start:%Y%m%d}000000", "enddatetime": f"{end:%Y%m%d}235959"}
    for wait in (30, 90, None):
        r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=p, headers=HEAD, timeout=90)
        if r.status_code != 429 or wait is None:
            break
        print(f"    GDELT 要求降低頻率，等 {wait} 秒……")
        time.sleep(wait)
    r.raise_for_status()
    pts = r.json()["timeline"][0]["data"]
    s = pd.Series([float(x["value"]) for x in pts], index=pd.to_datetime([x["date"] for x in pts], format="%Y%m%dT%H%M%SZ"))
    g = s.groupby(s.index.normalize())                          # 同一天可能有多筆：數量加總、語氣平均
    return g.sum() if mode == "timelinevolraw" else g.mean()


def update_gdelt(offline=False):
    """整段歷史一次要回來（每個序列 1 次請求），之後只補新的日期。被限流就整個停止，下次再補。"""
    path = C.CACHE / "gdelt.csv"
    old = pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else pd.DataFrame()
    if offline or "gdelt" not in C.NEWS_SOURCES:
        return old
    end = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    out = {}
    for name, mode in (("gdelt_tone", "timelinetone"), ("gdelt_vol", "timelinevolraw")):
        prev = old[name].dropna() if name in old else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        start = prev.index[-1] - pd.Timedelta(days=3) if len(prev) else pd.Timestamp(C.NEWS_START)
        try:
            s = _gdelt_get(mode, start, end)
            out[name] = pd.concat([prev[prev.index < s.index[0]], s])
            print(f"  GDELT {name}：{out[name].index[0].date()} ~ {out[name].index[-1].date()}（{len(out[name])} 天）")
            time.sleep(8)
        except Exception as e:
            print(f"  GDELT 這次抓不到（{type(e).__name__}: {str(e)[:50]}），先略過，下次執行再補。")
            out.update({n: old[n].dropna() for n in old if n not in out})
            break
    df = pd.DataFrame(out)
    if len(df):
        df = df.asfreq("D") if df.index.is_unique else df
        df.to_csv(path)
    return df


def load_news(offline=False):
    """回傳 (標題表, 可當特徵的每日資料)。"""
    print("讀取新聞……")
    art = update_articles(offline)
    g = update_gdelt(offline)
    daily = [g[[c for c in g if g[c].notna().sum() >= C.NEWS_MIN_DAYS]]] if len(g) else []
    if len(art):
        k = art.groupby(art["published_utc"].dt.normalize())["score"]
        a = pd.DataFrame({"head_score": k.mean(), "head_vol": k.size().astype(float)})
        n = len(a)
        print(f"  與台積電有關的標題累積 {len(art)} 則、{n} 天" +
              ("" if n >= C.NEWS_MIN_DAYS else f"（滿 {C.NEWS_MIN_DAYS} 天才能當特徵，目前只顯示）"))
        if n >= C.NEWS_MIN_DAYS:
            daily.append(a.asfreq("D"))
    daily = [d for d in daily if d.shape[1]]
    return art, (pd.concat(daily, axis=1).sort_index() if daily else None)
