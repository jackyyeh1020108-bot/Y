# -*- coding: utf-8 -*-
"""台積電漲跌預測：線上測試網頁。本機執行：streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

import config as C
import data
import features
from predict import load

st.set_page_config(page_title="台積電漲跌預測", page_icon="📈")


@st.cache_resource
def get_model():
    return load()


@st.cache_data(ttl=3600, show_spinner="讀取行情中……")
def get_features():
    try:
        tw, twii, us, chips = data.load_all(False)
    except Exception:
        tw, twii, us, chips = data.load_all(True)          # 抓不到就用快取
    target = data.next_session(tw.index[-1])
    F = features.build(tw, twii, us, chips, None, target)[0]
    return F, str(target.date())


def run(F):
    """用特徵表最後一列做預測（前面的列提供時間窗口）。"""
    cols, models, _, _ = get_model()
    X = F.reindex(columns=cols).to_numpy(float)
    return {t: float(m.predict(X, np.array([len(X) - 1]))[0][0]) for t, m in models.items()}


def show(p):
    a, b = st.columns(2)
    for box, t in ((a, "c2c"), (b, "o2c")):
        box.metric(f"{C.TARGET_NAME[t]}：上漲機率", f"{p[t]:.1%}")
        box.write("預測：**偏漲**" if p[t] > .5 else "預測：**偏跌或持平**")
    st.caption("開盤到收盤的模型在測試期沒有顯著預測力，僅供參考。本網頁為課程作業，不是投資建議。")


cols, _, metrics, until = get_model()
st.title("📈 台積電 2330 漲跌預測")
st.write(f"測試期準確率：收盤到收盤 {metrics['c2c']['acc']:.1%}、開盤到收盤 {metrics['o2c']['acc']:.1%}。模型資料到 {until}。")

tab1, tab2, tab3 = st.tabs(["① 輸入測試資料", "② 上傳 CSV", "③ 查歷史某一天"])

with tab1:
    F, target = get_features()
    st.write(f"輸入前一晚美股的漲跌幅（%），預測下一個交易日。預設值為目前最新資料（目標日 {target}），其餘特徵沿用最新值。")
    names = {"ADR_Overnight": "台積電 ADR", "SOX_Overnight": "費城半導體", "NDX_Overnight": "那斯達克",
             "NVDA_Overnight": "輝達", "ASML_Overnight": "ASML"}
    with st.form("manual"):
        vals = {}
        for k, label in names.items():
            if k in cols:
                last = F[k].iloc[-1]
                vals[k] = st.number_input(f"{label} 漲跌幅（%）", -30.0, 30.0,
                                          0.0 if pd.isna(last) else round(float(last) * 100, 2), 0.1)
        go = st.form_submit_button("預測")
    if go:
        G = F.copy()
        for k, v in vals.items():
            G.loc[G.index[-1], k] = v / 100
        show(run(G))

with tab2:
    st.write("下載範本，修改數值後上傳。每一列是一筆測試資料，欄位是模型特徵（比例以小數表示，0.02 = 2%）。")
    F, _ = get_features()
    template = F.reindex(columns=cols).tail(3)
    st.download_button("下載 CSV 範本", template.to_csv(index=False).encode("utf-8-sig"), "test_template.csv", "text/csv")
    up = st.file_uploader("上傳測試資料", type="csv")
    if up is not None:
        try:
            test = pd.read_csv(up)
            known = [c for c in cols if c in test.columns]
            if not known or test.empty:
                st.error("找不到可用的欄位，請使用範本的欄位名稱。")
            else:
                if len(known) < len(cols):
                    st.warning(f"缺少 {len(cols) - len(known)} 個特徵，以缺值處理。")
                base = F.reindex(columns=cols)
                rows = []
                for i, (_, r) in enumerate(test.head(200).iterrows(), 1):
                    G = base.tail(60).copy()
                    G.iloc[-1] = pd.to_numeric(r.reindex(cols), errors="coerce").to_numpy(float)
                    p = run(G)
                    rows.append({"第幾筆": i, "收盤到收盤上漲機率": f"{p['c2c']:.1%}", "開盤到收盤上漲機率": f"{p['o2c']:.1%}"})
                st.dataframe(pd.DataFrame(rows), hide_index=True)
        except Exception as e:
            st.error(f"讀取失敗：{e}")

with tab3:
    path = C.RESULTS / "test_predictions.csv"
    if not path.exists():
        st.info("找不到 results/test_predictions.csv")
    else:
        t = pd.read_csv(path)
        st.write("這些日期沒有用來訓練評估模型，可以對照實際結果。")
        d = st.selectbox("選擇日期", t["date"].tolist()[::-1])
        r = t[t["date"] == d].iloc[0]
        for k in C.TARGETS:
            up_, act = r[f"p_{k}"] > .5, r[f"actual_{k}"]
            st.write(f"**{C.TARGET_NAME[k]}**：上漲機率 {r[f'p_{k}']:.1%}，實際 {act:+.2%}　"
                     + ("✅ 猜對" if up_ == (act > 0) else "❌ 猜錯"))