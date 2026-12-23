# -*- coding: utf-8 -*-
"""所有可調整的設定都在這裡。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data_cache"        # 下載過的資料（斷線時會改用這裡的）
RESULTS = ROOT / "results"         # 表格、圖、測試集預測
ARTIFACT = ROOT / "artifacts" / "model.pt"     # 訓練好的模型
LOG = ROOT / "predictions_log.csv"             # 每天早上的正式預測紀錄
BEST_PARAMS = ROOT / "best_params.json"        # tune.py 找到的參數（有檔案就自動套用）

TICKER = "2330.TW"
START_DATE = "2010-01-01"

# ---------- 目標 ----------
# c2c：前一日收盤 → 當日收盤（一般說的「明天會不會漲」，包含開盤跳空）
# o2c：當日開盤 → 當日收盤（早上看到預測後真正買得到的部分）
TARGETS = ["c2c", "o2c"]
TARGET_NAME = {"c2c": "收盤到收盤", "o2c": "開盤到收盤"}

# ---------- 外部市場 ----------
US_TICKERS = {
    "ADR": "TSM", "SOX": "^SOX", "NDX": "^IXIC", "NVDA": "NVDA", "AMD": "AMD", "ASML": "ASML",
    "AAPL": "AAPL", "VIX": "^VIX", "TNX": "^TNX", "OIL": "CL=F", "USDTWD": "TWD=X",
}
CORE_US = ["ADR", "SOX"]           # 缺這兩個就不能訓練／預測
USE_FINMIND = True
FINMIND_TOKEN = ""                 # 有 token 可填，沒有就留空

# ---------- 新聞 ----------
NEWS_SOURCES = ["yahoo", "rss", "gdelt"]
NEWS_IN_TRAINING = "auto"          # "auto"：驗證集有改善才加入；True：一定加入；False：只顯示
NEWS_AUTO_MIN_GAIN = 0.002         # auto 模式下，驗證集 log loss 至少要下降這麼多
NEWS_MIN_DAYS = 250                # 標題累積到這麼多天才可以當特徵
NEWS_START = "2017-02-01"

# ---------- 切分與模型 ----------
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
PRUNE_CORR = 0.95
PARAMS = {"window": 20, "hidden": 32, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-3, "deadzone": 0.003}
LSTM_LR_SCALE = 0.5                # LSTM 用較低的學習率，避免退化成只猜一邊
BATCH, EPOCHS, PATIENCE = 64, 80, 10
SEEDS = [42, 7, 123, 2024, 99]
ABLATION_SEEDS = [42, 7, 123]
BCE_WEIGHT = 1.0
WF_FOLDS = 6

# ---------- 回測成本（請依自己的券商調整）----------
FEE = 0.001425                     # 手續費（單邊）
FEE_DISCOUNT = 0.6                 # 手續費折扣，1.0 = 沒打折
TAX_DAYTRADE = 0.0015              # 當沖證交稅
TAX_NORMAL = 0.003                 # 一般證交稅
SLIPPAGE = 0.0005                  # 單邊滑價估計

if BEST_PARAMS.exists():
    PARAMS.update(json.loads(BEST_PARAMS.read_text(encoding="utf-8")))

for _p in (CACHE, RESULTS, ARTIFACT.parent):
    _p.mkdir(parents=True, exist_ok=True)
