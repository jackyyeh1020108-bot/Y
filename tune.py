# -*- coding: utf-8 -*-
"""隨機搜尋神經網路參數。只用訓練集與驗證集，不碰測試集。
python tune.py --trials 20      找到更好的就寫入 best_params.json，之後 train.py 會自動套用"""
import argparse
import json
import sys

import numpy as np

import config as C
import data
import features
from models import Scaler, fit_net, log_loss, net_predict, windows
from train import split

SPACE = {"window": [5, 10, 20, 40], "hidden": [16, 32, 64], "dropout": [.2, .3, .4, .5], "lr": [3e-4, 1e-3, 2e-3],
         "weight_decay": [1e-4, 1e-3, 1e-2], "deadzone": [0, .003, .005]}


def score(prm, X, Y, tr, va, seeds=(42, 7)):
    out = []
    w = prm["window"]
    Z = Scaler().fit(X[: tr[-1] + 1])(X)
    for t in C.TARGETS:
        r = Y[t].to_numpy()
        k = tr[(tr >= w - 1) & (np.abs(r[tr]) >= prm["deadzone"])]
        sc = float(np.std(r[tr]))
        p = np.mean([net_predict(fit_net("LNN", windows(Z, k, w), r[k], windows(Z, va, w), r[va], s, prm, sc)[0], windows(Z, va, w), sc)[1]
                     for s in seeds], 0)
        out.append(log_loss((r[va] > 0).astype(float), p))
    return float(np.mean(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    F, Y, _ = features.build(*data.load_all(a.offline))
    ok = Y[["c2c", "o2c"]].notna().all(axis=1)
    F, Y = F[ok], Y[ok]
    tr, va, _ = split(len(F))
    X = F[features.prune(list(F.columns), F.iloc[tr])].to_numpy(float)
    rng = np.random.default_rng(0)
    base = best = score(C.PARAMS, X, Y, tr, va)
    prm = dict(C.PARAMS)
    print(f"目前參數：驗證集 log loss {base:.4f}  {prm}")
    for i in range(a.trials):
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        s = score(c, X, Y, tr, va)
        print(f"  {i + 1:2d}/{a.trials}  {s:.4f}{'  ← 最佳' if s < best else ''}  {c}")
        if s < best:
            best, prm = s, c
    if base - best > .001:
        C.BEST_PARAMS.write_text(json.dumps(prm, indent=2), encoding="utf-8")
        print(f"log loss {base:.4f} → {best:.4f}，已寫入 {C.BEST_PARAMS.name}，請重新執行 train.py")
    else:
        print("沒有明顯更好的參數，維持原設定。")
