# -*- coding: utf-8 -*-
"""報告用的圖（存到 results/，不彈視窗）。圖上文字用英文，避免中文字型問題。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

BLUE, ORANGE, GREY = "#2563a8", "#d9782d", "#8a8f98"
LABEL = {"c2c": "close-to-close", "o2c": "open-to-close"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "font.size": 10})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.RESULTS / name)
    plt.close(fig)


def price(tw):
    fig, ax = plt.subplots(figsize=(10, 4))
    c = tw["Close"]
    ax.plot(c, color=BLUE, lw=1.3, label="Adjusted close")
    ax.plot(c.rolling(50).mean(), color=ORANGE, lw=1, label="MA50")
    ax.plot(c.rolling(200).mean(), color=GREY, lw=1, label="MA200")
    ax.set_yscale("log")
    ax.set(title="TSMC (2330.TW) price, log scale", ylabel="TWD")
    ax.legend(frameon=False)
    save(fig, "01_price.png")


def losses(hist):
    fig, ax = plt.subplots(len(hist), 2, figsize=(10, 3.2 * len(hist)), squeeze=False)
    for i, (t, h) in enumerate(hist.items()):
        for j, (k, v) in enumerate(h.items()):
            v = np.array(v)
            ax[i, j].plot(range(1, len(v) + 1), v[:, 0], color=BLUE, label="Train")
            ax[i, j].plot(range(1, len(v) + 1), v[:, 1], color=ORANGE, label="Validation")
            ax[i, j].set(title=f"{k}, {LABEL[t]}", xlabel="Epoch", ylabel="Loss")
            ax[i, j].legend(frameon=False)
    save(fig, "02_loss.png")


def calib(tabs):
    fig, ax = plt.subplots(1, len(tabs), figsize=(5 * len(tabs), 4.4), squeeze=False)
    for a, (t, d) in zip(ax[0], tabs.items()):
        a.plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="Perfect calibration")
        a.plot(d["平均預測機率"], d["實際上漲比例"], "o-", color=BLUE, label="Model")
        a.set(xlim=(0, 1), ylim=(0, 1), title=f"Calibration, {LABEL[t]} (test)", xlabel="Predicted probability of up", ylabel="Actual share of up days")
        a.legend(frameon=False)
    save(fig, "03_calibration.png")


def imp(tabs, top=15):
    fig, ax = plt.subplots(1, len(tabs), figsize=(5.4 * len(tabs), 5), squeeze=False)
    for a, (t, d) in zip(ax[0], tabs.items()):
        d = d.head(top)[::-1]
        a.barh(d["特徵"], d["AUC下降"], xerr=d["標準差"], color=BLUE, error_kw={"ecolor": GREY})
        a.set(title=f"Permutation importance, {LABEL[t]}", xlabel="AUC drop when shuffled (validation)")
    save(fig, "04_importance.png")


def equity(dates, eq):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for (k, v), col in zip(eq.items(), [GREY, "#7fb0dc", BLUE, "#3a8f5c", ORANGE]):
        ax.plot(dates, v, color=col, lw=1.4, label=k)
    ax.axhline(1, color="k", lw=.6)
    ax.set(title="Backtest on the test period (executable prices)", ylabel="Growth of 1")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "05_backtest.png")


def walk(tabs):
    fig, ax = plt.subplots(1, len(tabs), figsize=(5.2 * len(tabs), 3.8), squeeze=False)
    for a, (t, d) in zip(ax[0], tabs.items()):
        x = np.arange(len(d))
        a.plot(x, d["兩者平均"], "o-", color=BLUE, label="LogReg + GBDT")
        a.plot(x, d["多數類"], "s--", color=GREY, label="Majority class")
        a.set(xticks=x, xticklabels=[s[:7] for s in d["期間"]], ylim=(.4, .85), title=f"Walk-forward accuracy, {LABEL[t]}", xlabel="Fold start")
        a.legend(frameon=False)
    save(fig, "06_walk_forward.png")
