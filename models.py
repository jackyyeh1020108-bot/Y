# -*- coding: utf-8 -*-
"""模型：LNN、LSTM（PyTorch）；邏輯迴歸、梯度提升樹（純 numpy，不需要 scikit-learn）。"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Scaler:
    """只用訓練期算平均與標準差；極端值截到 ±5；缺值補 0（= 訓練期平均）。"""
    def fit(self, X):
        self.mean, self.std = np.nanmean(X, 0), np.nanstd(X, 0)
        self.std[self.std < 1e-12] = 1.0
        return self

    def __call__(self, X):
        return np.nan_to_num(np.clip((X - self.mean) / self.std, -5, 5), nan=0.0).astype(np.float32)


# ---------- 神經網路 ----------
class LiquidNet(nn.Module):
    """簡化的液態神經網路：每個神經元的時間常數 tau 隨輸入改變。
    h ← h·e^(-1/τ) + 候選值·(1 - e^(-1/τ))，是該微分方程的精確解，不會像直接除以 τ 那樣衝過頭。"""
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.hidden = hidden
        self.drop_in, self.drop = nn.Dropout(dropout / 2), nn.Dropout(dropout)
        self.cand = nn.Linear(n_in + hidden, hidden)
        self.tau = nn.Linear(n_in + hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.ret, self.up = nn.Linear(hidden, 1), nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.drop_in(x)
        h = x.new_zeros(x.size(0), self.hidden)
        for t in range(x.size(1)):
            z = torch.cat([x[:, t], h], 1)
            keep = torch.exp(-1 / (F.softplus(self.tau(z)) + 0.1))
            h = h * keep + torch.tanh(self.cand(z)) * (1 - keep)
        h = self.drop(self.norm(h))
        return self.ret(h).squeeze(1), self.up(h).squeeze(1)


class LSTMNet(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.drop_in, self.drop = nn.Dropout(dropout / 2), nn.Dropout(dropout)
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.ret, self.up = nn.Linear(hidden, 1), nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.drop(self.norm(self.lstm(self.drop_in(x))[0][:, -1]))
        return self.ret(h).squeeze(1), self.up(h).squeeze(1)


NETS = {"LNN": LiquidNet, "LSTM": LSTMNet}


def windows(Z, pos, w):
    """Z 是標準化後的特徵矩陣；回傳每個 pos 往前 w 天的序列。"""
    return Z[np.asarray(pos)[:, None] + np.arange(-w + 1, 1)[None, :]]


def fit_net(kind, Xtr, rtr, Xva, rva, seed, prm, scale):
    """同時學報酬率（除以訓練期標準差）與方向；用驗證集早停。"""
    torch.manual_seed(seed)
    m = NETS[kind](Xtr.shape[2], prm["hidden"], prm["dropout"]).to(DEVICE)
    lr = prm["lr"] * (C.LSTM_LR_SCALE if kind == "LSTM" else 1)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=prm["weight_decay"])
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEVICE)
    xt, rt, xv, rv = T(Xtr), T(rtr / scale), T(Xva), T(rva / scale)
    ut, uv = (rt > 0).float(), (rv > 0).float()

    def loss(out, r, u):
        return F.smooth_l1_loss(out[0], r) + C.BCE_WEIGHT * F.binary_cross_entropy_with_logits(out[1], u)

    gen = torch.Generator().manual_seed(seed)
    best, state, bad, hist = np.inf, None, 0, []
    for _ in range(C.EPOCHS):
        m.train()
        tot = 0.0
        for b in torch.randperm(len(xt), generator=gen).split(C.BATCH):
            b = b.to(DEVICE)
            opt.zero_grad()
            L = loss(m(xt[b]), rt[b], ut[b])
            L.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            tot += L.item() * len(b)
        m.eval()
        with torch.no_grad():
            v = loss(m(xv), rv, uv).item()
        hist.append((tot / len(xt), v))
        if v < best - 1e-5:
            best, state, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= C.PATIENCE:
                break
    m.load_state_dict(state)
    return m.eval(), hist


def net_predict(m, X, scale):
    with torch.no_grad():
        r, u = m(torch.tensor(np.asarray(X, dtype=np.float32), device=DEVICE))
    return r.cpu().numpy() * scale, torch.sigmoid(u).cpu().numpy()


# ---------- 表格模型 ----------
def tabular(Z, pos):
    """當天的值 + 近 5 天平均。"""
    w = windows(Z, pos, 5)
    return np.concatenate([w[:, -1], w.mean(1)], 1).astype(float)


class LogReg:
    """L2 邏輯迴歸（牛頓法）；正則化強度由驗證集挑。"""
    def _solve(self, A, y, lam):
        w = np.zeros(A.shape[1])
        R = np.eye(len(w)) * lam
        R[-1, -1] = 1e-6                                       # 截距不懲罰
        for _ in range(30):
            p = sigmoid(A @ w)
            step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + R, A.T @ (p - y) + R @ w)
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        return w

    def fit(self, X, y, Xv, yv, lams=(30, 100, 300, 1000, 3000)):
        A = np.c_[X, np.ones(len(X))]
        ws = [self._solve(A, y, l) for l in lams]
        self.w = min(ws, key=lambda w: log_loss(yv, sigmoid(np.c_[Xv, np.ones(len(Xv))] @ w)))
        return self

    def predict(self, X):
        return sigmoid(np.c_[X, np.ones(len(X))] @ self.w)

    def state(self):
        return {"w": torch.tensor(self.w)}

    @classmethod
    def load(cls, s):
        m = cls()
        m.w = s["w"].numpy()
        return m


class GBDT:
    """直方圖梯度提升樹（二元分類），做法與 HistGradientBoosting 相同，驗證集早停。"""
    def __init__(self, trees=300, lr=0.05, depth=3, l2=5.0, min_leaf=40, bins=32, row=0.8, col=0.5, patience=30, seed=0):
        self.k = dict(trees=trees, lr=lr, depth=depth, l2=l2, min_leaf=min_leaf, bins=bins, row=row, col=col,
                      patience=patience, seed=seed)

    def _bin(self, X):
        return np.stack([np.searchsorted(e, X[:, j]) for j, e in enumerate(self.edges)], 1)

    def _leaf(self, B, feat, thr):
        node = np.zeros(len(B), dtype=int)
        r = np.arange(len(B))
        for _ in range(self.k["depth"]):
            node = 2 * node + 1 + (B[r, feat[node]] > thr[node])
        return node - (2 ** self.k["depth"] - 1)

    def fit(self, X, y, Xv, yv):
        k = self.k
        rng = np.random.default_rng(k["seed"])
        nb, D = k["bins"], k["depth"]
        qs = np.linspace(0, 1, nb + 1)[1:-1]
        self.edges = np.quantile(X, qs, axis=0).T
        B, Bv = self._bin(X), self._bin(Xv)
        self.base = float(logit(np.array(y.mean())))
        f, fv = np.full(len(y), self.base), np.full(len(yv), self.base)
        self.trees, best, best_n = [], log_loss(yv, sigmoid(fv)), 0
        nc = max(1, int(X.shape[1] * k["col"]))
        for t in range(k["trees"]):
            p = sigmoid(f)
            g, h = p - y, p * (1 - p)
            rows = rng.permutation(len(y))[: int(len(y) * k["row"])]
            cols = np.sort(rng.permutation(X.shape[1])[:nc])
            Bs, gs, hs = B[np.ix_(rows, cols)], g[rows], h[rows]
            feat, thr = np.zeros(2 ** D - 1, dtype=int), np.full(2 ** D - 1, nb)
            node = np.zeros(len(rows), dtype=int)
            for d in range(D):
                m, off = 2 ** d, 2 ** d - 1
                key = (((node - off)[:, None] * nc + np.arange(nc)) * nb + Bs).ravel()
                H = [np.bincount(key, None if a is None else np.repeat(a, nc), m * nc * nb).reshape(m, nc, nb)
                     for a in (gs, hs, None)]
                L = [np.cumsum(a, 2)[:, :, :-1] for a in H]
                T = [a.sum(2, keepdims=True) for a in H]
                R = [a - b for a, b in zip(T, L)]
                sc = lambda a: a[0] ** 2 / (a[1] + k["l2"])
                gain = sc(L) + sc(R) - sc(T)
                gain[(L[2] < k["min_leaf"]) | (R[2] < k["min_leaf"])] = -1
                flat = gain.reshape(m, -1)
                bi = flat.argmax(1)
                for q in range(m):
                    if flat[q, bi[q]] > 1e-9:
                        feat[off + q], thr[off + q] = cols[bi[q] // (nb - 1)], bi[q] % (nb - 1)
                node = 2 * node + 1 + (B[rows, feat[node]] > thr[node])
            lf = node - (2 ** D - 1)
            val = -k["lr"] * np.bincount(lf, gs, 2 ** D) / (np.bincount(lf, hs, 2 ** D) + k["l2"])
            self.trees.append((feat, thr, val))
            f += val[self._leaf(B, feat, thr)]
            fv += val[self._leaf(Bv, feat, thr)]
            v = log_loss(yv, sigmoid(fv))
            if v < best - 1e-6:
                best, best_n = v, t + 1
            elif t + 1 - best_n >= k["patience"]:
                break
        self.trees = self.trees[:best_n]
        return self

    def predict(self, X):
        B = self._bin(X)
        f = np.full(len(X), self.base)
        for feat, thr, val in self.trees:
            f += val[self._leaf(B, feat, thr)]
        return sigmoid(f)

    def state(self):
        return {"base": self.base, "k": self.k, "edges": torch.tensor(self.edges),
                "trees": [tuple(torch.tensor(a) for a in t) for t in self.trees]}

    @classmethod
    def load(cls, s):
        m = cls(**s["k"])
        m.base, m.edges = s["base"], s["edges"].numpy()
        m.trees = [tuple(a.numpy() for a in t) for t in s["trees"]]
        return m


# ---------- 組合：四類模型加權 + 機率校準 ----------
def fit_weights(P, y):
    """在驗證集找 log loss 最低的權重，再和平均權重各取一半，避免過度貼合驗證集。"""
    n = P.shape[1]
    grid = [np.array(g) / 10 for g in np.ndindex(*(11,) * n) if sum(g) == 10]
    w = min(grid, key=lambda g: log_loss(y, P @ g))
    return 0.5 * w + 0.5 / n


def fit_platt(p, y, ridge=(5.0, 150.0)):
    """機率校準：p' = sigmoid(a·logit(p) + b)，往「不調整」(a=1, b=0) 收斂。
    b 收得比較緊，因為驗證期剛好漲多或跌多，不代表之後也是。"""
    K = np.diag(ridge)
    A = np.c_[logit(p), np.ones(len(p))]
    w0 = np.array([1.0, 0.0])
    w = w0.copy()
    for _ in range(50):
        q = sigmoid(A @ w)
        w = w - np.linalg.solve((A * (q * (1 - q))[:, None]).T @ A + K, A.T @ (q - y) + K @ (w - w0))
    if w[0] < 0:                                               # 驗證集上方向相反 = 沒有預測力，不把訊號反過來用
        w = np.array([0.0, 0.0])
    return w


class Ensemble:
    """一個目標（c2c 或 o2c）的完整模型。"""
    KINDS = ["LNN", "LSTM", "邏輯迴歸", "GBDT"]

    def fit(self, X, r, tr, va, prm, seeds, verbose=True):
        """X：特徵矩陣（含未標準化與缺值）；r：報酬率；tr/va：列位置。"""
        self.prm = {k: prm[k] for k in ("window", "hidden", "dropout")}
        w = prm["window"]
        self.scaler = Scaler().fit(X[: tr[-1] + 1])
        Z = self.scaler(X)
        self.scale = float(np.std(r[tr]))
        tr = tr[tr >= max(w, 5) - 1]
        keep = tr[np.abs(r[tr]) >= prm["deadzone"]]            # 漲跌太小的日子不拿來訓練
        y, yv = (r[keep] > 0).astype(float), (r[va] > 0).astype(float)
        self.nets, self.hist = {}, {}
        S, Sv = windows(Z, keep, w), windows(Z, va, w)
        for kind in ("LNN", "LSTM"):
            fits = [fit_net(kind, S, r[keep], Sv, r[va], s, prm, self.scale) for s in seeds]
            self.nets[kind], self.hist[kind] = [f[0] for f in fits], fits[0][1]
            if verbose:
                print(f"    {kind} 完成（{len(seeds)} 個種子）")
        A, Av = tabular(Z, keep), tabular(Z, va)
        self.lr = LogReg().fit(A, y, Av, yv)
        self.gb = GBDT().fit(A, y, Av, yv)
        P = self.members(X, va)[0]
        self.w = fit_weights(P, yv)
        self.platt = fit_platt(P @ self.w, yv)
        return self

    def members(self, X, pos):
        """回傳 (每類模型的機率, 預測報酬率, 各個神經網路的機率)。"""
        Z = self.scaler(X)
        S, A = windows(Z, pos, self.prm["window"]), tabular(Z, pos)
        o = {k: [net_predict(m, S, self.scale) for m in ms] for k, ms in self.nets.items()}
        P = np.c_[np.mean([a[1] for a in o["LNN"]], 0), np.mean([a[1] for a in o["LSTM"]], 0),
                  self.lr.predict(A), self.gb.predict(A)]
        ret = np.mean([a[0] for k in o for a in o[k]], 0)
        return P, ret, np.array([a[1] for k in o for a in o[k]])

    def combine(self, P):
        return sigmoid(self.platt[0] * logit(P @ self.w) + self.platt[1])

    def predict(self, X, pos):
        P, ret, _ = self.members(X, pos)
        return self.combine(P), ret, P

    def state(self):
        return {"prm": self.prm, "scale": self.scale, "mean": torch.tensor(self.scaler.mean), "std": torch.tensor(self.scaler.std),
                "nets": {k: [{a: b.cpu() for a, b in m.state_dict().items()} for m in v] for k, v in self.nets.items()},
                "lr": self.lr.state(), "gb": self.gb.state(), "w": torch.tensor(self.w), "platt": torch.tensor(self.platt)}

    @classmethod
    def load(cls, s):
        e = cls()
        e.prm, e.scale, e.w, e.platt = s["prm"], s["scale"], s["w"].numpy(), s["platt"].numpy()
        e.scaler = Scaler()
        e.scaler.mean, e.scaler.std = s["mean"].numpy(), s["std"].numpy()
        e.nets = {}
        for k, sts in s["nets"].items():
            e.nets[k] = []
            for st in sts:
                m = NETS[k](len(e.scaler.mean), e.prm["hidden"], e.prm["dropout"])
                m.load_state_dict(st)
                e.nets[k].append(m.to(DEVICE).eval())
        e.lr, e.gb = LogReg.load(s["lr"]), GBDT.load(s["gb"])
        return e
