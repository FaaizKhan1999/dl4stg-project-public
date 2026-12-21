"""PEMS08 standard benchmark of our Graph WaveNet layers (chunk 12, section 5; run on a Kaggle GPU).
GraphConv and GatedLayer below are VERBATIM copies of src/models/gwnet.py (commit f372768), so this checks
our implementation; the rest is the standard protocol (see the comment block after the classes).
    python scripts/external_gwn_benchmark.py [--epochs 100] [--max_minutes 170]   (downloads PEMS08)"""
import os
import torch
import torch.nn.functional as Fn
from torch import nn


class GraphConv(nn.Module):
    def __init__(self, c: int, support_names: list[str], order: int, dropout: float):
        super().__init__()
        self.order = order
        self.terms = nn.ModuleDict({"self": nn.Conv2d(c, c, 1)})
        for n in support_names:
            for k in range(1, order + 1):
                self.terms[f"{n}_{k}"] = nn.Conv2d(c, c, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, supports: dict):          # x [B, C, N, T]
        out = self.terms["self"](x)
        for n, A in supports.items():
            h = x
            for k in range(1, self.order + 1):
                h = torch.einsum("vw,bcwt->bcvt", A, h)   # node v gathers from its row of A
                out = out + self.terms[f"{n}_{k}"](h)
        return self.drop(out)


class GatedLayer(nn.Module):
    def __init__(self, c: int, dilation: int, gconv: GraphConv):
        super().__init__()
        self.dil = dilation
        self.filt = nn.Conv2d(c, c, (1, 2), dilation=(1, dilation))
        self.gate = nn.Conv2d(c, c, (1, 2), dilation=(1, dilation))
        self.skip = nn.Conv2d(c, c, 1)
        self.gconv = gconv

    def forward(self, x, supports):
        xp = Fn.pad(x, (self.dil, 0))               # causal: left padding only
        h = torch.tanh(self.filt(xp)) * torch.sigmoid(self.gate(xp))
        s = self.skip(h[..., -1:])                  # skip at the origin step
        return self.gconv(h, supports) + x, s       # residual


# ---------------------------------------------------------------- standard PEMS08 benchmark
# Full PEMS08 (170 sensors, 5-minute flow), the standard protocol: 6:2:2 split in time, 12-step
# input -> 12-step output, z-score of flow (train mean / std), inputs [flow, time of day], masked
# MAE loss (true flow 0 = missing), Adam lr 1e-3, weight decay 1e-4, gradient clip 5, batch 64,
# up to EPOCHS epochs, the epoch with the lowest validation MAE kept; test MAE averaged over the
# 12 steps (masked, real flow). Model: OUR GatedLayer / GraphConv (copied verbatim above from
# src/models/gwnet.py) with Graph WaveNet's original settings: 32 channels, 8 layers of dilations
# 1, 2, 1, 2, ..., kernel 2, graph-conv order 2, dropout 0.3, forward + backward transition
# matrices of the road-distance kernel graph + adaptive adjacency (node embeddings of size 10),
# end layers ReLU -> 1x1 conv (32 -> 512) -> ReLU -> 1x1 conv (512 -> 12).
import argparse
import hashlib
import json
import time
import urllib.request

import numpy as np
import pandas as pd

HF = "https://huggingface.co/datasets/Davidham3/pems-stsgcn/resolve/main/PEMS08/"


def fetch(name):
    path = f"/kaggle/working/{name}" if os.path.isdir("/kaggle/working") else name
    if not os.path.exists(path):
        urllib.request.urlretrieve(HF + name, path)
    return path, hashlib.sha256(open(path, "rb").read()).hexdigest()


def kernel_supports(n):
    e = pd.read_parquet(fetch("PEMS08_edges.parquet")[0]).astype({"from_id": int, "to_id": int})
    e = e.groupby(["from_id", "to_id"], as_index=False)["cost"].min()
    sigma = e["cost"].std()
    W = np.zeros((n, n))
    w = np.exp(-(e["cost"] / sigma) ** 2)
    keep = (w >= 0.1) & (e["from_id"] != e["to_id"])
    W[e["from_id"][keep], e["to_id"][keep]] = w[keep]

    def rownorm(M):
        r = M.sum(1, keepdims=True)
        return np.where(r > 0, M / np.where(r > 0, r, 1), 0.0)
    return rownorm(W), rownorm(W.T), int(keep.sum())


class BenchGWN(nn.Module):
    def __init__(self, n, fixed, c=32, layers=8, end=512, out=12, adp_dim=10, dropout=0.3, n_in=2):
        super().__init__()
        names = ["fwd", "bwd", "adp"]
        for nm, A in zip(names, fixed):
            self.register_buffer(f"A_{nm}", torch.as_tensor(A, dtype=torch.float32))
        self.start = nn.Conv2d(n_in, c, 1)
        self.layers = nn.ModuleList(GatedLayer(c, 1 if i % 2 == 0 else 2, GraphConv(c, names, 2, dropout))
                                    for i in range(layers))
        self.E1 = nn.Parameter(torch.randn(n, adp_dim))
        self.E2 = nn.Parameter(torch.randn(n, adp_dim))
        self.end1 = nn.Conv2d(c, end, 1)
        self.end2 = nn.Conv2d(end, out, 1)

    def forward(self, x):                                   # x [B, n_in, N, 12]
        sup = {"fwd": self.A_fwd, "bwd": self.A_bwd, "adp": torch.softmax(torch.relu(self.E1 @ self.E2.T), 1)}
        h = self.start(x)
        skip = 0
        for layer in self.layers:
            h, s = layer(h, sup)
            skip = skip + s
        z = self.end2(torch.relu(self.end1(torch.relu(skip))))   # [B, 12, N, 1]
        return z[..., 0]                                          # [B, 12, N]


def masked_mae(pred, y):
    m = (y != 0).float()
    m = m / m.mean().clamp(min=1e-8)
    return (torch.abs(pred - y) * m).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--max_minutes", type=float, default=170)
    args, _ = ap.parse_known_args()
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path, sha = fetch("PEMS08_series.parquet")
    s = pd.read_parquet(path)
    flow = np.stack(s["flow"].to_numpy()).astype(np.float32)          # [T, N]
    T, N = flow.shape
    tod = (np.arange(T) % 288) / 288.0
    n_tr, n_va = int(round(T * 0.6)), int(round(T * 0.2))
    mu, sd = flow[:n_tr].mean(), flow[:n_tr].std()
    X = np.stack([(flow - mu) / sd, np.broadcast_to(tod[:, None], (T, N))], 0).astype(np.float32)  # [2, T, N]
    starts = np.arange(0, T - 23)                         # input t..t+11, output t+12..t+23

    def split(lo, hi):                                    # windows lying wholly in [lo, hi)
        return starts[(starts >= lo) & (starts + 24 <= hi)]
    sets = {"train": split(0, n_tr), "val": split(n_tr, n_tr + n_va), "test": split(n_tr + n_va, T)}
    Xt = torch.from_numpy(X).to(dev)
    Ft = torch.from_numpy(flow).to(dev)

    def batch(idx):
        idx = torch.as_tensor(idx, device=dev)
        w = idx[:, None] + torch.arange(12, device=dev)[None]
        x = Xt[:, w].permute(1, 0, 3, 2)                  # [B, 2, N, 12]
        y = Ft[w + 12]                                    # [B, 12, N]
        return x, y
    fwd, bwd, n_edges = kernel_supports(N)
    model = BenchGWN(N, [fwd, bwd]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    t0, best, hist = time.time(), (np.inf, None, -1), []

    def evaluate(name):
        model.eval()
        maes = np.zeros(12)
        cnt = np.zeros(12)
        with torch.no_grad():
            for ch in np.array_split(sets[name], max(1, len(sets[name]) // 64)):
                x, y = batch(ch)
                p = model(x) * sd + mu
                m = (y != 0).float()
                maes += (torch.abs(p - y) * m).sum((0, 2)).cpu().numpy()
                cnt += m.sum((0, 2)).cpu().numpy()
        model.train()
        return maes / cnt
    for ep in range(args.epochs):
        perm = np.random.permutation(sets["train"])
        for ch in np.array_split(perm, len(perm) // 64):
            x, y = batch(ch)
            loss = masked_mae(model(x) * sd + mu, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        va = evaluate("val").mean()
        hist.append({"epoch": ep + 1, "val_mae": float(va), "minutes": round((time.time() - t0) / 60, 2)})
        print(json.dumps(hist[-1]), flush=True)
        if va < best[0]:
            best = (va, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit reached", flush=True)
            break
    model.load_state_dict(best[1])
    te = evaluate("test")
    out = {"source_sha256": sha, "device": str(dev), "N": N, "T": T, "kernel_edges": n_edges,
           "windows": {k: int(len(v)) for k, v in sets.items()}, "epochs_run": len(hist), "best_epoch": best[2],
           "val_mae_best": float(best[0]), "test_mae_mean_12": float(te.mean()),
           "test_mae_by_step": [round(float(v), 3) for v in te],
           "test_mae_steps_3_6_12": [float(te[2]), float(te[5]), float(te[11])],
           "minutes": round((time.time() - t0) / 60, 1), "history": hist}
    json.dump(out, open("/kaggle/working/result.json" if os.path.isdir("/kaggle/working") else "result.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
