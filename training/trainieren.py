"""Erzeugt Übungsbilder, trainiert das Netz und schreibt umriss.onnx. Aufruf siehe README.md."""

import sys, time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
import teile
from netz import Net

ordner, anzahl, mins = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
init = sys.argv[4] if len(sys.argv) > 4 else None
teile.bilder(ordner)
with Pool() as pool:
    paare = pool.map(teile.sample, range(anzahl), 64)
X = np.stack([p[0] for p in paare])
Y = np.stack([p[1] for p in paare])
del paare
torch.manual_seed(0)
P = np.random.default_rng(1).permutation(len(X))
va, tr = P[:300], P[300:]
n = Net().to(memory_format=torch.channels_last)
if init:
    n.load_state_dict(torch.load(init))
lr = 2e-3 if init else 3e-3
o = torch.optim.AdamW(n.parameters(), lr=lr, weight_decay=1e-2)


def T(i):
    return torch.from_numpy(X[i]).permute(0, 3, 1, 2).float() / 255, torch.from_numpy(Y[i]).float() / 255


def loss(p, y):
    e = (F.max_pool2d(y, 7, 1, 3) + F.max_pool2d(-y, 7, 1, 3)).clamp(0, 1)
    w = (1 + 4 * e) * torch.tensor([1.0, 0.6]).view(1, 2, 1, 1)
    b = (F.binary_cross_entropy_with_logits(p, y, reduction="none") * w).mean()
    s = p.sigmoid()
    return b + 0.5 * (1 - (2 * (s * y).sum((2, 3)) + 1) / (s.sum((2, 3)) + y.sum((2, 3)) + 1))[:, 0].mean()


def val():
    n.eval()
    with torch.no_grad():
        r = []
        for i in range(0, 300, 50):
            x, y = T(va[i : i + 50])
            p = n(x)[:, 0] > 0
            y = y[:, 0] > 0.5
            r.append(((p & y).sum((1, 2)) + 1) / ((p | y).sum((1, 2)) + 1))
    n.train()
    r = torch.cat(r)
    return r.mean().item(), (r > 0.95).float().mean().item()


t0 = time.time()
it = 0
L = 0
while True:
    f = (time.time() - t0) / 60 / mins
    if f >= 1:
        break
    for g in o.param_groups:
        g["lr"] = lr * min(1, (it + 1) / 50) * max(0.01, 0.5 * (1 + np.cos(np.pi * f)))
    x, y = T(np.random.choice(tr, 32))
    k = np.random.randint(4)
    x = torch.rot90(x, k, (2, 3))
    y = torch.rot90(y, k, (2, 3))
    if np.random.rand() < 0.5:
        x = x.flip(3)
        y = y.flip(3)
    x = (
        (x * (1 + 0.3 * (torch.rand(32, 3, 1, 1) - 0.5)) - 0.5) * (1 + 0.5 * (torch.rand(32, 1, 1, 1) - 0.5))
        + 0.5
        + 0.2 * (torch.rand(32, 1, 1, 1) - 0.5)
    ).clamp(0, 1)
    if np.random.rand() < 0.3:
        x = x[:, torch.randperm(3)]
    l = loss(n(x.contiguous(memory_format=torch.channels_last)), y)
    o.zero_grad()
    l.backward()
    o.step()
    L += l.item()
    it += 1
    if it % 50 == 0:
        print(
            it,
            round((time.time() - t0) / 60, 1),
            round(L / 50, 4),
            *(val() if it % 400 == 0 else ()),
            flush=True
        )
        L = 0
        torch.save(n.state_dict(), "net.pt")
n.eval()
print("end", it, val())
torch.save(n.state_dict(), "net.pt")
torch.onnx.export(
    n,
    torch.zeros(1, 3, 160, 160),
    "umriss.onnx",
    opset_version=12,
    input_names=["bild"],
    output_names=["teil"],
    dynamo=False,
)
