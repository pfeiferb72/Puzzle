"""Das Netz: 160x160 Pixel hinein, je Pixel ein Wert für das mittlere Teil und einer für alle Teile hinaus."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cb(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class DS(nn.Module):
    def __init__(s, i, o, d=1):
        super().__init__()
        s.b = nn.Sequential(
            nn.Conv2d(i, i, 5, 1, 2 * d, dilation=d, groups=i, bias=False),
            nn.BatchNorm2d(i),
            nn.Conv2d(i, o, 1, bias=False),
            nn.BatchNorm2d(o),
            nn.ReLU(True),
        )
        s.r = i == o

    def forward(s, x):
        return x + s.b(x) if s.r else s.b(x)


class Net(nn.Module):
    def __init__(s, w=(24, 48, 96, 160)):
        super().__init__()
        s.e0 = nn.Sequential(
            nn.Conv2d(3, w[0], 5, 2, 2, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU(True), DS(w[0], w[0])
        )
        s.d = nn.ModuleList()
        s.e = nn.ModuleList()
        for a, b in zip(w, w[1:]):
            s.d.append(cb(a, b, 2) if b < 100 else nn.Sequential(nn.MaxPool2d(2), DS(a, b)))
            s.e.append(
                nn.Sequential(
                    DS(b, b), DS(b, b), *([DS(b, b, 2), DS(b, b), DS(b, b, 2), DS(b, b)] if b >= 96 else [])
                )
            )
        s.u = nn.ModuleList()
        s.l = nn.ModuleList()
        for a, b in list(zip(w, w[1:]))[::-1]:
            s.u.append(nn.Conv2d(b, a, 1))
            s.l.append(nn.Sequential(DS(a, a), DS(a, a)))
        s.o = nn.ConvTranspose2d(w[0], 2, 4, 2, 1)

    def forward(s, x):
        x = s.e0(x)
        k = [x]
        for d, e in zip(s.d, s.e):
            x = e(d(x))
            k.append(x)
        x = k.pop()
        for u, l in zip(s.u, s.l):
            x = l(F.interpolate(u(x), scale_factor=2, mode="bilinear", align_corners=False) + k.pop())
        return s.o(x)
