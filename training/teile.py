"""Künstliche Fotos von Puzzleteilen mit bekanntem Umriss."""

import cv2, numpy as np, glob, random

cv2.setNumThreads(1)
F = []  # freie Bilder als Motiv, siehe bilder()
N = 160


def bilder(ordner):
    F[:] = sorted(
        glob.glob(ordner + "/**/*.JPEG", recursive=True) + glob.glob(ordner + "/**/*.jpg", recursive=True)
    )
    assert F, "keine Bilder in " + ordner


def edge(a, b, t, R):
    """Eine Seite: t = 1 Nase, -1 Loch, 0 gerade (Rand)."""
    a = np.array(a, float)
    b = np.array(b, float)
    d = b - a
    n = np.array([d[1], -d[0]])
    u = np.linspace(0, 1, 12)
    bow = R.uniform(-0.035, 0.035) * np.sin(np.pi * u) + R.uniform(-0.02, 0.02) * np.sin(2 * np.pi * u)
    if t == 0:
        return [a + d * x for x in (0, 1)]
    mid = 0.5 + R.uniform(-0.09, 0.09)
    r = R.uniform(0.085, 0.135)
    neck = r * R.uniform(0.5, 0.85)
    h = np.sqrt(r * r - neck * neck) + R.uniform(0.02, 0.09)
    sq = R.uniform(0.85, 1.2)
    P = []
    for x, o in zip(u, bow):
        if x < mid - neck * 1.35:
            P.append((x, o))
    s = np.arctan2(-(h - 0.03), -neck)
    e = np.arctan2(-(h - 0.03), neck)
    s0 = np.pi * 2 + np.arctan2(-np.sqrt(max(r * r - neck * neck, 1e-6)), -neck)
    e0 = np.arctan2(-np.sqrt(max(r * r - neck * neck, 1e-6)), neck)
    P.append((mid - neck * 1.05, 0.012 * t))
    for k in range(17):
        w = s0 - np.pi * 0 + (e0 - s0) * k / 16
        P.append((mid + r * sq * np.cos(w), t * (h + r * np.sin(w))))
    P.append((mid + neck * 1.05, 0.012 * t))
    for x, o in zip(u, bow):
        if x > mid + neck * 1.35:
            P.append((x, o))
    return [a + d * x + n * o for x, o in P]


def grid(R):
    """3x3 Raster gemeinsamer Kanten"""
    asp = np.exp(R.uniform(-0.22, 0.22))
    w, h = np.sqrt(asp), 1 / np.sqrt(asp)
    c = [
        [(w * (i - 1.5) + R.gauss(0, 0.025), h * (j - 1.5) + R.gauss(0, 0.025)) for i in range(4)]
        for j in range(4)
    ]
    t = lambda: R.choice((-1, 1))
    H = [[edge(c[j][i], c[j][i + 1], t(), R) for i in range(3)] for j in range(4)]
    V = [[edge(c[j][i], c[j + 1][i], t(), R) for i in range(4)] for j in range(3)]
    if R.random() < 0.15:
        H[1] = [edge(c[1][i], c[1][i + 1], 0, R) for i in range(3)]
    if R.random() < 0.15:
        for j in range(3):
            V[j][1] = edge(c[j][1], c[j + 1][1], 0, R)
    return {
        (i, j): np.array(H[j][i] + V[j][i + 1] + H[j + 1][i][::-1] + V[j][i][::-1])
        for i in range(3)
        for j in range(3)
    }


def pic(S, R):
    """Motiv: einfarbig, unscharf wie Himmel oder ein Bildausschnitt."""
    k = R.random()
    if k < 0.1:
        im = np.full((S, S, 3), [R.uniform(0, 255) for _ in range(3)], "f4")
    else:
        im = cv2.imread(R.choice(F))
        h, w = im.shape[:2]
        z = R.uniform(0.25, 1) * min(h, w)
        x = int(R.uniform(0, w - z))
        y = int(R.uniform(0, h - z))
        im = cv2.resize(im[y : y + int(z), x : x + int(z)], (S, S), interpolation=cv2.INTER_LINEAR).astype(
            "f4"
        )
        if k < 0.35:
            im = cv2.GaussianBlur(
                cv2.resize(im, (40, 40), interpolation=cv2.INTER_AREA), (0, 0), R.uniform(2, 14)
            )
            im = cv2.resize(im, (S, S), interpolation=cv2.INTER_CUBIC)
    return im


def collage(S, R):
    a = pic(S, R)
    if R.random() < 0.35:
        b = pic(S, R)
        p = int(S * R.uniform(0.3, 0.7))
        if R.random() < 0.5:
            a[:, p:] = b[:, p:]
        else:
            a[p:] = b[p:]
        a = turn(a, R.uniform(0, 360), R)
    return (a - 128) * R.uniform(0.7, 1.2) + 128 * R.uniform(0.75, 1.2)


def turn(a, deg, R):
    S = a.shape[0]
    return cv2.warpAffine(
        a, cv2.getRotationMatrix2D((S / 2, S / 2), deg, 1), (S, S), borderMode=cv2.BORDER_REFLECT_101
    )


def field(S, sx, sy, nr):
    a = nr.standard_normal((S, S)).astype("f4")
    a = cv2.GaussianBlur(a, (0, 0), sigmaX=max(sx, 0.3), sigmaY=max(sy, 0.3))
    return a / (a.std() + 1e-6)


WOOD = [
    (95, 150, 200),
    (70, 125, 185),
    (60, 100, 150),
    (40, 70, 110),
    (110, 160, 195),
    (140, 175, 205),
    (30, 50, 80),
    (85, 115, 140),
    (60, 120, 190),
    (45, 90, 160),
]


def table(S, R, nr):
    """Holz, einfarbiger Untergrund oder ein beliebiges Bild."""
    k = R.random()
    if k < 0.6:
        c = np.array(R.choice(WOOD), "f4") * R.uniform(0.7, 1.2) + nr.normal(0, 8, 3)
        g = field(S, R.uniform(15, 70), R.uniform(0.5, 4), nr) * R.uniform(1, 9) + field(
            S, R.uniform(20, 80), R.uniform(5, 25), nr
        ) * R.uniform(2, 14)
        if R.random() < 0.4:
            g += np.minimum(0, field(S, R.uniform(15, 60), R.uniform(0.5, 2), nr) + 1.6) * R.uniform(10, 45)
        if R.random() < 0.3:
            g += field(S, 3, 3, nr) * R.uniform(0, 3)
        im = c * (1 + (g / 130)[..., None] * np.array([1.15, 1, 0.9]))
        if R.random() < 0.35:
            for _ in range(R.randint(1, 2)):
                y = R.randint(0, S - 1)
                im[y:] *= R.uniform(0.85, 1.15)
                im[y : y + R.randint(1, 4)] *= R.uniform(0.3, 0.9)
        im = turn(im.astype("f4"), R.choice((0, 90, R.uniform(0, 360))), R)
    elif k < 0.85:
        c = np.array([R.uniform(5, 245) for _ in range(3)], "f4")
        if R.random() < 0.5:
            c = c.mean() + (c - c.mean()) * 0.25
        im = (
            np.repeat(c[None, None], S, 0).repeat(S, 1).astype("f4")
            + (
                field(S, *[R.uniform(0.5, 3)] * 2, nr) * R.uniform(0, 9)
                + field(S, 25, 25, nr) * R.uniform(0, 7)
            )[..., None]
        )
    else:
        im = pic(S, R) * R.uniform(0.5, 1)
    return im


LEER = 0.2  # Anteil der Bilder ohne Teil in der Mitte


def sample(seed):
    """Ein Ausschnitt mit einem Teil in der Mitte: Bild und Masken (dieses Teil, alle Teile)."""
    R = random.Random(seed)
    nr = np.random.default_rng(seed)
    S = N * 2
    side = S * (R.uniform(0.24, 0.68) if R.random() < 0.5 else R.uniform(0.34, 0.56))
    im = table(S, R, nr).astype("f4")
    yy, xx = np.mgrid[:S, :S].astype("f4") / S
    th = R.uniform(0, 6.28)
    L = np.array([np.cos(th), np.sin(th)])
    J = R.choice((0.08, 0.15, 0.28))
    pcs = []
    cx, cy = S / 2 + R.uniform(-1, 1) * J * side, S / 2 + R.uniform(-1, 1) * J * side
    a = R.uniform(0, 2 * np.pi)
    M = (
        np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        @ (np.eye(2) + nr.normal(0, 0.03, (2, 2)))
        * side
    )
    g = grid(R)
    m0 = R.random()
    main = collage(S, R)
    tc = im.mean((0, 1))
    if R.random() < 0.3:  # Teil des Motivs sieht aus wie der Tisch
        b = R.uniform(0, 6.28)
        p = (
            1
            / (
                1
                + np.exp(
                    -((xx - 0.5) * np.cos(b) + (yy - 0.5) * np.sin(b) + R.uniform(-0.12, 0.12))
                    * R.uniform(15, 200)
                )
            )[..., None]
        )
        main = (
            main * (1 - p)
            + (
                tc * R.uniform(0.6, 1.35)
                + nr.normal(0, 10, 3)
                + (main - main.mean((0, 1))) * R.uniform(0.05, 0.5)
            )
            * p
        )
    groups = []

    def add(poly, tex, own):
        pcs.append(((poly * 16).round().astype("i4"), tex, own))

    leer = R.random() < LEER
    if m0 < 0.15:  # zusammengesetzt
        for k, p in g.items():
            if k != (1, 1) and R.random() < 0.5:
                add(p @ M.T + [cx, cy], main if R.random() < 0.7 else collage(S, R), 0)
    if m0 > 0.4:
        for _ in range(R.randint(1, 9 if leer else 7)):
            b = R.uniform(0, 2 * np.pi)
            d = side * R.uniform(0.95, 2.4 if leer else 1.9)
            a2 = R.uniform(0, 6.28)
            M2 = np.array([[np.cos(a2), -np.sin(a2)], [np.sin(a2), np.cos(a2)]]) * side
            add(grid(R)[(1, 1)] @ M2.T + [cx + d * np.cos(b), cy + d * np.sin(b)], collage(S, R), 0)
    P = ((g[(1, 1)] @ M.T + [cx, cy]) * 16).round().astype("i4")
    rd = max(1, int(side * 0.012))
    el = cv2.getStructuringElement(2, (2 * rd + 1,) * 2)

    def msk(p):
        m = np.zeros((S, S), "u1")
        cv2.fillPoly(m, [p], 255, cv2.LINE_AA, 4)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, el)

    m = msk(P)
    if leer:
        m[:] = 0
    solid = m > 127
    allm = np.zeros((S, S), "u1")
    ms = []
    for p, t, _ in pcs:
        q = msk(p)
        q[cv2.dilate(m, el) > 127] = 0 if m0 >= 0.15 else 0
        if m0 < 0.15:
            q = msk(p)
            q[solid] = 0
        q[allm > 127] = 0
        ms.append((q, t))
        allm = np.maximum(allm, q)
    ms.append((m, main))
    allm = np.maximum(allm, m)
    # Schatten
    d = side * R.choice((R.uniform(0, 0.06), R.uniform(0, 0.14)))
    sh = cv2.warpAffine(allm, np.float32([[1, 0, L[0] * d], [0, 1, L[1] * d]]), (S, S))
    sh = cv2.GaussianBlur(sh, (0, 0), max(0.6, side * R.uniform(0.008, 0.05))).astype("f4") / 255
    amb = cv2.GaussianBlur(allm, (0, 0), max(0.6, side * 0.012)).astype("f4") / 255
    im *= (1 - sh * R.uniform(0, 0.85) * (1 if R.random() < 0.7 else 0))[..., None] * (
        1 - amb * R.uniform(0, 0.5)
    )[..., None]
    bs = max(0.6, side * R.uniform(0.008, 0.025))
    be = R.uniform(0, 2.2)
    for q, t in ms:
        f = cv2.GaussianBlur(q, (0, 0), bs).astype("f4") / 255
        gx = cv2.Sobel(f, 5, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(f, 5, 0, 1, ksize=3) / 8
        sl = (gx * L[0] + gy * L[1]) * bs * 2.5
        s = (
            t
            * np.clip(1 + be * sl, 0.3, 1.6)[..., None]
            * (1 - np.clip(R.uniform(0, 0.5) * (1 - f) * 2, 0, 0.7))[..., None]
        )
        w = (q.astype("f4") / 255)[..., None]
        im = im * (1 - w) + s * w
    # Licht
    if R.random() < 0.7:
        b = R.uniform(0, 6.28)
        im *= np.clip(1 + R.uniform(0, 0.7) * ((xx - 0.5) * np.cos(b) + (yy - 0.5) * np.sin(b)), 0.3, 1.6)[
            ..., None
        ]
    if R.random() < 0.2:
        im += (
            np.exp(-((xx - R.random()) ** 2 + (yy - R.random()) ** 2) / (2 * R.uniform(0.1, 0.35) ** 2))
            * R.uniform(10, 110)
        )[..., None]
    if R.random() < 0.15:
        b = R.uniform(0, 6.28)
        im *= (
            1
            - R.uniform(0.2, 0.6)
            / (
                1
                + np.exp(
                    -((xx - 0.5) * np.cos(b) + (yy - 0.5) * np.sin(b) - R.uniform(-0.4, 0.4))
                    * R.uniform(8, 50)
                )
            )
        )[..., None]
    im *= np.array([R.uniform(0.7, 1.15), R.uniform(0.9, 1.08), R.uniform(0.85, 1.2)], "f4") * R.uniform(
        0.55, 1.25
    )
    im = cv2.GaussianBlur(im.astype("f4"), (0, 0), R.uniform(0.5, 2.8))
    im = cv2.resize(im, (N, N), interpolation=cv2.INTER_AREA)
    im += nr.normal(0, R.uniform(0.3, 6), im.shape)
    im = np.clip(im, 0, 255).astype("u1")
    if R.random() < 0.6:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [1, R.randint(45, 95)])[1], 1)
    y = np.stack(
        [
            cv2.resize(m, (N, N), interpolation=cv2.INTER_AREA),
            cv2.resize(allm, (N, N), interpolation=cv2.INTER_AREA),
        ]
    )
    return im, y
