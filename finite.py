"""Finite-window calculations. No fitted channels are used."""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
PI = np.pi


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def raw(x, y, phi):
    """Direct real Jacobian with first-element phase. Columns scaled without changing span."""
    t = len(x)
    u, v, s = np.exp(1j * np.array([x, -y, phi]))
    one, z = np.ones(t), np.zeros(t)
    target = np.stack([one, v, u, u * v], axis=1)
    jx = 1j * s[:, None] * np.stack([z, z, u, u * v], axis=1)
    jy = -1j * s[:, None] * np.stack([z, v, z, u * v], axis=1)
    J = np.stack([target, 1j * target, jx, jy], axis=2)
    Q = np.linalg.qr(np.concatenate([J.real, J.imag], axis=1), mode="complete")[0]
    L = Q[:, :, 4:].transpose(0, 2, 1).reshape(-1, 8)
    N = target[:, ::-1] * np.array([1, -1, -1, 1]) / 2

    def minimum(A):
        if A.shape[0] < A.shape[1]:
            return 0.0
        return float(np.linalg.svd(A, compute_uv=False)[-1] ** 2 / t)

    return minimum(N), minimum(L)


def basis(x, y):
    """Independent, centered, real description. Row-major order."""

    def pair(z):
        u = np.stack([np.cos(z / 2), np.sin(z / 2)], axis=1)
        return u, np.stack([-u[:, 1], u[:, 0]], axis=1)

    a, c = pair(x)
    b, d = pair(y)

    def prod(u, v):
        return (u[:, :, None] * v[:, None, :]).reshape(-1, 4)

    return prod(c, d), prod(c, b), prod(a, d)


def check(x, y, theta):
    """Check direct experiment against both the decomposition and the analytical bounds."""
    t = len(theta)
    gf, gu = raw(x, y, theta - (x - y) / 2)
    n, r, l = basis(x, y)
    z = np.zeros_like(n)

    def rows(m):
        return np.hstack([-np.sin(theta[:, None]) * m, np.cos(theta[:, None]) * m])

    L = np.vstack([np.hstack([n, z]), np.hstack([z, n]), rows(r), rows(l)])
    spectrum = np.linalg.svd(L, compute_uv=False) ** 2 / t
    _, s, vt = np.linalg.svd(n, full_matrices=False)
    err = max(abs(gu - spectrum[-1]), abs(gf - s[-1] ** 2 / t))
    gap = (s[-2] ** 2 - s[-1] ** 2) / t
    assert gap > 1e-13, "This routine checks a simple smallest eigenvalue."
    w = vt[-1]
    weights = (r @ w) ** 2 + (l @ w) ** 2
    delta = (weights.sum() - abs(weights @ np.exp(2j * theta))) / (2 * t)
    delta = max(0.0, delta)
    # Cancellation-free smaller root.
    lower = 2 * gap * delta / (1 + gap + np.sqrt((1 + gap) ** 2 - 4 * gap * delta))
    assert err < 1e-13 and lower - 1e-13 <= gu - gf <= delta + 1e-13
    return dict(
        free=gf,
        ula=gu,
        gain=gu - gf,
        lower=lower,
        upper=delta,
        gap=gap,
        error=err,
        trace_free=2 * t * np.sum(s ** (-2.0)),
        trace_ula=np.sum(1 / spectrum),
    )


def phase_swap():
    x = PI * np.array([0, -1, -1, 1, 1]) / 3
    y = PI * np.array([0, -1, 1, -1, 1]) / 3
    rows = []
    for j in range(181):
        psi = PI * j / 180
        for pos in (0, 4):
            theta = np.zeros(5)
            theta[pos] = psi
            d = check(x, y, theta)
            assert abs(d["gap"] - 0.1) < 1e-13 and abs(d["free"] - 0.05) < 1e-13
            if pos == 0:
                assert abs(d["gain"]) < 1e-13
            else:
                assert abs(d["upper"] - 3 * (4 - abs(3 + np.exp(2j * psi))) / 80) < 1e-13
            rows.append(dict(degrees=j, location=("origin" if not pos else "corner"), **d))
    save("swap.csv", rows)
    print("90-degree contrast:", rows[180:182])


if __name__ == "__main__":
    phase_swap()
