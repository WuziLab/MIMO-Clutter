"""Residual moments and the two calibrated small-time coefficients."""

import mpmath as mp
import numpy as np


def rho(nodes, j):
    V = mp.matrix([[q**k for k in range(j)] for q in nodes])
    z = mp.matrix([q**j for q in nodes])
    return mp.norm(z - V * mp.qr_solve(V, z)[0]) ** 2 / len(nodes)


SIZES = [(2, 2), (3, 2), (3, 3), (4, 4)]


def scales(m, n, a, b, dphi, q):
    """Smallest singular value on the three normalized linear inputs of (23)."""
    a, b, dphi = map(np.atleast_1d, (a, b, dphi))
    w = dphi + ((m - 1) * a - (n - 1) * b) / 2
    X, Y = (m * m - 1) * a * a / 12, (n * n - 1) * b * b / 12
    L = (m * m - 1) * (m * m - 4) * a**4 / 180
    R = (n * n - 1) * (n * n - 4) * b**4 / 180
    assert np.all((a * b != 0) & (w != 0))
    D, S = X + Y, 4 * X * Y + L + R
    # Orthonormal output coordinates p,d,pd,P2,Q2. Zero rows pad missing directions.
    B = np.zeros((len(w), 5, 3))
    B[:, 0, 0], B[:, 1, 0] = np.sqrt(X), np.sqrt(Y)
    B[:, 0, 1] = B[:, 1, 2] = w
    B[:, 2, 1], B[:, 2, 2] = np.sqrt(Y), np.sqrt(X)
    B[:, 3, 1], B[:, 4, 2] = np.sqrt(L / X), np.sqrt(R / Y)
    r1, r2 = (float(rho(q, j)) for j in (1, 2))
    c2 = r1 * np.linalg.svd(B, compute_uv=False)[:, -1] ** 2
    upper = r1 * S / (w * w + D)
    cu = r2 * (S / 4 + w * w * D)
    assert np.all(c2 <= upper * (1 + 1e-7))
    return dict(
        omega=w,
        c2=c2,
        bound=upper,
        cu=cu,
        hstar=np.sqrt(c2 / cu),
        fast=np.sqrt(r1 * S / (r2 * D)) / w**2,
    )
