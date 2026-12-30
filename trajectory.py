"""Table of small-time information from untransformed element-coordinate projectors.

Use python3 -B trajectory.py. This script uses mpmath 1.3.0 with 90 digits.
"""

import csv
from pathlib import Path

import mpmath as mp

from coefficients import SIZES, rho, scales

mp.mp.dps = 90
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
NODES = [mp.mpf(i) / 10 for i in (-21, -10, -4, 2, 8, 19)]


def fig2(t):
    """Return x, y and first-element phase, with time measured in seconds."""
    a = (30 + 85 * t) / 100
    b = (375 - 65 * t) / 100

    def leg(i, j):
        v, w = a - mp.mpf(i) / 100, b - mp.mpf(j) / 100
        distance = mp.hypot(v, w)
        return mp.pi * v / distance, distance

    x, r = leg(185, -42)
    y, s = leg(-110, 25)
    return x, -y, -2 * mp.pi * (r + s) * 5800000000 / 299792458


def project(m, n, h, trajectory, nodes=NODES):
    """Use the original complex element coordinates, prior to the unitary transform."""
    d = m * n
    F, A, U = mp.zeros(d), mp.zeros(d), mp.zeros(2 * d)
    idx = [(j, l) for j in range(m) for l in range(n)]

    def real(z):
        return [mp.re(t) for t in z] + [mp.im(t) for t in z]

    for v in nodes:
        x, y, phi = trajectory(v * h)
        u = mp.matrix([mp.exp(1j * j * x) for j in range(m)]) / mp.sqrt(m)
        b = mp.matrix([mp.exp(-1j * l * y) for l in range(n)]) / mp.sqrt(n)
        L, R = mp.eye(m) - u * u.H, mp.eye(n) - b * b.H
        F += mp.matrix([[L[j, jj] * R[l, ll] for jj, ll in idx] for j, l in idx])
        z = mp.matrix([u[j] * b[l] for j, l in idx])
        phase = mp.exp(1j * phi)
        dx = mp.matrix([1j * j * phase * z[i] for i, (j, l) in enumerate(idx)])
        dy = mp.matrix([-1j * l * phase * z[i] for i, (j, l) in enumerate(idx)])
        # A is the minimum of the complex-normal block obtained by profiling
        # the complex span of the gain and the two derivative vectors.
        J = mp.matrix([list(col) for col in (z, dx, dy)]).T
        A += mp.eye(d) - J * (J.H * J) ** (-1) * J.H
        # U profiles the real span of the four actual nuisance derivatives.
        W = mp.matrix([real(col) for col in (z, 1j * z, dx, dy)]).T
        U += mp.eye(2 * d) - W * (W.T * W) ** (-1) * W.T
    spectra = mp.eigsy((U + U.T) / (2 * len(nodes)), eigvals_only=True)
    f, a = [mp.eighe((C + C.H) / (2 * len(nodes)), eigvals_only=True)[0] for C in (F, A)]
    assert 0 < f <= a + mp.mpf("1e-79") and a <= spectra[0] + mp.mpf("1e-79")
    return f, a, spectra[0], spectra[1]


def predictions(m, n, trajectory, nodes=NODES):
    """Powers and leading coefficients, using derivatives at time zero only."""

    def deriv(i, j):
        return mp.diff(lambda t: trajectory(t)[i], 0, j)

    a, b, phi1 = [deriv(i, 1) for i in range(3)]
    omega = phi1 + ((m - 1) * a - (n - 1) * b) / 2
    X, Y = (m * m - 1) * a * a / 12, (n * n - 1) * b * b / 12
    L, R = (m * m - 1) * (m * m - 4) * a**4 / 180, (n * n - 1) * (n * n - 4) * b**4 / 180
    r2 = rho(nodes, 2)
    ca = r2 * (X * Y + (L + R) / 4)
    cu = ca + r2 * omega**2 * (X + Y)
    assert a * b != 0
    diff = deriv(0, 2) / a - deriv(1, 2) / b
    if m == n == 2:
        assert omega != 0
        inv = (
            b * b
            - a * a
            + 3 * ((deriv(0, 2) / a) ** 2 - (deriv(1, 2) / b) ** 2)
            + 2 * (deriv(1, 3) / b - deriv(0, 3) / a)
        )
        c6 = rho(nodes, 3) * (a * b * inv) ** 2 / (576 * (a * a + b * b + diff * diff))
        return (6, 6, 4), (c6, c6, cu)
    kappa = diff / (2 * mp.sqrt(X + Y))
    mu = (L * Y + R * X) / (4 * (X + Y))
    gram = mp.matrix([[X * Y, kappa * X * Y], [kappa * X * Y, kappa**2 * X * Y + mu]])
    cf = r2 * mp.eigsy(gram, eigvals_only=True)[0]
    return (4, 4, 4), (cf, ca, cu)


def run():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    derivatives = [float(mp.diff(lambda t, i=i: fig2(t)[i], 0)) for i in range(3)]
    cases = [("fig2", m, n, fig2) for m, n in SIZES]
    with (OUT / "trajectory.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "case",
                "M",
                "N",
                "h",
                "free",
                "aligned",
                "ula",
                "ratio",
                "lambda2",
                "free_scaled",
                "aligned_scaled",
                "ula_scaled",
                "pred_F",
                "pred_A",
                "pred_U",
                "free_power",
                "aligned_power",
                "ula_power",
            ]
        )
        for label, m, n, trajectory in cases:
            powers, coeffs = predictions(m, n, trajectory)
            prev, last = None, None
            star = scales(m, n, *derivatives, NODES)["hstar"][0]
            grid = {mp.mpf(10) ** (-mp.mpf(j) / 4) for j in range(16, 33)}
            grid.update(mp.mpf(10) ** (-4 - mp.mpf(j) / 24) for j in range(1, 24))
            grid.update(mp.mpf(str(star)) * s for s in (mp.mpf(".98"), 1, mp.mpf("1.02")))
            for h in sorted(grid, reverse=True):
                f, a, u, second = project(m, n, h, trajectory)
                vals = f, a, u
                exps = (
                    [mp.log(x / y) / mp.log(prev / h) for x, y in zip(last, vals)] if last else []
                )
                prev, last = h, vals
                scaled = [v / h**p for v, p in zip(vals, powers)]
                data = [h, f, a, u, u / f, second, *scaled, *coeffs, *exps]
                writer.writerow(
                    [label, m, n]
                    + [mp.nstr(z, 18) for z in data]
                    + (["", "", ""] if not exps else [])
                )
            err = max(abs(v / c - 1) for v, c in zip(scaled, coeffs))
            assert err < mp.mpf("1e-6")
            assert max(abs(i - j) for i, j in zip(exps, powers)) < mp.mpf("1e-6")
            print(
                label,
                m,
                n,
                powers,
                "predicted coefficients",
                *(mp.nstr(z, 12) for z in coeffs),
                "max relative error at 1e-8",
                mp.nstr(err, 5),
                flush=True,
            )


if __name__ == "__main__":
    run()
