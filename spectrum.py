"""Compare the leading-term match with sampled gaps and approximation errors."""

import csv

import mpmath as mp
import numpy as np

import trajectory as tr
import windows
from coefficients import SIZES, scales
from finite import OUT, save


def gap_scan(m, n, hs):
    """Rectangular SVD on a grid. No assumption of an eigenvalue crossing."""
    t = hs[:, None] * np.array(tr.NODES, dtype=float)[None, :]
    x0, y0 = 0.3 + 0.85 * t, 3.75 - 0.65 * t
    dr = np.hypot(x0 - 1.85, y0 + 0.42)
    dt = np.hypot(x0 + 1.1, y0 - 0.25)
    x = np.pi * (x0 - 1.85) / dr
    y = -np.pi * (x0 + 1.1) / dt
    phase = -2 * np.pi * 5.8e9 * (dr + dt) / 299792458

    def shift(z):
        return z - z[:, :1]

    a, ax = windows.pair(m, shift(x))
    b, by = windows.pair(n, shift(y))
    s, r, l = (windows.tensor(u, v) for u, v in ((a, b), (ax, b), (a, by)))
    Q = np.linalg.qr(np.stack((s, r, l), axis=-1), mode="complete")[0]
    C = Q[..., 3:].swapaxes(-1, -2).reshape(len(hs), -1, m * n)
    Z = np.zeros_like(C)
    T = np.stack((r, l), axis=2)
    theta = (shift(phase) + ((m - 1) * shift(x) - (n - 1) * shift(y)) / 2)[:, :, None, None]
    R = np.concatenate((-np.sin(theta) * T, np.cos(theta) * T), axis=-1).reshape(
        len(hs), -1, 2 * m * n
    )
    sv = np.linalg.svd(
        np.concatenate((np.concatenate((C, Z), 2), np.concatenate((Z, C), 2), R), 1),
        compute_uv=False,
    )
    return (sv[:, -2] / sv[:, -1]) ** 2 - 1


def figure2():
    a, b, dphi = [float(mp.diff(lambda t, i=i: tr.fig2(t)[i], 0)) for i in range(3)]
    results, grid = [], []
    for m, n in SIZES:
        info = {k: v[0] for k, v in scales(m, n, a, b, dphi, tr.NODES).items()}
        h = info["hstar"]
        hs = h * np.linspace(0.95, 1.05, 1001)
        rel = gap_scan(m, n, hs)
        i = rel.argmin()
        assert 0 < i < len(hs) - 1
        grid.extend(dict(M=m, N=n, h=s, relative_gap=g) for s, g in zip(hs, rel))

        # Confirm the grid minimum and both adjacent gaps using raw 90-digit projectors.
        def high_gap(step, m=m, n=n):
            _, _, one, two = tr.project(m, n, mp.mpf(str(step)), tr.fig2)
            return float(two / one - 1)

        before, g, after = [high_gap(s) for s in hs[i - 1 : i + 2]]
        assert 0 < g < min(before, after) and abs(g - rel[i]) < 1e-6
        row = dict(
            M=m,
            N=n,
            **info,
            grid_h=hs[i],
            grid_gap=g,
            gap_left=before,
            gap_right=after,
            gap_at_star=high_gap(h),
        )
        results.append(row)
        print(
            m,
            n,
            "h* in us",
            h * 1e6,
            "fast limit",
            info["fast"] * 1e6,
            "grid minimum in us",
            hs[i] * 1e6,
            "gap (%)",
            g * 100,
            flush=True,
        )
    save("spectra.csv", results)
    save("gap_grid.csv", grid)


def figure3():
    _, _, _, a, b, dphi = windows.angles(*windows.paths(), 1e-5)
    with (OUT / "windows.csv").open() as f:
        data = list(csv.DictReader(f))
    stats, paths = [], []
    for m, n in windows.SIZES:
        info = scales(m, n, a, b, dphi, list(range(5)))
        scale = info["hstar"]
        for i in range(len(a)):
            paths.append(
                dict(M=m, N=n, index=windows.START + i, **{k: v[i] for k, v in info.items()})
            )
        for step in windows.SPACINGS:
            group = [
                r for r in data if int(r["M"]) == m and int(r["N"]) == n and float(r["h"]) == step
            ]
            assert [int(r["index"]) for r in group] == list(
                range(windows.START, windows.START + windows.N)
            )
            error = np.array([abs(float(r["quartic"]) / float(r["ula"]) - 1) for r in group])
            late, bad = step > scale, error > 0.1
            stats.append(
                dict(
                    M=m,
                    N=n,
                    h=step,
                    n=len(scale),
                    median_hstar=np.median(scale),
                    above=late.sum(),
                    inaccurate=bad.sum(),
                    both=(bad & late).sum(),
                    early_failure=(bad & ~late).sum(),
                    late_success=(~bad & late).sum(),
                )
            )
            if step == 1e-5:
                print(m, n, "10 us", stats[-1], flush=True)
    save("scales.csv", paths)
    save("scale_summary.csv", stats)


if __name__ == "__main__":
    figure2()
    figure3()
