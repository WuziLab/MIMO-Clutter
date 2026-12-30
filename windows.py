"""Finite-window checks using the same 1,000 simulated tracks at every spacing and size."""

import numpy as np

from finite import save

SEED = 7122026
START = 931000
N = 1000
SIZES = ((2, 2), (3, 2), (3, 3))
SPACINGS = tuple(
    v / 1e6
    for v in [
        1,
        2,
        5,
        10,
        20,
        50,
        100,
        200,
        500,
        1000,
        2000,
        5000,
        10000,
        20000,
        50000,
        100000,
        200000,
    ]
)
Q = np.arange(5)
FREQ = 5.8e9
C0 = 299792458


def paths():
    states = []
    for i in range(START, START + N):
        g = np.random.default_rng(np.random.SeedSequence([SEED, i]))
        x, y = g.uniform(-2, 2), g.uniform(2.5, 5.5)
        speed, angle = g.uniform(0.5, 2), g.uniform(0, 2 * np.pi)
        states.append((x, y, speed * np.cos(angle), speed * np.sin(angle)))
    data = np.array(states)
    return data[:, :2], data[:, 2:]


def angles(p, v, h):
    pos = p[:, None, :] + (h * Q)[None, :, None] * v[:, None, :]

    def leg(first):
        w = pos - np.array([first, 0])
        dist = np.linalg.norm(w, axis=-1)
        u = w[:, :, 0] / dist
        dr = (w[:, 0] * v).sum(-1) / dist[:, 0]
        du = (v[:, 0] - u[:, 0] * dr) / dist[:, 0]
        return dist, np.pi * u, dr, np.pi * du

    R, x, dR, a = leg(1.5)
    S, z, dS, dz = leg(-1.5)
    slope = -2 * np.pi * FREQ / C0
    return x, -z, slope * (R + S), a, -dz, slope * (dR + dS)


def lead(m, n, a, b, dphi):
    X = (m * m - 1) * a * a / 12
    Y = (n * n - 1) * b * b / 12
    L = (m * m - 1) * (m * m - 4) * a**4 / 180
    R = (n * n - 1) * (n * n - 4) * b**4 / 180
    omega = dphi + ((m - 1) * a - (n - 1) * b) / 2
    assert np.all(a * b != 0) and np.all(omega != 0)
    # Residual of q^2 against 1 and q, averaged over q=0,...,4.
    return 2.8 * (X * Y + (L + R) / 4 + omega**2 * (X + Y))


def pair(m, x):
    freq = np.arange(m) - (m - 1) / 2
    t = freq[freq > 0]
    u = x[..., None] * t
    c, s = np.cos(u), np.sin(u)
    r = [c, s]
    d = [-s * t, c * t]
    if m % 2:
        r.append(np.full_like(x[..., None], 1 / np.sqrt(2)))
        d.append(np.zeros_like(x[..., None]))
    return np.concatenate(r, -1) * np.sqrt(2 / m), np.concatenate(d, -1) / np.sqrt((t * t).sum())


def tensor(u, v):
    return (u[..., None] * v[..., None, :]).reshape(*u.shape[:2], -1)


def evaluate(m, n, x, y, phase):
    # Translate all three origins. Form rectangular designs to avoid cancellation
    # in an eigenvalue of a nearly singular normal matrix.
    def shift(X):
        return X - X[:, 0:1]

    a, ax = pair(m, shift(x))
    b, by = pair(n, shift(y))
    s, r, ell = tensor(a, b), tensor(ax, b), tensor(a, by)
    d = m * n
    size, T = x.shape
    basis = np.stack((s, r, ell), axis=-1)
    normal = np.linalg.qr(basis, mode="complete")[0][..., 3:].swapaxes(-1, -2)
    C = normal.reshape(size, -1, d)
    B = np.stack((r, ell), axis=2)
    theta = shift(phase) + ((m - 1) * shift(x) - (n - 1) * shift(y)) / 2
    phi = theta[:, :, None, None]
    K = np.concatenate([-np.sin(phi) * B, np.cos(phi) * B], axis=-1).reshape(size, -1, 2 * d)
    zeros = np.zeros_like(C)
    U = np.concatenate(
        [np.concatenate([C, zeros], axis=-1), np.concatenate([zeros, C], axis=-1), K], axis=1
    )
    gu = np.linalg.svd(U, compute_uv=False)[:, -1] ** 2 / T
    S = np.concatenate([C, B.reshape(size, -1, d) / np.sqrt(2)], axis=1)
    _, z, V = np.linalg.svd(S, full_matrices=False)
    eta = z[:, -1] ** 2 / T
    v = V[:, -1]
    # The 2D compression remains stable for directions nearly parallel to a tangent.
    aux = np.einsum("btd,bd->bt", C, v)
    weights = np.linalg.norm(np.einsum("btjd,bd->btj", B, v), axis=-1)
    scaled = np.stack((-np.sin(theta) * weights, np.cos(theta) * weights), axis=-1)
    phase_cap = ((aux**2).sum(1) + np.linalg.svd(scaled, compute_uv=False)[:, -1] ** 2) / T
    cap_formula = eta - 0.5 * np.abs(np.mean(weights**2 * np.exp(2j * theta), axis=1))
    assert np.max(abs(phase_cap - cap_formula)) < 1e-13
    assert np.all((gu > 0) & (gu <= phase_cap + 1e-13) & (phase_cap <= eta + 1e-13))
    return gu, eta, phase_cap


def run():
    p, v = paths()
    rows, stats = [], []
    ref = {}
    threshold = (1 / 4000) / (2 * len(Q))
    for m, n in SIZES:
        entry_threshold = 1 / (1000 * m * n * 2 * len(Q))
        for h in SPACINGS:
            x, y, phase, a, b, dp = angles(p, v, h)
            pred = lead(m, n, a, b, dp) * h**4
            gu, eta, phase_cap = evaluate(m, n, x, y, phase)
            for i in range(N):
                rows.append(
                    dict(
                        M=m,
                        N=n,
                        index=START + i,
                        h=h,
                        ula=gu[i],
                        quartic=pred[i],
                        geometry=eta[i],
                        phase=phase_cap[i],
                    )
                )
            reject = gu < threshold
            if (m, n) == SIZES[0]:
                ref[h] = reject
            delta = ref[h].astype(int) - reject.astype(int)
            summary = dict(
                M=m,
                N=n,
                h=h,
                count=N,
                accurate=int((abs(pred / gu - 1) <= 0.1).sum()),
                median_ula=np.median(gu),
                median_ratio=np.median(pred / gu),
                threshold=threshold,
                geometry=int((eta < threshold).sum()),
                phase=int((phase_cap < threshold).sum()),
                exact=int(reject.sum()),
                entry_threshold=entry_threshold,
                exact_entry=int((gu < entry_threshold).sum()),
                difference=delta.mean(),
                difference_se=delta.std(ddof=1) / np.sqrt(N),
                newly_rejected=int((delta < 0).sum()),
                no_longer_excluded=int((delta > 0).sum()),
            )
            stats.append(summary)
            print(summary, flush=True)
    save("windows.csv", rows)
    save("spacing.csv", stats)


if __name__ == "__main__":
    run()
