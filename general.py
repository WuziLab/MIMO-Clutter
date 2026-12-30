"""Independent complex-coordinate and centered real-coordinate designs for arbitrary ULAs."""

import numpy as np

from finite import save

SIZES = ((2, 2), (3, 2), (3, 3), (4, 4), (5, 6))
SEED = 7126
NREP, T = 500, 6


def col(u):
    return np.r_[u.real, u.imag]


def vector(m, x):
    # Original complex steering. Centered unitary coordinates pair +/- locations.
    j = np.arange(m)
    u = np.exp(1j * x * j) / np.sqrt(m)
    w = j - (m - 1) / 2
    w = w[w > 0]
    a = np.sqrt(2 / m) * np.r_[np.cos(x * w), np.sin(x * w), [1 / np.sqrt(2)] if m % 2 else []]
    z = np.r_[-w * np.sin(x * w), w * np.cos(x * w), [0] if m % 2 else []]
    return u, 1j * j * u, a, z / np.linalg.norm(z)


def outer(z):
    return np.outer(z, z)


def sample(m, n, angles):
    t, D = len(angles), m * n
    I, J = np.eye(m), np.eye(n)
    F = np.zeros((D, D))
    G = F.copy()
    Fdirect = np.zeros_like(F, dtype=complex)
    Q = np.zeros((2 * D, 2 * D))
    K, A = Q.copy(), Q.copy()
    B, phase = [], []
    for x, y, phi in angles:
        u, du, a, r = vector(m, x)
        v, dv, b, l = vector(n, y)
        signal = np.kron(u, v.conj())
        # Tangents to complex rank one. Keep n-1 columns in the second block
        # (the omitted coordinate of v is nonzero).
        tangent = np.hstack([np.kron(I, v.conj()[:, None]), np.kron(u[:, None], J[:, :-1])])
        V = np.linalg.qr(tangent)[0]
        Fdirect += (np.eye(D) - V @ V.conj().T) / t
        shift = ((m - 1) * x - (n - 1) * y) / 2
        for out, angle in [(Q, phi), (A, -shift)]:
            gain = np.exp(1j * angle)
            jac = np.array(
                [
                    col(signal),
                    col(1j * signal),
                    col(gain * np.kron(du, v.conj())),
                    col(gain * np.kron(u, dv.conj())),
                ]
            ).T
            V = np.linalg.qr(jac)[0]
            out += (np.eye(2 * D) - V @ V.T) / t
        theta = phi + shift
        phase.append(theta)
        P, R, S, L = map(outer, (a, r, b, l))
        F += np.kron(I - P, J - S) / t
        G += (np.kron(I - P - R, S) + np.kron(P, J - S - L)) / t
        B.append(np.kron(R, S) + np.kron(P, L))
        K += np.kron(outer([-np.sin(theta), np.cos(theta)]), B[-1]) / t
    C = F + G
    direct = np.linalg.eigvalsh(Q)
    aligned = np.linalg.eigvalsh(A)
    free = np.linalg.eigvalsh(Fdirect)
    c, V = np.linalg.eigh(C)
    gap = c[1] - c[0]
    real = np.linalg.eigvalsh(np.kron(np.eye(2), C) + K)
    agree = np.linalg.eigvalsh(C + np.mean(B, axis=0))
    err = max(
        np.max(abs(direct - real)),
        np.max(abs(aligned - np.sort(np.r_[c, agree]))),
        np.max(abs(free - np.linalg.eigvalsh(F))),
    )
    assert err < 5e-13 and gap > 1e-12
    g0, ga, gu = free[0], aligned[0], direct[0]
    w = V[:, 0]
    weights = np.array([np.linalg.norm(P @ w) ** 2 for P in B])
    d = (weights.sum() - abs(weights @ np.exp(2j * np.array(phase)))) / (2 * t)
    lower = 2 * gap * d / (1 + gap + np.sqrt((1 + gap) ** 2 - 4 * gap * d))
    assert ga >= g0 - 1e-13 and lower - 1e-13 <= gu - ga <= d + 1e-13 and gu - g0 > 1e-13
    return dict(
        free=g0,
        aligned=ga,
        full=gu,
        gap=gap,
        lower=lower,
        upper=d,
        phase_gain=gu - ga,
        share=(ga - g0) / (gu - g0),
        error=err,
    )


def run():
    rng = np.random.default_rng(SEED)
    rows, summary = [], []
    for m, n in SIZES:
        group = []
        for idx in range(NREP):
            pars = rng.uniform(-np.pi, np.pi, (T, 3))
            row = dict(M=m, N=n, index=idx, **sample(m, n, pars))
            rows.append(row)
            group.append(row)
        med = lambda k, group=group: np.median([r[k] for r in group])
        lo, mid, hi = np.quantile([r["share"] for r in group], [0.1, 0.5, 0.9])
        r = dict(
            M=m,
            N=n,
            n=NREP,
            free=med("free"),
            aligned=med("aligned"),
            full=med("full"),
            share10=lo,
            share50=mid,
            share90=hi,
            max_error=max(r["error"] for r in group),
        )
        summary.append(r)
        print(r, flush=True)
    save("arrays.csv", rows)
    save("array_summary.csv", summary)


if __name__ == "__main__":
    run()
