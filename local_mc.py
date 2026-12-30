"""Local nonlinear likelihood fits for Fig. 1. No blind initialization is implied."""

import numpy as np

from finite import OUT, basis, save

N, BATCH, SEED = 20000, 500, 772016
LEVELS = (30,)
CASES = (("aligned", None), ("A", 0), ("B", 4))
X = np.pi * np.array([0, -1, -1, 1, 1]) / 3
Y = np.pi * np.array([0, -1, 1, -1, 1]) / 3
CAP, TOL = 60, 1e-10


def unit(x):
    return np.stack([np.cos(x / 2), np.sin(x / 2)], axis=-1)


def steer(x, y):
    return (unit(x)[..., :, None] * unit(y)[..., None, :]).reshape(x.shape + (4,))


def dot(z, h):
    return np.sum(z * h, axis=-1)


def gram_fit(L, m):
    LT = L.transpose(0, 2, 1).conj()
    return np.linalg.solve(LT @ L, LT @ m[:, :, None])[:, :, 0]


def local_U(obs):
    """Update all real angles and the complex background. Profile out complex gains."""
    H = np.zeros((len(obs), 4), complex)
    x, y = (np.broadcast_to(z, obs.shape[:2]) for z in (X, Y))
    for step in range(1, CAP + 1):
        s = steer(x, y)
        r = steer(x + np.pi, y)
        l = steer(x, y + np.pi)
        n = steer(x + np.pi, y + np.pi)
        z = np.zeros_like(n)
        alpha = dot(s, obs - H[:, None, :])
        phase = alpha / np.abs(alpha)

        def row(v, phase=phase):
            return np.concatenate(
                [-v * phase.imag[:, :, None], v * phase.real[:, :, None]], axis=-1
            )

        L = np.concatenate(
            [np.concatenate([n, z], axis=2), np.concatenate([z, n], axis=2), row(r), row(l)],
            axis=1,
        )
        nr = dot(n, obs)
        m = np.concatenate(
            [
                nr.real,
                nr.imag,
                (dot(r, obs) * phase.conj()).imag,
                (dot(l, obs) * phase.conj()).imag,
            ],
            axis=1,
        )
        h = gram_fit(L, m)
        new = h[:, :4] + 1j * h[:, 4:]
        dx = 2 * (dot(r, obs - new[:, None, :]) / alpha).real
        dy = 2 * (dot(l, obs - new[:, None, :]) / alpha).real
        last = np.maximum.reduce([abs(new - H).max(1), abs(dx).max(1), abs(dy).max(1)])
        H, x, y = new, x + dx, y + dy
        if max(last) < TOL:
            break
    return H, last, step


def local_F(obs):
    """Profile out each complex rank-one matrix by SVD and use its complex normal."""
    H = np.zeros((len(obs), 4), complex)
    for step in range(1, CAP + 1):
        W = (obs - H[:, None, :]).reshape(-1, 5, 2, 2)
        u, _, vh = np.linalg.svd(W)
        normal = (u[:, :, :, 1, None] * vh[:, :, None, 1, :]).reshape(-1, 5, 4).conj()
        new = gram_fit(normal, dot(normal, obs))
        last = abs(new - H).max(1)
        H = new
        if max(last) < TOL:
            break
    return H, last, step


def metrics(E, theta, model, sigma, noise):
    """Worst-direction projection chosen before any noise draw, and total MSE."""
    n, r, l = basis(X, Y)
    z = np.zeros_like(n)

    def row(v):
        return np.hstack([-v * np.sin(theta[:, None]), v * np.cos(theta[:, None])])

    L = np.vstack(
        [np.hstack([n, z]), np.hstack([z, n])] + ([] if model == "F" else [row(r), row(l)])
    )
    eig, V = np.linalg.eigh(L.T @ L)
    theo = 0.5 * sigma**2 / eig
    w = np.eye(8)[0] if model == "F" else V[:, 0]
    assert abs(np.linalg.norm(L @ w) ** 2 - eig[0]) < 1e-12
    # Tangent least squares projected on w using the very same standardized noise.
    e = np.concatenate((noise.real, noise.imag), axis=-1)
    rows = L.reshape(-1, len(theta), 8)
    normal_w = np.einsum("bti,btk,k->ti", rows, rows, w)
    oracle = np.einsum("nti,ti->n", e, normal_w) * sigma / eig[0]
    A = np.hstack([E.real, E.imag])
    assert len(A) == N and np.isfinite(A).all()
    q = A @ w
    p = ((q - q.mean()) ** 2) * N / (N - 1)
    mse = (A * A).sum(1)

    def se(s):
        return s.std(ddof=1) / np.sqrt(N)

    linear = (oracle - oracle.mean()) ** 2 * N / (N - 1)
    return dict(
        linear_ratio=linear.mean() / theo[0],
        paired_shift=(p - linear).mean() / theo[0],
        paired_se=se(p - linear) / theo[0],
        crb_trace=theo.sum(),
        mse=mse.mean(),
        mse_se=se(mse),
        mse_ratio=mse.mean() / theo.sum(),
        bias_norm=np.linalg.norm(A.mean(0)),
        crb_dir=theo[0],
        var_dir=p.mean(),
        var_se=se(p),
        var_ratio=p.mean() / theo[0],
        bias_dir_abs=abs(q.mean()),
    )


def run():
    rng = np.random.default_rng(SEED)
    std = (rng.normal(size=(N, 5, 4)) + 1j * rng.normal(size=(N, 5, 4))) / np.sqrt(2)
    rows = []
    errors = {}
    for db in LEVELS:
        # |alpha|=1, so mean target energy per complex matrix entry is 1/4.
        sigma = 0.5 * 10 ** (-db / 20)
        for name, pos in CASES:
            theta = np.zeros(5)
            if pos is not None:
                theta[pos] = np.pi / 2
            obs = steer(X, Y) * np.exp(1j * theta[:, None]) + sigma * std
            for model, est in (("F", local_F), ("U", local_U)):
                fits = [est(y) for y in np.split(obs, N // BATCH)]
                H = np.concatenate([f[0] for f in fits])
                last = np.concatenate([f[1] for f in fits])
                key = f"{db}_{name}_{model}"
                assert np.all(last < TOL)
                errors[key] = H  # H0 is zero.
                errors[key + "_step"] = last
                row = dict(
                    db=db,
                    scene=name,
                    model=model,
                    n=N,
                    sigma=sigma,
                    max_iter=max(f[2] for f in fits),
                    worst_step=max(last),
                    unconverged=int((last >= TOL).sum()),
                    **metrics(H, theta, model, sigma, std),
                )
                print(
                    key,
                    row["max_iter"],
                    row["unconverged"],
                    row["mse_ratio"],
                    row["var_ratio"],
                    row["bias_norm"],
                    flush=True,
                )
                rows.append(row)
    np.savez_compressed(OUT / "mc_errors.npz", **errors)
    save("mc.csv", rows)


if __name__ == "__main__":
    run()
