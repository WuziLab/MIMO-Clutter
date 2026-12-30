"""Geometry-only local fit check on 3 x 2 at 30 dB. Same angles as Table II."""

import numpy as np

from finite import OUT, save
from local_mc import BATCH, CAP, TOL, N, X, Y

SEED = 187120
SIGMA = 1 / np.sqrt(6000.0)
XI = np.repeat([-1.0, 0.0, 1.0], 2)
ZE = np.tile([0.5, -0.5], 3)


def signal(x, y):
    return np.exp(1j * (x[..., None] * XI + y[..., None] * ZE)) / np.sqrt(6)


def real(u):
    return np.concatenate([u.real, u.imag], axis=-1)


def raw_fit(obs, model):
    h = np.zeros((len(obs), 6), complex)
    x, y = (np.broadcast_to(k, obs.shape[:2]) for k in (X, Y))
    for it in range(1, CAP + 1):
        rem = obs - h[:, None, :]
        if model == "F":
            # Each residual has two complex normal directions.
            u, _, vh = np.linalg.svd(rem.reshape(len(obs), 5, 3, 2), full_matrices=True)
            z = u[..., 1:].swapaxes(-1, -2)[..., None] * vh[:, :, None, 1, None, :]
            B = z.reshape(len(obs), 10, 6).conj()
            rhs = np.einsum("btfd,btd->btf", B.reshape(len(obs), 5, 2, 6), obs).reshape(
                len(obs), 10
            )
            Bt = B.swapaxes(1, 2).conj()
            new = np.linalg.solve(Bt @ B, (Bt @ rhs[..., None]))[..., 0]
            step = abs(new - h).max(1)
        else:
            s = signal(x, y)
            amp = np.sum(s.conj() * rem, axis=-1, keepdims=True)
            phase = amp / abs(amp)
            dx, dy = 1j * XI * s, 1j * ZE * s
            columns = np.stack(
                [real(s), real(1j * s), real(phase * dx) / np.sqrt(2 / 3), real(phase * dy) * 2],
                axis=-1,
            )
            P = np.eye(12) - columns @ columns.swapaxes(-1, -2)
            rhs = np.einsum("btfd,btd->bf", P, real(obs))
            coeff = np.linalg.solve(P.sum(1), rhs[..., None])[..., 0]
            new = coeff[:, :6] + 1j * coeff[:, 6:]
            normalized = (obs - new[:, None, :]) / amp
            ux = (dx.conj() * normalized).sum(-1).real * 1.5
            uy = (dy.conj() * normalized).sum(-1).real * 4
            x, y = x + ux, y + uy
            step = np.maximum.reduce([abs(new - h).max(1), abs(ux).max(1), abs(uy).max(1)])
        h = new
        if step.max() < TOL:
            break
    assert np.isfinite(h).all() and step.max() < TOL
    return h, step, it


def population(model, with_projectors=False):
    # Obtain a deterministic real direction by projection of the broadside vector.
    S = signal(X, Y)
    J = np.zeros((12, 12))
    normals = []
    for s in S:
        tangents = [s, 1j * s, 1j * XI * s, 1j * ZE * s]
        if model == "F":
            tangents += [XI * s, ZE * s, XI**2 * s, 1j * XI**2 * s]
        basis = np.linalg.qr(real(np.stack(tangents)).T)[0]
        normals.append(np.eye(12) - basis @ basis.T)
        J += normals[-1]
    eig, V = np.linalg.eigh(J)
    U = V[:, eig < eig[0] + 1e-10]
    w = U @ (U.T @ real(S[0]))
    assert np.linalg.norm(w) > 0.1
    assert abs(eig[0] / 5 - {"F": 0.1, "U": 2 / 15}[model]) < 1e-12
    if with_projectors:
        return eig, w / np.linalg.norm(w), np.array(normals)
    return eig, w / np.linalg.norm(w)


def stats(model, H, noise):
    eig, w, P = population(model, True)
    oracle = SIGMA * np.einsum("nti,ti->n", real(noise), P @ w) / eig[0]
    linear = (oracle - oracle.mean()) ** 2 * N / (N - 1)
    q = real(H) @ w
    variance = q.var(ddof=1)
    squared = (q - q.mean()) ** 2 * N / (N - 1)
    err = (abs(H) ** 2).sum(1)
    crb = SIGMA**2 / (2 * eig)
    return dict(
        linear_ratio=linear.mean() / crb[0],
        paired_shift=(variance - linear.mean()) / crb[0],
        paired_se=(squared - linear).std(ddof=1) / np.sqrt(N) / crb[0],
        bias_dir_abs=abs(q.mean()),
        bias_norm=np.linalg.norm(H.mean(0)),
        gamma=eig[0] / 5,
        variance=variance,
        variance_se=squared.std(ddof=1) / np.sqrt(N),
        crb_dir=crb[0],
        mse=err.mean(),
        mse_se=err.std(ddof=1) / np.sqrt(N),
        crb_trace=crb.sum(),
    )


def run():
    rng = np.random.default_rng(SEED)
    noise = (rng.normal(size=(N, 5, 6)) + 1j * rng.normal(size=(N, 5, 6))) / np.sqrt(2)
    obs = signal(X, Y) + SIGMA * noise
    rows, errors = [], {}
    for model in ("F", "U"):
        population(model)
        fits = [raw_fit(batch, model) for batch in np.split(obs, N // BATCH)]
        H = np.concatenate([r[0] for r in fits])
        step = np.concatenate([r[1] for r in fits])
        errors[model] = H
        errors[model + "_step"] = step
        row = dict(
            model=model,
            db=30,
            n=N,
            max_iter=max(r[2] for r in fits),
            worst_step=max(step),
            **stats(model, H, noise),
        )
        rows.append(row)
        print(row, flush=True)
    save("geometry_mc.csv", rows)
    np.savez_compressed(OUT / "geometry_errors.npz", **errors)


if __name__ == "__main__":
    run()
