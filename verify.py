"""Recompute the claims in the letter from the saved runs, including a raw-coordinate check."""

import csv

import numpy as np

import windows
from finite import OUT


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def finite():
    s = read("swap")
    assert len(s) == 362
    assert all(abs(float(z["gain"])) < 1e-13 for z in s if z["location"] == "origin")
    assert s[181]["degrees"] == "90" and abs(float(s[181]["ula"]) - 0.0885) < 0.00005
    for i, target in [(0, 41.1345), (180, 34.2394), (181, 27.8792)]:
        assert round(float(s[i]["trace_free"]), 4) == 69.7436
        assert round(float(s[i]["trace_ula"]), 4) == target
    assert all(
        float(z["lower"]) - 1e-13 <= float(z["gain"]) <= float(z["upper"]) + 1e-13 for z in s
    )
    print("Figure 1 and the two phase bounds passed.")


def general_arrays():
    rows = read("arrays")
    assert len(rows) == len({(r["M"], r["N"], r["index"]) for r in rows}) == 2500
    summaries = read("array_summary")
    targets = [
        (0.046, 0.046, 0.196, 0),
        (0.077, 0.196, 0.327, 46),
        (0.136, 0.331, 0.432, 65),
        (0.188, 0.465, 0.536, 80),
        (0.265, 0.582, 0.628, 87),
    ]
    for r, goal in zip(summaries, targets, strict=True):
        subset = [z for z in rows if (z["M"], z["N"]) == (r["M"], r["N"])]
        assert len(subset) == 500
        for z in subset:
            assert float(z["error"]) < 5e-13
            assert (
                float(z["lower"]) - 1e-13 <= float(z["phase_gain"]) <= float(z["upper"]) + 1e-13
            )
            assert float(z["free"]) <= float(z["aligned"]) + 1e-13
        f, a, u = [np.array([float(z[k]) for z in subset]) for k in ("free", "aligned", "full")]
        values = [np.median(arr) for arr in (f, a, u, (a - f) / (u - f))]
        assert np.allclose(
            values,
            [float(r[k]) for k in ("free", "aligned", "full", "share50")],
            atol=1e-13,
            rtol=1e-13,
        )
        assert tuple(round(v, 3) for v in values[:3]) + (round(100 * values[3]),) == goal
    print("Table I passed. Maximum absolute spectral error", max(float(r["error"]) for r in rows))


def oracle_matrix(scene, model):
    # Independent reconstruction in physical coordinates, then transform to the basis
    # in which mc_errors.npz stores the fitted common channel.
    x = np.pi * np.array([0, -1, -1, 1, 1]) / 3
    y = np.pi * np.array([0, -1, 1, -1, 1]) / 3
    theta = np.zeros(5)
    if scene != "aligned":
        theta[0 if scene == "A" else 4] = np.pi / 2
    result = []

    def re(z):
        return np.r_[z.real, z.imag]

    for a, b, phi in zip(x, y, theta - (x - y) / 2):
        u = np.array([1, np.exp(1j * a)])
        v = np.array([1, np.exp(-1j * b)])
        signal = np.kron(u, v)
        dx = 1j * np.exp(1j * phi) * np.kron([0, u[1]], v)
        dy = -1j * np.exp(1j * phi) * np.kron(u, [0, v[1]])
        J = [signal, 1j * signal, dx, dy]
        if model == "F":
            J += [1j * dx, 1j * dy]
        B = np.linalg.qr(np.stack([re(z) for z in J], axis=1))[0]
        result.append(np.eye(8) - B @ B.T)
    U = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    K = np.kron(U, U.conj())
    V = np.block([[K.real, -K.imag], [K.imag, K.real]])
    return V @ np.array(result) @ V.T


def local_fits():
    rows = read("mc")
    assert len({(z["scene"], z["model"], z["db"]) for z in rows}) == len(rows) == 6
    table = {
        ("aligned", "F"): (4.92, 5.0, 17.50, 17.44),
        ("A", "F"): (4.92, 5.0, 17.50, 17.44),
        ("B", "F"): (4.92, 5.0, 17.50, 17.44),
        ("aligned", "U"): (4.93, 5.0, 10.24, 10.28),
        ("A", "U"): (4.94, 5.0, 8.52, 8.56),
        ("B", "U"): (2.81, 2.82, 6.96, 6.97),
    }
    with np.load(OUT / "mc_errors.npz", allow_pickle=False) as raw_errors:
        assert len(raw_errors.files) == 12
        for r in rows:
            key = "{db}_{scene}_{model}".format(**r)
            E = raw_errors[key]
            last = raw_errors[key + "_step"]
            assert E.shape == (20000, 4) and np.isfinite(E).all()
            assert last.shape == (20000,) and np.max(last) < 1e-10 and int(r["unconverged"]) == 0
            db = int(r["db"])
            assert db == 30
            sigma = 10 ** (-db / 20) / 2
            projectors = oracle_matrix(r["scene"], r["model"])
            info = projectors.sum(0)
            eig, V = np.linalg.eigh(info)
            v = V[:, 0] if r["model"] == "U" else np.eye(8)[0]
            assert np.linalg.norm(info @ v - eig[0] * v) < 1e-13
            X = np.column_stack([E.real, E.imag])
            q = X @ v
            ss = (q - np.mean(q)) ** 2 * (len(q) / (len(q) - 1))
            err = (np.abs(E) ** 2).sum(axis=1)
            crb = sigma**2 / 2 * np.linalg.inv(info)
            ref = dict(
                mse=np.mean(err),
                mse_se=err.std(ddof=1) / np.sqrt(len(q)),
                bias_norm=np.linalg.norm(X.mean(axis=0)),
                var_dir=q.var(ddof=1),
                var_se=ss.std(ddof=1) / np.sqrt(len(q)),
                bias_dir_abs=abs(q.mean()),
                crb_trace=crb.trace(),
                crb_dir=v @ crb @ v,
                sigma=sigma,
                worst_step=last.max(),
            )
            ref["mse_ratio"] = ref["mse"] / ref["crb_trace"]
            ref["var_ratio"] = ref["var_dir"] / ref["crb_dir"]
            for k, value in ref.items():
                np.testing.assert_allclose(
                    value, float(r[k]), rtol=5e-11, atol=1e-15, err_msg=key + k
                )
            assert ref["bias_norm"] ** 2 / ref["mse"] < 0.0002
            ratio = linear_check(772016, 4, projectors, sigma, v, r, ss)
            assert round(ratio, 3) == (0.991 if key == "30_B_U" else 0.980)
            line = tuple(
                round(ref[k] * 1e4, 2) for k in ("var_dir", "crb_dir", "mse", "crb_trace")
            )
            assert line == table[(r["scene"], r["model"])] and ref["var_se"] <= 5e-6
    shifts = [100 * float(r["paired_shift"]) for r in rows]
    assert (round(min(shifts), 2), round(max(shifts), 2)) == (0.25, 0.66)
    print("Table II, 2-by-2 array. All six fits and linear benchmarks passed.")


def linear_check(seed, d, P, sigma, v, r, ss):
    rng = np.random.default_rng(seed)
    z = sigma * rng.normal(size=(2, 20000, 5, d)) / np.sqrt(2)
    noise = np.concatenate(z, axis=-1)
    H = np.linalg.inv(P.sum(0)) @ np.einsum("tij,ntj->in", P, noise)
    q = v @ H
    lin = (q - q.mean()) ** 2 * len(q) / (len(q) - 1)
    crb = float(r["crb_dir"])
    values = (
        lin.mean() / crb,
        (ss - lin).mean() / crb,
        (ss - lin).std(ddof=1) / np.sqrt(len(q)) / crb,
    )
    np.testing.assert_allclose(
        values,
        [float(r[k]) for k in ("linear_ratio", "paired_shift", "paired_se")],
        rtol=1e-10,
        atol=5e-14,
    )
    return values[0]


def raw_information(m, n, x, y, phase):
    # Direct four-column real Jacobian. No pairing or ULA normal expansion.
    i, j = np.indices((m, n)).reshape(2, -1)
    G = np.exp(1j * (i * x[..., None] - j * y[..., None]))
    echo = np.exp(1j * phase[..., None]) * G
    J = np.stack([G, 1j * G, 1j * i * echo, -1j * j * echo], axis=-1)
    J = np.concatenate([J.real, J.imag], axis=-2)
    B = np.linalg.qr(J, mode="complete")[0][..., 4:]
    normal = B.swapaxes(-1, -2).reshape(len(x), -1, 2 * m * n)
    T = x.shape[1]
    minimum = np.linalg.svd(normal, compute_uv=False)[:, -1] ** 2 / T
    # Two real directions related by a global quarter-turn give a complex line.
    # Average information on that line is ||Z v||^2/(2T). Minimizing the
    # average over complex unit vectors recovers eta in the raw coordinates.
    Z = normal[:, :, : m * n] - 1j * normal[:, :, m * n :]
    _, sv, Vh = np.linalg.svd(Z, full_matrices=False)
    eta = sv[:, -1] ** 2 / (2 * T)
    pair = np.einsum("ijk,ik->ij", Z, Vh[:, -1].conj())
    rows = np.stack([pair.real, -pair.imag], axis=-1)
    cap = np.linalg.svd(rows, compute_uv=False)[:, -1] ** 2 / T
    return minimum, eta, cap


def spacing():
    paths = read("windows")
    summaries = read("spacing")
    assert len({(z["M"], z["N"], z["h"], z["index"]) for z in paths}) == len(paths) == 51000
    assert len(summaries) == len({(s["M"], s["N"], s["h"]) for s in summaries}) == 51
    p, v = windows.paths()
    groups = {}
    for row in paths:
        groups.setdefault((int(row["M"]), int(row["N"]), float(row["h"])), []).append(row)
    counts = {
        1e-6: [862, 963, 1000],
        1e-5: [461, 554, 612],
        0.0001: [155, 187, 219],
        0.02: [0, 0, 0],
    }
    screens = {
        0.02: [(258, 514, 750), (128, 350, 636), (68, 253, 568)],
        0.2: [(0, 6, 46), (0, 5, 29), (0, 2, 18)],
    }
    worst = 0
    baseline = {}
    for s in summaries:
        m, n, h = int(s["M"]), int(s["N"]), float(s["h"])
        k = windows.SIZES.index((m, n))
        group = groups[m, n, h]
        assert [int(r["index"]) for r in group] == list(range(931000, 932000))

        def values(key, group=group):
            return np.asarray([float(r[key]) for r in group])

        gu, pred, eta, cap = (values(key) for key in ("ula", "quartic", "geometry", "phase"))
        assert np.all(gu <= cap + 1e-13) and np.all(cap <= eta + 1e-13)
        x, y, phi, a, b, dp = windows.angles(p, v, h)
        ref, geom_raw, cap_raw = raw_information(m, n, x, y, phi)
        worst = max(worst, abs(gu / ref - 1).max())
        assert np.isclose(np.median(gu), float(s["median_ula"]), rtol=1e-13, atol=0)
        assert np.isclose(np.median(pred / gu), float(s["median_ratio"]), rtol=1e-13, atol=0)
        # Recalculate the U coefficient by moments on the actual element grid.
        i, j = np.indices((m, n)).reshape(2, -1)
        rate = (i - i.mean()) * a[:, None] - (j - j.mean()) * b[:, None]
        omega = dp + a * i.mean() - b * j.mean()
        grid = 2.8 * h**4 * ((rate**2).var(axis=1) / 4 + omega**2 * rate.var(axis=1))
        np.testing.assert_allclose(grid, pred, rtol=1e-11, atol=1e-65)
        good = abs(pred / gu - 1) <= 0.1
        assert np.array_equal(good, abs(grid / ref - 1) <= 0.1)
        assert int(s["accurate"]) == good.sum()
        if h in counts:
            assert good.sum() == counts[h][k]
        tau = 1 / 40000
        per = 1 / (2 * 5 * m * n * 1000)
        assert np.array_equal(gu < per, ref < per)
        assert per == float(s["entry_threshold"]) and int(s["exact_entry"]) == (ref < per).sum()
        if k == 0:
            baseline[h] = ref < tau
        delta = baseline[h].astype(int) - (ref < tau).astype(int)
        assert int(s["newly_rejected"]) == (delta < 0).sum()
        assert int(s["no_longer_excluded"]) == (delta > 0).sum()
        np.testing.assert_allclose(
            [delta.mean(), delta.std(ddof=1) / np.sqrt(1000)],
            [float(s[f]) for f in ("difference", "difference_se")],
            rtol=1e-12,
        )
        if h == 0.02:
            assert int(s["exact_entry"]) == [750, 568, 438][k]
            if k == 2:
                assert (
                    round(100 * delta.mean(), 1) == 18.2
                    and round(100 * float(s["difference_se"]), 1) == 1.2
                )
        assert float(s["threshold"]) == tau and np.array_equal(gu < tau, ref < tau)
        for saved, recomputed in [(eta, geom_raw), (cap, cap_raw)]:
            assert np.array_equal(saved < tau, recomputed < tau)
            np.testing.assert_allclose(saved, recomputed, rtol=1e-9, atol=1e-14)
        stats = tuple(int((z < tau).sum()) for z in (eta, cap, gu))
        assert stats == tuple(int(s[f]) for f in ("geometry", "phase", "exact"))
        if h in screens:
            assert stats == screens[h][k]
        if h == 0.02 and k == 0:
            assert round(tau / np.median(gu), 2) == 3.98
    assert worst < 1e-3
    print(
        f"All 51,000 windows agree on approximation accuracy and three screening decisions in raw coordinates. Max relative difference in gamma_U {worst:.4g}."
    )


def transitions():
    direct = read("trajectory")
    gaps = read("gap_grid")
    assert len(gaps) == 4004
    targets = [
        (2, 2, 12.10, 0.285),
        (3, 2, 17.88, 0.338),
        (3, 3, 24.68, 0.282),
        (4, 4, 35.22, 0.280),
    ]
    for row, (m, n, h0, g0) in zip(read("spectra"), targets, strict=True):

        def pick(r, m=m, n=n):
            return (int(r["M"]), int(r["N"])) == (m, n)

        assert pick(row)
        data = [r for r in direct if r["case"] == "fig2" and pick(r)]
        c2, cu, star, fast, upper = [
            float(row[z]) for z in ["c2", "cu", "hstar", "fast", "bound"]
        ]
        assert len(data) == 40
        assert float(data[-1]["h"]) == 1e-8
        for label in ("free", "aligned", "ula"):
            limit = float(data[-1]["pred_" + label[0].upper()])
            assert abs(float(data[-1][label + "_scaled"]) / limit - 1) < 3e-9
            expected = 6 if (m, n) == (2, 2) and label != "ula" else 4
            assert abs(float(data[-1][label + "_power"]) - expected) < 1e-6
        if m == n == 2:
            assert round(cu * 1e-16 / float(data[0]["ula"]), 1) == 68.2
        else:
            target = {(3, 2): 8.98, (3, 3): 2.41, (4, 4): 0.973}[(m, n)]
            assert abs(float(data[-1]["ratio"]) / 1e6 - target) < (0.0005 if m == 4 else 0.005)
        # Check c2 against the second eigenvalue of the raw 90-digit design.
        assert abs(float(data[-1]["lambda2"]) / 1e-16 / c2 - 1) < 5e-9
        assert abs(float(data[-1]["pred_U"]) / cu - 1) < 1e-12
        assert (
            abs(star / (c2 / cu) ** 0.5 - 1) < 1e-13
            and 0 < c2 < upper
            and abs(fast / star - 1) < 6e-5
        )
        assert round(star * 1e6, 2) == h0
        values = np.array([(float(r["h"]), float(r["relative_gap"])) for r in gaps if pick(r)])
        assert np.allclose(values[:, 0] / star, np.linspace(0.95, 1.05, 1001), rtol=1e-12)
        i = values[:, 1].argmin()
        assert i == 500
        np.testing.assert_allclose(
            values[i - 1 : i + 2, 1],
            [float(row[k]) for k in ["gap_left", "grid_gap", "gap_right"]],
            rtol=0,
            atol=1e-6,
        )
        assert round(100 * float(row["grid_gap"]), 3) == g0
        if m == n == 2:
            assert round((1e-4 / star) ** 2, 1) == 68.3
    # Recover the linear block from centered element functions, independently of
    # the compressed 5-by-3 matrix used in spectrum.py.
    _, _, _, a, b, dphi = windows.angles(*windows.paths(), 1e-5)
    starts = read("scales")
    stats = read("scale_summary")
    allpaths = read("windows")
    assert len(starts) == 3000 and len(stats) == 51
    for (m, n), fail, late in zip(windows.SIZES, [539, 446, 388], [16, 11, 11]):
        subset = [r for r in starts if (int(r["M"]), int(r["N"])) == (m, n)]
        assert [int(r["index"]) for r in subset] == list(
            range(windows.START, windows.START + windows.N)
        )
        i, j = np.indices((m, n)).reshape(2, -1)
        p = a[:, None] * (i - i.mean())
        d = b[:, None] * (j.mean() - j)
        w = dphi + a * i.mean() - b * j.mean()
        rate = p + d + w[:, None]
        basis = np.stack([np.ones_like(rate), p, d], axis=-1)
        basis /= np.linalg.norm(basis, axis=1, keepdims=True)
        out = rate[..., None] * basis
        out -= out.mean(axis=1, keepdims=True)
        c2 = 2 * np.linalg.svd(out, compute_uv=False)[:, -1] ** 2
        calc = lambda k, subset=subset: np.array([float(r[k]) for r in subset])
        np.testing.assert_allclose(c2, calc("c2"), rtol=2e-7, atol=0)
        np.testing.assert_allclose(w, calc("omega"), rtol=1e-11)
        scale = calc("hstar")
        np.testing.assert_allclose(scale, np.sqrt(calc("c2") / calc("cu")), rtol=1e-13, atol=0)
        sub = [r for r in allpaths if (int(r["M"]), int(r["N"])) == (m, n)]
        times = [s for s in stats if (int(s["M"]), int(s["N"])) == (m, n)]
        assert [float(s["h"]) for s in times] == list(windows.SPACINGS)
        for s in times:
            h = float(s["h"])
            g = [r for r in sub if float(r["h"]) == h]
            pred, truth = [np.array([float(r[z]) for r in g]) for z in ("quartic", "ula")]
            np.testing.assert_allclose(calc("cu") * h**4, pred, rtol=1e-12, atol=0)
            high = h > scale
            bad = abs(pred / truth - 1) > 0.1
            assert tuple(
                int(s[k])
                for k in ("above", "inaccurate", "both", "early_failure", "late_success")
            ) == (
                high.sum(),
                bad.sum(),
                (high & bad).sum(),
                (~high & bad).sum(),
                (high & ~bad).sum(),
            )
            if h == 1e-5:
                assert (
                    bad.sum() == fail and (~high & bad).sum() == 0 and (high & ~bad).sum() == late
                )
            if h == 0.005:
                k = windows.SIZES.index((m, n))
                assert (~high).sum() == [17, 22, 25][k] and (~high & bad).sum() == [12, 17, 19][k]
            if h == 0.02:
                assert (~high & bad).sum() == [4, 5, 7][windows.SIZES.index((m, n))]
    print("Trajectory limits, gaps and pathwise crossover counts passed.")


def geometry_fits():
    from geometry_mc import stats

    rng = np.random.default_rng(187120)
    noise = (rng.normal(size=(20000, 5, 6)) + 1j * rng.normal(size=(20000, 5, 6))) / np.sqrt(2)
    rows = read("geometry_mc")
    assert [r["model"] for r in rows] == ["F", "U"]
    with np.load(OUT / "geometry_errors.npz", allow_pickle=False) as f:
        for r, table in zip(rows, [(1.66, 1.67, 10.53, 10.49), (1.26, 1.25, 4.37, 4.37)]):
            name = r["model"]
            H = f[name]
            assert H.shape == (20000, 6) and np.isfinite(H).all()
            assert f[name + "_step"].max() == float(r["worst_step"]) < 1e-10
            vals = stats(name, H, noise)
            # Build normals directly from calibrated slopes or free factor complements.
            P = []
            for x, y in np.pi * np.array([[0, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]]) / 3:
                a, b = np.array([-1, 0, 1]), np.array([0.5, -0.5])
                u, v = np.exp(1j * x * a) / np.sqrt(3), np.exp(1j * y * b) / np.sqrt(2)
                if name == "F":
                    K = np.kron(
                        np.eye(3) - np.outer(u, u.conj()), np.eye(2) - np.outer(v, v.conj())
                    )
                    P.append(np.block([[K.real, -K.imag], [K.imag, K.real]]))
                else:
                    s = np.kron(u, v)
                    J = np.array([s, 1j * s, 1j * np.kron(u * a, v), 1j * np.kron(u, v * b)]).T
                    W = np.linalg.qr(np.vstack((J.real, J.imag)))[0]
                    P.append(np.eye(12) - W @ W.T)
            P = np.asarray(P)
            eig, U = np.linalg.eigh(P.sum(0))
            sub = U[:, eig < eig[0] + 1e-10]
            v = sub @ sub[:6].sum(0)
            v /= np.linalg.norm(v)
            q = np.column_stack((H.real, H.imag)) @ v
            ss = (q - q.mean()) ** 2 * len(q) / (len(q) - 1)
            np.testing.assert_allclose(
                [ss.mean(), 1 / (12000 * eig[0]), np.sum(1 / (12000 * eig))],
                [float(r[k]) for k in ("variance", "crb_dir", "crb_trace")],
                rtol=1e-12,
            )
            ratio = linear_check(187120, 6, P, 1 / np.sqrt(6000), v, r, ss)
            assert round(ratio, 3) == {"F": 0.997, "U": 1.004}[name]
            assert vals["bias_norm"] ** 2 / vals["mse"] < 0.0002
            for k, v in vals.items():
                np.testing.assert_allclose(v, float(r[k]), rtol=1e-10, atol=1e-16)
            assert (
                tuple(
                    round(float(vals[k]) * 1e4, 2)
                    for k in ("variance", "crb_dir", "mse", "crb_trace")
                )
                == table
            )
            assert vals["variance_se"] < 0.05e-4 and vals["mse_se"] < 0.08e-4
    # Compare models before rounding individual cells in Table II.
    free, calibrated = rows
    for metric, percent in (("variance", 24), ("crb_dir", 25)):
        reduction = 1 - float(calibrated[metric]) / float(free[metric])
        assert round(100 * reduction) == percent
    for r in read("mc"):
        assert int(r["db"]) == 30
        assert float(r["mse_se"]) < 0.08e-4
    summaries = read("array_summary")
    raw = read("arrays")
    for r, quantiles in zip([summaries[1], summaries[3]], [(25, 68), (66, 90)]):
        values = [float(a["share"]) for a in raw if a["M"] == r["M"] and a["N"] == r["N"]]
        assert tuple(np.round(np.quantile(values, [0.1, 0.9]) * 100)) == quantiles
    print("3 x 2 fits, Table II standard errors and Table I percentiles passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O for numerical checks.")
    finite()
    general_arrays()
    local_fits()
    spacing()
    geometry_fits()
    transitions()
    print("All numerical checks passed.")
