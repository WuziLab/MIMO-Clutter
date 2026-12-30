"""Draw the three vector figures from the numerical tables."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.5,
        "axes.labelpad": 1.6,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "grid.color": "#dcdee3",
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.7,
        "legend.frameon": False,
        "legend.handletextpad": 0.35,
        "legend.borderpad": 0,
        "legend.columnspacing": 1.3,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0,
    }
)
C = ["#11649c", "#bf4c13", "#00765f", "#704796"]
MARKS = ["o", "s", "^"]
DASH = (0, (3, 2))
WIDTH = 1.1
DIAMOND = 2.25


def read(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)


def swap():
    rows = read("swap")[1::2]
    fig = plt.figure(figsize=(3.50, 1.43))
    a, b = fig.add_axes([0.132, 0.246, 0.299, 0.685]), fig.add_axes([0.604, 0.246, 0.365, 0.685])
    a.grid()
    b.grid()
    a.set(xlim=(-1.34, 1.34), ylim=(-1.34, 1.34))
    for ticks in (a.set_xticks, a.set_yticks):
        ticks([-1, 0, 1], [r"$-\pi/3$", "0", r"$\pi/3$"])
    a.set_xlabel(r"(a) Spatial phase $x$ (rad)")
    a.set_ylabel(r"Spatial phase $y$ (rad)")
    a.scatter([-1, -1, 1], [-1, 1, -1], facecolor="white", edgecolor="#30363a", s=15, lw=0.85)
    for x, label, color, dy in [(0, "Origin", C[1], 7), (1, "Corner", C[0], 0)]:
        a.scatter([x], [x], s=19, marker="s" if not x else "o", color=color)
        a.annotate(
            label,
            (x, x),
            ((-15 if x else 0), dy),
            textcoords="offset points",
            va="center",
            ha="center",
            fontsize=7.5,
            color=color,
            fontweight="normal",
        )
    x, low, gain, high = np.array(
        [[float(r[k]) for k in ("degrees", "lower", "gain", "upper")] for r in rows]
    ).T
    b.fill_between(x, low, high, fc="#cee4f2")
    b.plot(x, gain, color=C[0], lw=1.45)
    b.plot(x, x * 0, color=C[1], lw=1.35, ls=(0, (4, 1.5)), clip_on=False, zorder=4)
    b.set(
        xlim=(0, 180),
        ylim=(0, 0.082),
        xticks=[0, 45, 90, 135, 180],
        yticks=[0, 0.02, 0.04, 0.06, 0.08],
    )
    b.spines["bottom"].set_visible(False)
    b.set_yticklabels(["0", "0.02", "0.04", "0.06", "0.08"])
    b.set_ylabel(r"Phase gain $\Delta$")
    b.set_xlabel(r"(b) Offset $\psi$ (deg)")
    b.text(90, 0.042, "Corner", ha="center", color=C[0], fontsize=7.5, fontweight="normal")
    b.annotate(
        "Origin",
        xy=(90, 0),
        xytext=(0, 8.5),
        arrowprops=dict(arrowstyle="-", color=C[1], lw=0.7, shrinkA=1, shrinkB=0.7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=C[1],
        fontweight="normal",
        fontsize=7.5,
    )
    save(fig, "swap")


def log_x(ax, ticks, limits):
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(*limits)
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.grid()


def panels(titles):
    """Keep plot areas and baselines aligned across the two columns."""
    fig = plt.figure(figsize=(3.5, 1.72))
    left = fig.add_axes([0.136, 0.202, 0.298, 0.582])
    right = fig.add_axes([0.609, 0.202, 0.359, 0.582])
    for ax, title in zip((left, right), titles):
        ax.set_title(title, fontsize=8.25, pad=4.5)
    return fig, left, right


def key(fig, handles):
    fig.legend(
        handles=handles, ncol=3, loc="upper center",
        bbox_to_anchor=(0.524, 0.970), columnspacing=1.45,
    )


def time():
    rows = read("trajectory")
    fig, left, right = panels(("(a) Two elements per side", "(b) Larger arrays"))
    key(fig, [
        plt.Line2D([], [], color="#343941", lw=WIDTH, label="Direct"),
        plt.Line2D([], [], color="#6c737e", lw=0.85, ls=DASH, label="Leading terms"),
        plt.Line2D([], [], color="#343941", ls="none", marker="D", mew=0,
                   ms=DIAMOND, label=r"$h_{\!*}$"),
    ])
    for a in (left, right):
        log_x(a, [1, 3, 10, 30, 100], (0.95, 114))
        a.set_yscale("log")
        a.yaxis.set_minor_locator(mt.NullLocator())
        a.set_ylabel(r"$\gamma_{\mathrm{U}}/\gamma_{\mathrm{F}}$", labelpad=0.5)
        a.set_xlabel(r"Scale $h$ ($\mu$s)")
    left.set(ylim=(1e15, 6e21), yticks=[1e15, 1e17, 1e19, 1e21])
    right.set(ylim=(9e4, 1.7e7), yticks=[1e5, 1e6, 1e7])
    for i, row in enumerate(read("spectra")):
        group = [
            r for r in rows if (r["M"], r["N"]) == (row["M"], row["N"]) and float(r["h"]) >= 1e-6
        ]
        h, r = np.array([[float(z["h"]) * 1e6, float(z["ratio"])] for z in group]).T
        star = float(row["hstar"]) * 1e6
        a = left if not i else right
        idx = np.abs(h - star).argmin()
        assert abs(h[idx] - star) < 1e-8
        c = float(group[0]["pred_U"]) / float(group[0]["pred_F"])
        t = np.geomspace(star, 100)
        a.plot(
            t,
            c * (t / 1e6) ** (-2) if not i else c * np.ones_like(t),
            color="#6c737e",
            lw=0.85,
            zorder=1.5,
            ls=DASH,
        )
        a.plot(h, r, color=C[i], lw=WIDTH)
        a.plot(
            star, r[idx], marker="D", ms=DIAMOND, ls="none",
            color=C[i], mew=0, zorder=3,
        )
        name = r"$" + row["M"] + r"\times" + row["N"] + "$"
        if not i:
            left.text(1.34, 5e18, name, color=C[i])
            left.text(8.8, 1.0e20, r"$\propto h^{-2}$", color=C[i])
        else:
            a.annotate(name, (1.19, c), (0, 1.8), textcoords="offset points", color=C[i])
    save(fig, "time")


def spacing():
    rows = read("spacing")
    fig, left, right = panels(("(a) Quartic accuracy", "(b) CRB exclusions"))
    log_x(left, [1, 10, 100, 1000], (0.8, 1490))
    log_x(right, [1, 10, 100], (0.83, 255))
    right.xaxis.set_minor_locator(mt.FixedLocator([2, 5, 20, 50, 200]))
    left.xaxis.set_minor_locator(mt.FixedLocator([2, 5, 20, 50, 200, 500]))
    left.set_xlabel(r"Spacing $h$ (microseconds)")
    right.set_xlabel(r"Spacing $h$ (milliseconds)")
    for a, title in zip([left, right], ["Accurate (%)", "Excluded (%)"]):
        a.set(ylim=(-4, 104), yticks=[0, 25, 50, 75, 100])
        a.set_ylabel(title)
    for i, (m, n) in enumerate([(2, 2), (3, 2), (3, 3)]):
        x, y, z = np.array(
            [
                [float(r[q]) for q in ("h", "accurate", "exact")]
                for r in rows
                if (int(r["M"]), int(r["N"])) == (m, n)
            ]
        ).T
        kw = dict(
            color=C[i],
            marker=MARKS[i],
            ms=3.0,
            mfc="white",
            mew=0.8,
            label=r"$%d\times%d$" % (m, n),
            lw=WIDTH,
        )
        left.plot(x[:10] * 1e6, y[:10] / 10, markevery=([1, 3, 5], [2, 4], [1, 3, 5])[i], **kw)
        right.plot(x[9:] * 1e3, z[9:] / 10, markevery=([3, 5], [4], [3, 5])[i], **kw)
    key(fig, left.lines)
    save(fig, "spacing")


if __name__ == "__main__":
    swap()
    time()
    spacing()
