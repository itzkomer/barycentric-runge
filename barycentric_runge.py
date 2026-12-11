#!/usr/bin/env python3
"""
Assignment 3 - Barycentric Lagrange interpolation:
numerical stability and sensitivity to noise (Lecture 1, Sections 1.1-1.2).

Running ``python3 barycentric_runge.py`` reproduces every table, figure and
verification result of the report.  Outputs:

    results/*.csv, results/*.md   numerical tables
    results/verification.txt      verification log (actual numbers)
    results/summary.json          key numbers in machine-readable form
    figures/*.pdf, figures/*.png  figures

Notation.  N = number of interpolation nodes, n = N - 1 = polynomial degree
(Lecture 1 uses n for the degree and n + 1 nodes x_0, ..., x_n).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.interpolate import BarycentricInterpolator  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

# ----------------------------------------------------------------------------
# Global configuration
# ----------------------------------------------------------------------------
N_VALUES = (5, 10, 20, 40)              # numbers of nodes (degree N - 1)
SIGMAS = (0.0, 1e-4, 1e-3, 1e-2)        # noise standard deviations
N_REALIZATIONS = 1000                   # Monte Carlo realizations (>= 100)
SEED = 20261209                         # fixed random seed
M_EVAL = 10_001                         # uniform evaluation grid on [-1, 1]
NODE_TYPES = ("equispaced", "chebyshev")

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"

# Plot style: two categorical hues (validated reference palette, slots 1-2),
# always paired with a second encoding (marker / line style).
COL = {"equispaced": "#f47230", "chebyshev": "#257de0"}
MRK = {"equispaced": "s", "chebyshev": "o"}
LBL = {"equispaced": "Equispaced", "chebyshev": "Chebyshev roots"}
TEXT = "#191919"
GRID = "#d9d9d9"


def runge(x):
    """Runge function f(x) = 1 / (1 + 25 x^2)."""
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + 25.0 * x * x)


# ----------------------------------------------------------------------------
# 1. Nodes and barycentric weights
# ----------------------------------------------------------------------------
def equispaced_nodes(N: int) -> np.ndarray:
    """N equally spaced nodes on [-1, 1], including both endpoints."""
    if N == 1:
        return np.zeros(1)
    return np.linspace(-1.0, 1.0, N)


def chebyshev_nodes(N: int) -> np.ndarray:
    """N Chebyshev roots x_k = cos((2k+1) pi / (2N)), k = 0..N-1 (sorted ascending)."""
    k = np.arange(N)
    return np.sort(np.cos((2 * k + 1) * np.pi / (2 * N)))


def make_nodes(kind: str, N: int) -> np.ndarray:
    """Dispatch on node type ('equispaced' or 'chebyshev')."""
    if kind == "equispaced":
        return equispaced_nodes(N)
    if kind == "chebyshev":
        return chebyshev_nodes(N)
    raise ValueError(f"unknown node type {kind!r}")


def barycentric_weights(x: np.ndarray) -> np.ndarray:
    """
    Barycentric weights w_j = prod_{k != j} (x_j - x_k)^{-1}  (Lecture 1, eq. (1.5)),
    returned up to a common positive factor.

    The products are formed in logarithmic form,
        log|w_j| = - sum_{k != j} log|x_j - x_k|,   sign(w_j) = prod_{k != j} sign(x_j - x_k),
    and then rescaled so that max_j |w_j| = 1.  A direct product over [-1, 1]
    behaves like C^{-n} (C = capacity 1/2 of the interval, i.e. the weights grow
    like 2^n) and overflows/underflows for large n; the log form never does.
    The common factor cancels between numerator and denominator of (1.6), so the
    interpolant is unchanged.
    """
    x = np.asarray(x, dtype=float)
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    if np.any(diff == 0.0):
        raise ValueError("interpolation nodes must be distinct")
    log_abs = -np.sum(np.log(np.abs(diff)), axis=1)
    n_neg = np.sum(diff < 0, axis=1)            # number of negative factors
    sign = np.where(n_neg % 2 == 0, 1.0, -1.0)
    return sign * np.exp(log_abs - log_abs.max())


def barycentric_weights_naive(x: np.ndarray) -> np.ndarray:
    """Direct product formula for w_j (used only to illustrate overflow/underflow)."""
    x = np.asarray(x, dtype=float)
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        return 1.0 / np.prod(diff, axis=1)


# ----------------------------------------------------------------------------
# 2. Barycentric interpolation, formula (1.6)
# ----------------------------------------------------------------------------
def _cauchy_matrix(x_eval, nodes, w):
    """C[i, j] = w_j / (t_i - x_j) with exact-node rows handled separately."""
    t = np.asarray(x_eval, dtype=float).ravel()
    diff = t[:, None] - nodes[None, :]
    exact = diff == 0.0
    hit_row = exact.any(axis=1)
    diff[exact] = 1.0                       # avoid division by zero; rows fixed later
    with np.errstate(over="ignore", divide="ignore"):
        C = w[None, :] / diff
    # x so close to x_j (e.g. a subnormal distance from x_j = 0) that w_j/(x-x_j)
    # overflows: (1.6) becomes inf/inf, while p(x) = f_j to working precision.
    # Treat such x as coinciding with the node.
    over = ~np.isfinite(C)
    if over.any():
        exact = exact | over
        hit_row = exact.any(axis=1)
        C[over] = 0.0
    return t, C, exact, hit_row


def barycentric_interpolate(x_eval, nodes, w, fvals):
    """
    Evaluate p_n(x) = sum_j [w_j/(x-x_j)] f_j / sum_j [w_j/(x-x_j)]   (eq. (1.6)).

    Parameters
    ----------
    x_eval : array_like, shape (M,)
    nodes, w : arrays of shape (n+1,)
    fvals : array of shape (n+1,) or (n+1, R) - several data vectors (e.g. noise
            realizations) are interpolated at once.

    If x coincides (in floating point) with a node x_j, formula (1.6) is 0/0 or
    inf/inf; in that case the value f_j is returned explicitly.
    """
    fvals = np.asarray(fvals, dtype=float)
    vector = fvals.ndim == 1
    F = fvals[:, None] if vector else fvals
    t, C, exact, hit_row = _cauchy_matrix(x_eval, nodes, w)
    p = (C @ F) / C.sum(axis=1)[:, None]
    if hit_row.any():
        rows, cols = np.nonzero(exact)
        p[rows, :] = F[cols, :]
    if np.ndim(x_eval) == 0:
        p = p[0]
    return p[..., 0] if vector else p


def lagrange_basis_matrix(x_eval, nodes, w):
    """
    Matrix L[i, j] = l_j(t_i) of Lagrange basis values, computed in barycentric form
    l_j(t) = [w_j/(t-x_j)] / sum_k [w_k/(t-x_k)]; at a node, l_j(x_i) = delta_ij.
    """
    t, C, exact, hit_row = _cauchy_matrix(x_eval, nodes, w)
    L = C / C.sum(axis=1)[:, None]
    if hit_row.any():
        L[hit_row, :] = 0.0
        L[exact] = 1.0
    return L


# ----------------------------------------------------------------------------
# 3. Errors and Lebesgue constants
# ----------------------------------------------------------------------------
def interpolation_errors(p_vals, f_vals):
    """Max absolute error and RMSE on the evaluation grid (over the first axis)."""
    e = np.abs(np.asarray(p_vals) - np.asarray(f_vals)[(...,) + (None,) * (np.ndim(p_vals) - 1)])
    return e.max(axis=0), np.sqrt(np.mean(e * e, axis=0))


def lebesgue_function(x_eval, nodes, w):
    """lambda_n(x) = sum_j |l_j(x)| = sum_j |w_j/(x-x_j)| / |sum_j w_j/(x-x_j)|."""
    t, C, exact, hit_row = _cauchy_matrix(x_eval, nodes, w)
    lam = np.abs(C).sum(axis=1) / np.abs(C.sum(axis=1))
    lam[hit_row] = 1.0
    return lam


def lebesgue_constant(nodes, w=None, m_grid=20_001, refine=True):
    """
    Lambda_n = max_{x in [-1,1]} lambda_n(x).

    Step 1: maximise on a uniform grid of m_grid points.
    Step 2 (refine=True): on every interval between consecutive break points
    {-1, x_0, ..., x_n, 1} run a bounded scalar maximisation (scipy, Brent) of
    lambda_n, started from the best grid point; lambda_n has exactly one local
    maximum between consecutive nodes, so this gives the maximum to near
    machine precision.  Returns (Lambda, argmax).
    """
    if w is None:
        w = barycentric_weights(nodes)
    grid = np.linspace(-1.0, 1.0, m_grid)
    lam = lebesgue_function(grid, nodes, w)
    i = int(np.argmax(lam))
    best, xbest = float(lam[i]), float(grid[i])
    if not refine:
        return best, xbest
    breaks = np.unique(np.concatenate(([-1.0], nodes, [1.0])))
    for a, b in zip(breaks[:-1], breaks[1:]):
        if b - a < 1e-14:
            continue
        res = minimize_scalar(lambda s: -lebesgue_function(np.array([s]), nodes, w)[0],
                              bounds=(a, b), method="bounded",
                              options={"xatol": 1e-13 * max(1.0, b - a)})
        cand = [(-res.fun, res.x)]
        for e in (a, b):                    # endpoints of [-1,1] may be maximisers
            cand.append((lebesgue_function(np.array([e]), nodes, w)[0], e))
        val, xv = max(cand)
        if val > best:
            best, xbest = float(val), float(xv)
    return best, xbest


# ----------------------------------------------------------------------------
# 4. Noise experiments
# ----------------------------------------------------------------------------
def noise_experiment(kind, N, sigma, rng, x_eval, f_eval, R=N_REALIZATIONS):
    """
    R realizations of  f~(x_j) = f(x_j) + eps_j,  eps_j ~ N(0, sigma^2) i.i.d.
    Errors are measured against the noise-free Runge function on x_eval.

    Returns a dict with per-realization arrays 'max', 'rmse' (total error
    p~ - f) and 'noise_max', 'noise_rms' (noise-induced part I_n eps = p~ - p).
    """
    nodes = make_nodes(kind, N)
    w = barycentric_weights(nodes)
    fj = runge(nodes)
    eps = sigma * rng.standard_normal((N, R))
    L = lagrange_basis_matrix(x_eval, nodes, w)          # (M, N)
    # p~ evaluated with the barycentric formula (1.6) for all R data vectors
    p_noisy = barycentric_interpolate(x_eval, nodes, w, fj[:, None] + eps)
    p_clean = barycentric_interpolate(x_eval, nodes, w, fj)
    emax, ermse = interpolation_errors(p_noisy, f_eval)
    noise_part = p_noisy - p_clean[:, None]
    return {
        "max": emax, "rmse": ermse,
        "noise_max": np.abs(noise_part).max(axis=0),
        "noise_rms": np.sqrt(np.mean(noise_part ** 2, axis=0)),
        "eps_inf": np.abs(eps).max(axis=0) if sigma > 0 else np.ones(R),
        # predicted E[(I_n eps)(x)^2] = sigma^2 sum_j l_j(x)^2 (linearity of I_n)
        "pred_noise_rms": sigma * np.sqrt(np.mean(np.sum(L ** 2, axis=1))),
        "eps": eps,
    }


def run_noise_experiments(x_eval, f_eval, seed=SEED, R=N_REALIZATIONS):
    """Full grid of (node type, N, sigma). One Generator, fixed iteration order."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind in NODE_TYPES:
        for N in N_VALUES:
            for s in SIGMAS:
                out[(kind, N, s)] = noise_experiment(kind, N, s, rng, x_eval, f_eval, R)
    return out


# ----------------------------------------------------------------------------
# 5. Tables, figures
# ----------------------------------------------------------------------------
def fmt(v, d=3):
    """Compact scientific formatting for tables."""
    if v == 0:
        return "0"
    return f"{v:.{d}e}" if (abs(v) < 1e-2 or abs(v) >= 1e4) else f"{v:.{d + 1}g}"


def write_table(name, header, rows, title=""):
    """Write a CSV and a Markdown version of the same table."""
    RES.mkdir(exist_ok=True)
    with open(RES / f"{name}.csv", "w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(c) for c in r) + "\n")
    with open(RES / f"{name}.md", "w") as fh:
        if title:
            fh.write(f"**{title}**\n\n")
        fh.write("| " + " | ".join(header) + " |\n")
        fh.write("|" + "|".join("---" for _ in header) + "|\n")
        for r in rows:
            fh.write("| " + " | ".join(fmt(c) if isinstance(c, float) else str(c) for c in r) + " |\n")


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#888888")
    ax.tick_params(colors=TEXT, labelsize=8)


def savefig(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "text.color": TEXT,
    "axes.labelcolor": TEXT, "mathtext.fontset": "cm", "lines.linewidth": 1.5,
})


def fig_interpolants(x_eval, f_eval):
    """Runge function and its interpolants (2 x 4 panels) + pointwise errors."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.0), sharex=True)
    for r, kind in enumerate(NODE_TYPES):
        for c, N in enumerate(N_VALUES):
            ax = axes[r, c]
            nodes = make_nodes(kind, N)
            w = barycentric_weights(nodes)
            p = barycentric_interpolate(x_eval, nodes, w, runge(nodes))
            ax.plot(x_eval, f_eval, color="#666666", lw=1.2, ls="--", label="$f$ (Runge)")
            ax.plot(x_eval, p, color=COL[kind], lw=1.5, label=f"$p_{{{N-1}}}$")
            ax.plot(nodes, runge(nodes), MRK[kind], ms=3.5, color=COL[kind],
                    mec="white", mew=0.5, label="nodes")
            ax.set_ylim(-0.6, 1.6)
            pmax = np.max(np.abs(p))
            if pmax > 1.6:
                ax.text(0.5, 0.96, f"clipped: max$|p|$ = {fmt(pmax, 1)}",
                        transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
                        color=TEXT, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
            ax.set_title(f"{LBL[kind]}, $N={N}$")
            style_axes(ax)
            if r == 1:
                ax.set_xlabel("$x$")
        axes[r, 0].set_ylabel("value")
    h, l = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend([h[0], h[1], h[2], h2[1], h2[2]],
               ["$f$ (Runge)", "interpolant, equispaced", "equispaced nodes",
                "interpolant, Chebyshev", "Chebyshev nodes"],
               loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    savefig(fig, "fig1_interpolants")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    shades = ["#9ec5f0", "#5f9fe8", "#257de0", "#0f4a8f"]   # one-hue ramp, light->dark = N
    shades_o = ["#f9c2a2", "#f69a67", "#f47230", "#a8420f"]
    for ax, kind, sh in zip(axes, NODE_TYPES, (shades_o, shades)):
        for N, colr in zip(N_VALUES, sh):
            nodes = make_nodes(kind, N)
            p = barycentric_interpolate(x_eval, nodes, barycentric_weights(nodes), runge(nodes))
            err = np.abs(p - f_eval)
            ax.semilogy(x_eval, np.maximum(err, 1e-17), color=colr, lw=1.1, label=f"$N={N}$")
        ax.set_title(f"Pointwise error $|f-p_{{N-1}}|$: {LBL[kind]}")
        ax.set_xlabel("$x$")
        ax.set_ylim(1e-17, 1e7)
        style_axes(ax)
        ax.legend(frameon=False, ncol=2, loc="upper center")
    axes[0].set_ylabel("absolute error")
    fig.tight_layout()
    savefig(fig, "fig2_pointwise_error")


def fig_errors_vs_N(acc, Ns_dense, dense_err):
    """Max error / RMSE vs N (dense sweep as a line, the 4 required N as markers)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, key, title in zip(axes, ("max", "rmse"), ("Maximum error", "RMSE")):
        for kind in NODE_TYPES:
            ax.semilogy(Ns_dense, dense_err[kind][key], color=COL[kind], lw=1.2, alpha=0.55)
            ys = [acc[(kind, N)][key] for N in N_VALUES]
            ax.semilogy(N_VALUES, ys, MRK[kind], color=COL[kind], ms=6, mec="white",
                        mew=0.8, ls="none", label=LBL[kind])
        ax.set_title(f"{title} of $p_{{N-1}}$ for Runge's function")
        ax.set_xlabel("number of nodes $N$")
        style_axes(ax)
    axes[0].set_ylabel("error on $[-1,1]$")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    savefig(fig, "fig3_error_vs_N")


def fig_lebesgue(Ns_dense, leb_dense, x_eval):
    """Lebesgue functions for N = 10, 20 and Lebesgue constants vs N with lecture asymptotics."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, N in zip(axes[:2], (10, 20)):
        for kind in NODE_TYPES:
            nodes = make_nodes(kind, N)
            lam = lebesgue_function(x_eval, nodes, barycentric_weights(nodes))
            ax.semilogy(x_eval, lam, color=COL[kind], lw=1.2, label=LBL[kind],
                        ls="-" if kind == "chebyshev" else "--")
        ax.set_title(f"Lebesgue function $\\lambda(x)$, $N={N}$")
        ax.set_xlabel("$x$")
        style_axes(ax)
        ax.legend(frameon=False, loc="upper center")
    ax = axes[2]
    Ns = np.asarray(Ns_dense)
    n = Ns - 1
    for kind in NODE_TYPES:
        ax.semilogy(Ns, leb_dense[kind], MRK[kind], color=COL[kind], ms=3.5, mec="white",
                    mew=0.4, label=f"{LBL[kind]} (computed)")
    m = n >= 2
    ax.semilogy(Ns[m], 2.0 ** (n[m] + 1) / (np.e * n[m] * np.log(n[m])), color="#666666",
                ls="--", lw=1.0, label=r"$2^{n+1}/(e\,n\log n)$")
    ax.semilogy(Ns, 2 / np.pi * np.log(n + 1) + 1, color="#666666", ls=":", lw=1.2,
                label=r"$\frac{2}{\pi}\log(n+1)+1$")
    ax.set_title("Lebesgue constant $\\Lambda_n$ vs $N=n+1$")
    ax.set_xlabel("number of nodes $N$")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    savefig(fig, "fig4_lebesgue")


def fig_noise(noise, leb):
    """Mean max error vs sigma (with spread) and noise amplification vs Lambda."""
    shades = {"chebyshev": ["#9ec5f0", "#5f9fe8", "#257de0", "#0f4a8f"],
              "equispaced": ["#f9c2a2", "#f69a67", "#f47230", "#a8420f"]}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    sig_plot = [s for s in SIGMAS if s > 0]
    for ax, kind in zip(axes[:2], NODE_TYPES):
        for N, colr in zip(N_VALUES, shades[kind]):
            mean = np.array([noise[(kind, N, s)]["max"].mean() for s in sig_plot])
            lo = np.array([np.percentile(noise[(kind, N, s)]["max"], 5) for s in sig_plot])
            hi = np.array([np.percentile(noise[(kind, N, s)]["max"], 95) for s in sig_plot])
            ax.fill_between(sig_plot, lo, hi, color=colr, alpha=0.25, lw=0)
            ax.loglog(sig_plot, mean, "-" + MRK[kind], color=colr, ms=4.5, mec="white",
                      mew=0.5, label=f"$N={N}$")
            e0 = noise[(kind, N, 0.0)]["max"][0]
            ax.axhline(e0, color=colr, lw=0.8, ls=":")
        ax.set_title(f"{LBL[kind]}: mean max error (band: 5-95%)")
        ax.set_xlabel(r"noise level $\sigma$")
        style_axes(ax)
        ax.legend(frameon=False, fontsize=7, ncol=2)
    axes[0].set_ylabel(r"$\|f-\tilde p\|_\infty$ (dotted: $\sigma=0$)")
    ax = axes[2]
    lam_all = []
    for kind in NODE_TYPES:
        for N in N_VALUES:
            s = 1e-2
            amp = noise[(kind, N, s)]["noise_max"] / s
            ax.loglog(leb[(kind, N)], amp.mean(), MRK[kind], color=COL[kind], ms=6,
                      mec="white", mew=0.6,
                      label=LBL[kind] if N == N_VALUES[0] else None)
            ax.vlines(leb[(kind, N)], np.percentile(amp, 5), np.percentile(amp, 95),
                      color=COL[kind], lw=1.0)
            lam_all.append(leb[(kind, N)])
    lx = np.logspace(0, np.log10(max(lam_all)) + 0.5, 50)
    ax.loglog(lx, lx, color="#666666", ls="--", lw=1.0, label=r"$y=\Lambda_n$")
    ax.set_xlabel(r"Lebesgue constant $\Lambda_n$")
    ax.set_ylabel(r"$\|I_n\varepsilon\|_\infty/\sigma$")
    ax.set_title(r"Noise amplification ($\sigma=10^{-2}$), mean & 5-95%")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    savefig(fig, "fig5_noise")


def fig_noise_pointwise(x_eval, noise_pw):
    """Empirical pointwise std of p~ versus the prediction sigma*sqrt(sum l_j^2) (N=20)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, kind in zip(axes, NODE_TYPES):
        emp, pred, lam, s = noise_pw[kind]
        ax.semilogy(x_eval, lam * s, color="#666666", ls=":", lw=1.2,
                    label=r"$\sigma\,\lambda(x)$ (worst case)")
        ax.semilogy(x_eval, pred, color=COL[kind], lw=2.0, alpha=0.5,
                    label=r"$\sigma\,(\sum_j l_j(x)^2)^{1/2}$ (predicted)")
        ax.semilogy(x_eval, emp, color=TEXT, lw=0.8, label="empirical std (MC)")
        ax.set_title(f"{LBL[kind]}, $N=20$, $\\sigma=10^{{-3}}$: pointwise noise std")
        ax.set_xlabel("$x$")
        style_axes(ax)
        ax.legend(frameon=False, fontsize=7, loc="upper center")
    axes[0].set_ylabel("standard deviation of $\\tilde p(x)$")
    fig.tight_layout()
    savefig(fig, "fig6_noise_pointwise")


# ----------------------------------------------------------------------------
# 6. Verification
# ----------------------------------------------------------------------------
def verification(x_eval, log):
    """Run all verification checks; returns a dict of numbers and writes to log."""
    V = {}
    rng = np.random.default_rng(12345)
    xr = rng.uniform(-1, 1, 2001)                         # random off-grid test points
    log("=" * 78)
    log("VERIFICATION")
    log("=" * 78)

    # (a) weights: log-form vs closed forms and vs the naive product
    log("\n(a) Barycentric weights: log-form vs closed forms (normalised, max|w|=1)")
    log("    equispaced: w_j ∝ (-1)^j C(n,j);  Chebyshev roots: w_j ∝ (-1)^j sin((2j+1)π/(2N))")
    from scipy.special import gammaln
    V["weights"] = {}
    for N in (5, 10, 20, 40, 100, 400, 1000):
        xe = equispaced_nodes(N)
        we = barycentric_weights(xe)
        j = np.arange(N)
        # (-1)^j C(n,j) in log form (C(n,j) itself overflows for n > ~1030)
        logc = gammaln(N) - gammaln(j + 1) - gammaln(N - j)
        ce = (-1.0) ** j * np.exp(logc - logc.max())
        xc = chebyshev_nodes(N)
        wc = barycentric_weights(xc)
        # sorted ascending nodes: x = cos(theta) with theta decreasing
        th = (2 * j[::-1] + 1) * np.pi / (2 * N)
        cc = (-1.0) ** j[::-1] * np.sin(th)
        cc = cc / np.abs(cc).max()
        # closed forms are defined up to a global sign -> align
        ce *= np.sign(ce[N // 2] * we[N // 2])
        cc *= np.sign(cc[N // 2] * wc[N // 2])
        de = np.max(np.abs(we - ce))
        dc = np.max(np.abs(wc - cc))
        wn_e = barycentric_weights_naive(xe)
        naive_ok = bool(np.all(np.isfinite(wn_e)) and np.all(wn_e != 0))
        V["weights"][N] = (float(de), float(dc), naive_ok)
        log(f"    N={N:5d}: max|w_equi - closed| = {de:.2e}   max|w_cheb - closed| = {dc:.2e}"
            f"   naive product finite & nonzero (equi): {naive_ok}")
    # where does the naive product break down?
    first_bad = None
    for N in range(2, 1300):
        wn = barycentric_weights_naive(equispaced_nodes(N))
        if not (np.all(np.isfinite(wn)) and np.all(wn != 0)):
            first_bad = N
            break
    log(f"    naive direct product (equispaced) first overflows/underflows at N = {first_bad}")
    V["naive_first_failure_N"] = first_bad

    # (b) interpolation reproduces sampled values (Runge data and noisy data)
    log("\n(b) Reproduction of data at the nodes  max_j |p(x_j) - f_j|")
    log("    'exact': x = x_j (special case of the code);  '1 ulp': x = nextafter(x_j, +inf),")
    log("    where formula (1.6) itself is evaluated (no special case)")
    V["nodes"] = {}
    for kind in NODE_TYPES:
        for N in N_VALUES:
            nodes = make_nodes(kind, N)
            w = barycentric_weights(nodes)
            near = np.nextafter(nodes, 2.0)
            res = []
            for data in (runge(nodes), runge(nodes) + 1e-2 * rng.standard_normal(N)):
                res.append(np.max(np.abs(barycentric_interpolate(nodes, nodes, w, data) - data)))
                res.append(np.max(np.abs(barycentric_interpolate(near, nodes, w, data) - data)))
            V["nodes"][f"{kind}-{N}"] = [float(r) for r in res]
            log(f"    {kind:10s} N={N:2d}: Runge data: exact {res[0]:.1e}, 1 ulp {res[1]:.1e} | "
                f"noisy data (σ=1e-2): exact {res[2]:.1e}, 1 ulp {res[3]:.1e}")
    # subnormal distance from the node x = 0 (N odd): w_j/(x - x_j) overflows
    nodes = equispaced_nodes(5)
    w = barycentric_weights(nodes)
    with np.errstate(all="ignore"):
        Cn = w / (5e-324 - nodes)
        raw = np.sum(Cn * runge(nodes)) / np.sum(Cn)
    safe = barycentric_interpolate(np.array([5e-324]), nodes, w, runge(nodes))[0]
    log(f"    x = 5e-324 (subnormal distance from node 0, N=5 equispaced): unguarded (1.6) = {raw},"
        f" guarded implementation = {safe!r} (f(0) = 1)")
    V["subnormal"] = (str(raw), float(safe))

    # (c) constants (and low-degree polynomials) reproduced
    log("\n(c) Constant function f ≡ 3.7 and polynomial q(x)=x^3-2x+0.5 (deg 3 ≤ n)")
    V["constant"] = {}
    for kind in NODE_TYPES:
        for N in N_VALUES:
            nodes = make_nodes(kind, N)
            w = barycentric_weights(nodes)
            dc = np.max(np.abs(barycentric_interpolate(xr, nodes, w, np.full(N, 3.7)) - 3.7))
            q = lambda s: s ** 3 - 2 * s + 0.5
            dq = np.max(np.abs(barycentric_interpolate(xr, nodes, w, q(nodes)) - q(xr))) if N >= 4 else np.nan
            V["constant"][f"{kind}-{N}"] = (float(dc), float(dq))
            log(f"    {kind:10s} N={N:2d}: max|p-3.7| = {dc:.1e},   max|p-q| = {dq:.1e}")

    # (d) agreement with SciPy
    log("\n(d) Agreement with scipy.interpolate.BarycentricInterpolator (Runge data, 2001 random x)")
    log("    reported: max|p_ours - p_scipy| / max|p_scipy|")
    V["scipy"] = {}
    for kind in NODE_TYPES:
        for N in N_VALUES:
            nodes = make_nodes(kind, N)
            ours = barycentric_interpolate(xr, nodes, barycentric_weights(nodes), runge(nodes))
            sp = BarycentricInterpolator(nodes, runge(nodes))(xr)
            rel = np.max(np.abs(ours - sp)) / np.max(np.abs(sp))
            V["scipy"][f"{kind}-{N}"] = float(rel)
            log(f"    {kind:10s} N={N:2d}: relative difference = {rel:.2e}   (max|p| = {np.max(np.abs(sp)):.3e})")

    # (e) Lebesgue constants under grid refinement
    log("\n(e) Lebesgue constant under evaluation-grid refinement (grid max; last col: grid+Brent refine)")
    grids = (201, 2001, 20001, 200001)
    V["lebesgue_refinement"] = {}
    log("    " + f"{'nodes':10s} {'N':>3s} " + " ".join(f"{'M=' + str(m):>14s}" for m in grids)
        + f" {'refined':>14s} {'rel.change last grid':>22s}")
    for kind in NODE_TYPES:
        for N in N_VALUES:
            nodes = make_nodes(kind, N)
            w = barycentric_weights(nodes)
            vals = [lebesgue_constant(nodes, w, m_grid=m, refine=False)[0] for m in grids]
            ref = lebesgue_constant(nodes, w, m_grid=20001, refine=True)[0]
            V["lebesgue_refinement"][f"{kind}-{N}"] = vals + [ref]
            log(f"    {kind:10s} {N:3d} " + " ".join(f"{v:14.8g}" for v in vals)
                + f" {ref:14.8g} {abs(ref - vals[-1]) / ref:22.2e}")

    # (f) Cross-check against Table 1.1 of Lecture 1 (degree n = 5,10,20,40, i.e. N = n+1)
    log("\n(f) Cross-check with Lecture 1, Table 1.1 (n = degree, N = n+1 nodes; Chebyshev cos((2k+1)π/(2n+2)))")
    table11 = {5: (3.11, 2.10, 4.3e-1, 5.6e-1), 10: (29.9, 2.49, 1.9, 1.1e-1),
               20: (1.1e4, 2.90, 6.0e1, 1.5e-2), 40: (4.7e9, 3.33, 1.1e5, 2.9e-4)}
    xx = np.linspace(-1, 1, 100_001)
    fx = runge(xx)
    V["table11"] = {}
    log(f"    {'n':>3s} | {'Λ equi':>10s} {'(lecture)':>9s} | {'Λ cheb':>7s} {'(lect.)':>7s} | "
        f"{'err equi':>9s} {'(lect.)':>8s} | {'err cheb':>9s} {'(lect.)':>8s}")
    for n, ref in table11.items():
        row = []
        for kind in NODE_TYPES:
            nodes = make_nodes(kind, n + 1)
            row.append(lebesgue_constant(nodes)[0])
        for kind in NODE_TYPES:
            nodes = make_nodes(kind, n + 1)
            p = barycentric_interpolate(xx, nodes, barycentric_weights(nodes), runge(nodes))
            row.append(float(np.max(np.abs(p - fx))))
        V["table11"][n] = row
        log(f"    {n:3d} | {row[0]:10.3g} {ref[0]:9.3g} | {row[1]:7.3g} {ref[1]:7.3g} | "
            f"{row[2]:9.3g} {ref[2]:8.2g} | {row[3]:9.3g} {ref[3]:8.2g}")
    return V


# ----------------------------------------------------------------------------
# 7. Main driver
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    logf = open(RES / "verification.txt", "w")

    def log(s=""):
        print(s)
        logf.write(s + "\n")

    x_eval = np.linspace(-1.0, 1.0, M_EVAL)
    f_eval = runge(x_eval)
    summary = {"config": {"N_values": N_VALUES, "sigmas": SIGMAS, "R": N_REALIZATIONS,
                          "seed": SEED, "M_eval": M_EVAL,
                          "numpy": np.__version__}}

    # ---------------- Experiment 1: accuracy ----------------
    acc = {}
    rows = []
    for N in N_VALUES:
        for kind in NODE_TYPES:
            nodes = make_nodes(kind, N)
            p = barycentric_interpolate(x_eval, nodes, barycentric_weights(nodes), runge(nodes))
            emax, ermse = interpolation_errors(p, f_eval)
            err = np.abs(p - f_eval)
            xm = float(x_eval[np.argmax(err)])
            # where is the error concentrated? split [-1,1] into |x|<=0.5 and |x|>0.5
            inner = np.abs(x_eval) <= 0.5
            acc[(kind, N)] = {"max": float(emax), "rmse": float(ermse), "argmax": xm,
                              "max_inner": float(err[inner].max()),
                              "max_outer": float(err[~inner].max())}
            rows.append([N, N - 1, kind, float(emax), float(ermse), round(xm, 4),
                         float(err[inner].max()), float(err[~inner].max())])
    write_table("exp1_accuracy",
                ["N", "degree", "nodes", "max_error", "RMSE", "argmax_x",
                 "max_err_|x|<=0.5", "max_err_|x|>0.5"], rows,
                f"Experiment 1: interpolation errors on a uniform grid of {M_EVAL} points")
    summary["exp1"] = {f"{k[0]}-{k[1]}": v for k, v in acc.items()}

    # dense N sweep (extension) for errors and Lebesgue constants
    # N <= 50 keeps u * Lambda_n <= ~3e-4 for equispaced nodes, so that rounding
    # errors do not pollute the curves (see verification (h) for N > 50).
    Ns_dense = list(range(2, 51))
    dense_err = {k: {"max": [], "rmse": []} for k in NODE_TYPES}
    leb_dense = {k: [] for k in NODE_TYPES}
    for kind in NODE_TYPES:
        for N in Ns_dense:
            nodes = make_nodes(kind, N)
            w = barycentric_weights(nodes)
            p = barycentric_interpolate(x_eval, nodes, w, runge(nodes))
            emax, ermse = interpolation_errors(p, f_eval)
            dense_err[kind]["max"].append(float(emax))
            dense_err[kind]["rmse"].append(float(ermse))
            leb_dense[kind].append(lebesgue_constant(nodes, w, m_grid=4001)[0])

    # ---------------- Experiment 2: Lebesgue constants ----------------
    leb = {}
    rows = []
    for N in N_VALUES:
        n = N - 1
        for kind in NODE_TYPES:
            nodes = make_nodes(kind, N)
            L, xs = lebesgue_constant(nodes)
            leb[(kind, N)] = L
            asym = (2.0 ** (n + 1) / (np.e * n * np.log(n)) if kind == "equispaced"
                    else 2 / np.pi * np.log(n + 1) + 1)
            e = acc[(kind, N)]["max"]
            rows.append([N, n, kind, float(L), round(abs(xs), 5), float(asym), float(e),
                         float(e / (1 + L))])
    write_table("exp2_lebesgue",
                ["N", "degree n", "nodes", "Lambda_n", "|argmax x|", "lecture formula",
                 "||f-I_n f||_inf", "lower bound on E_n(f) = err/(1+Lambda)"], rows,
                "Experiment 2: Lebesgue constants. 'lecture formula' = 2^(n+1)/(e n log n) "
                "(equispaced, asymptotic) or (2/pi)log(n+1)+1 (Chebyshev, upper bound)")
    summary["exp2"] = {f"{k[0]}-{k[1]}": v for k, v in leb.items()}
    # Lebesgue inequality check: E_n(f) <= ||f - p_cheb|| (any polynomial of degree
    # n is an upper bound for the best error), hence the inequality implies
    # ||f - I_n^equi f|| <= (1 + Lambda_n^equi) * ||f - I_n^cheb f||.
    rows = []
    for N in N_VALUES:
        ub_E = acc[("chebyshev", N)]["max"]
        for kind in NODE_TYPES:
            lhs = acc[(kind, N)]["max"]
            lb_E = lhs / (1 + leb[(kind, N)])
            rhs = (1 + leb[(kind, N)]) * ub_E
            rows.append([N, kind, float(lhs), float(leb[(kind, N)]), float(lb_E),
                         float(ub_E), float(rhs), str(lhs <= rhs),
                         float(lhs / ub_E)])
    write_table("exp2_inequality",
                ["N", "nodes", "||f-I_n f||", "Lambda_n", "E_n lower = err/(1+Lambda)",
                 "E_n upper = Chebyshev error", "(1+Lambda)*E_n upper", "inequality holds",
                 "err / E_n upper"], rows,
                "Experiment 2b: Lebesgue's inequality with two-sided bracketing of E_n(f)")
    summary["dense"] = {"N": Ns_dense, "lebesgue": leb_dense, "errors": dense_err}

    # ---------------- Experiment 3: noise ----------------
    x_noise = np.linspace(-1.0, 1.0, 4001)
    f_noise = runge(x_noise)
    noise = run_noise_experiments(x_noise, f_noise)
    rows, rows_amp = [], []
    summary["exp3"] = {}
    for kind in NODE_TYPES:
        for N in N_VALUES:
            for s in SIGMAS:
                d = noise[(kind, N, s)]
                rows.append([kind, N, s, float(d["max"].mean()), float(d["max"].std(ddof=1)),
                             float(np.percentile(d["max"], 95)),
                             float(d["rmse"].mean()), float(d["rmse"].std(ddof=1))])
                summary["exp3"][f"{kind}-{N}-{s}"] = rows[-1][3:]
                if s > 0:
                    rows_amp.append([kind, N, s, float(leb[(kind, N)]),
                                     float(d["noise_max"].mean() / s),
                                     float(d["noise_max"].max() / s),
                                     float(np.max(d["noise_max"] / d["eps_inf"])),
                                     float(np.sqrt(np.mean(d["noise_rms"] ** 2)) / s),
                                     float(d["pred_noise_rms"] / s)])
    write_table("exp3_noise",
                ["nodes", "N", "sigma", "mean max err", "std max err", "95% max err",
                 "mean RMSE", "std RMSE"], rows,
                f"Experiment 3: errors of the noisy interpolant vs the noise-free f "
                f"({N_REALIZATIONS} realizations, seed {SEED}, 4001-point grid)")
    write_table("exp3_amplification",
                ["nodes", "N", "sigma", "Lambda_n", "mean ||I_n eps||_inf / sigma",
                 "max ||I_n eps||_inf / sigma",
                 "max ||I_n eps||_inf/||eps||_inf (<= Lambda_n)", "RMS(I_n eps)/sigma (MC)",
                 "RMS(I_n eps)/sigma (predicted)"], rows_amp,
                "Experiment 3b: noise-induced error I_n eps = p~ - p, normalised by sigma")

    # reproducibility check (part of verification)
    noise_b = run_noise_experiments(x_noise, f_noise)
    same = all(np.array_equal(noise[k]["eps"], noise_b[k]["eps"])
               and np.array_equal(noise[k]["max"], noise_b[k]["max"]) for k in noise)
    noise_c = run_noise_experiments(x_noise, f_noise, seed=SEED + 1)
    k_ref = ("chebyshev", 20, 1e-3)
    diff_seed = float(abs(noise[k_ref]["max"].mean() - noise_c[k_ref]["max"].mean()))

    # pointwise noise std for figure 6
    noise_pw = {}
    rng_pw = np.random.default_rng(SEED)
    for kind in NODE_TYPES:
        nodes = make_nodes(kind, 20)
        w = barycentric_weights(nodes)
        s = 1e-3
        eps = s * rng_pw.standard_normal((20, 5000))
        pn = barycentric_interpolate(x_noise, nodes, w, runge(nodes)[:, None] + eps)
        L = lagrange_basis_matrix(x_noise, nodes, w)
        noise_pw[kind] = (pn.std(axis=1, ddof=1), s * np.sqrt(np.sum(L ** 2, axis=1)),
                          lebesgue_function(x_noise, nodes, w), s)

    # ---------------- Figures ----------------
    fig_interpolants(x_eval, f_eval)
    fig_errors_vs_N(acc, Ns_dense, dense_err)
    fig_lebesgue(Ns_dense, leb_dense, x_eval)
    fig_noise(noise, leb)
    fig_noise_pointwise(x_noise, noise_pw)

    # ---------------- Verification ----------------
    V = verification(x_eval, log)
    log("\n(g) Reproducibility of the noise experiments (fixed seed)")
    log(f"    second run with seed {SEED}: all noise samples and errors bitwise identical: {same}")
    log(f"    run with seed {SEED + 1}: |Δ mean max error| (chebyshev, N=20, σ=1e-3) = {diff_seed:.3e}"
        " (different, as expected)")
    V["reproducible"] = bool(same)

    log("\n(h) Limits of floating point: equispaced nodes beyond the studied range")
    log("    rel.diff = max|p_ours - p_scipy| / max|p_scipy| on 10001 points; u = 2^-53")
    u = 2.0 ** -53
    xx = np.linspace(-1, 1, 10001)
    V["fp_limit"] = {}
    for N in (40, 45, 50, 55, 58, 60):
        nodes = equispaced_nodes(N)
        w = barycentric_weights(nodes)
        ours = barycentric_interpolate(xx, nodes, w, runge(nodes))
        sp = BarycentricInterpolator(nodes, runge(nodes))(xx)
        rel = float(np.max(np.abs(ours - sp)) / np.max(np.abs(sp)))
        lam_th = 2.0 ** N / (np.e * (N - 1) * np.log(N - 1))
        V["fp_limit"][N] = (rel, float(u * lam_th))
        log(f"    N={N:2d}: u*Lambda (lecture asymptotic) = {u * lam_th:.1e},  rel.diff ours vs SciPy = {rel:.1e}")
    V["other_seed_diff"] = diff_seed
    summary["verification"] = V

    # ---------------- Print main tables ----------------
    log("\n" + "=" * 78)
    for name in ("exp1_accuracy", "exp2_lebesgue", "exp2_inequality", "exp3_noise", "exp3_amplification"):
        log((RES / f"{name}.md").read_text())
    log(f"total run time: {time.time() - t0:.1f} s")
    logf.close()

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    with open(RES / "summary.json", "w") as fh:
        json.dump(conv(summary), fh, indent=1)


if __name__ == "__main__":
    main()
