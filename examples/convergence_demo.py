"""Grid-refinement study: eigenvalue error vs. grid spacing on a log-log plot.

The three-point stencil is second-order accurate, so the eigenvalue error should
fall like ``dx^2`` -- a straight line of slope 2 on log-log axes. We check that
for the harmonic oscillator (ground state and an excited state) in 1-D, and for
the ground state of the 2-D solver, to confirm the Kronecker-sum construction
inherits the same rate.

Run from the project root::

    python examples/convergence_demo.py

Writes ``figures/convergence.png`` and prints the fitted convergence orders.
"""

import os
import sys

# Make the package importable when run as "python examples/convergence_demo.py".
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import numpy as np  # noqa: E402

from schrodinger import build_grid, build_grid_2d, potentials, solve, solve_2d  # noqa: E402
from schrodinger.plotting import plt  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _order(dx, err):
    """Least-squares slope of log(err) vs log(dx) -- the convergence order."""
    return float(np.polyfit(np.log(dx), np.log(err), 1)[0])


def harmonic_1d_curve(n, levels=(0,)):
    # Fixed, wide domain so truncation error stays far below the dx^2 term.
    dxs, errs = [], []
    for N in n:
        x, dx = build_grid(-10.0, 10.0, N)
        states = solve(x, potentials.harmonic(omega=1.0), k=max(levels) + 1)
        dxs.append(dx)
        errs.append([abs(states.energies[lv] - (lv + 0.5)) for lv in levels])
    return np.array(dxs), np.array(errs)


def harmonic_2d_curve(m_values):
    dxs, errs = [], []
    for M in m_values:
        x, y, dx, _ = build_grid_2d(-8.0, 8.0, M, -8.0, 8.0, M)
        states = solve_2d(x, y, potentials.harmonic_2d(omega=1.0), k=1)
        dxs.append(dx)
        errs.append(abs(states.energies[0] - 1.0))
    return np.array(dxs), np.array(errs)


def main():
    dx1, err1 = harmonic_1d_curve([81, 121, 161, 241, 321, 481, 641, 961, 1281, 1921], levels=(0, 4))
    dx2, err2 = harmonic_2d_curve([41, 61, 81, 121, 161, 201])

    o0 = _order(dx1, err1[:, 0])
    o4 = _order(dx1, err1[:, 1])
    o2d = _order(dx2, err2)
    print("Fitted convergence orders (expect ~2):")
    print(f"  1-D oscillator, ground state : {o0:.3f}")
    print(f"  1-D oscillator, n=4 level    : {o4:.3f}")
    print(f"  2-D oscillator, ground state : {o2d:.3f}")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.loglog(dx1, err1[:, 0], "o-", label=f"1-D QHO, n=0  (slope {o0:.2f})")
    ax.loglog(dx1, err1[:, 1], "s-", label=f"1-D QHO, n=4  (slope {o4:.2f})")
    ax.loglog(dx2, err2, "^-", label=f"2-D QHO, n=0  (slope {o2d:.2f})")

    # Reference line of exact slope 2, anchored to the first 1-D point.
    ref = err1[0, 0] * (dx1 / dx1[0]) ** 2
    ax.loglog(dx1, ref, "k--", lw=1.0, label=r"$\propto dx^2$ (reference)")

    ax.set_xlabel("grid spacing  dx")
    ax.set_ylabel("eigenvalue error  |E_num − E_exact|")
    ax.set_title("Finite-difference convergence: second order in dx")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()

    out = os.path.join(FIG_DIR, "convergence.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\nFigure written to {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
