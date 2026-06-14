"""Animate a Gaussian wavepacket scattering off a rectangular barrier.

Reuses the split-step propagator from :mod:`schrodinger.tdse` -- the same setup
as ``tunneling_demo.py``, but rendered as a movie instead of a few snapshots.
Writes ``figures/tunneling.gif`` (matplotlib FuncAnimation + pillow writer).

Run from the project root::

    python examples/tunneling_animation.py
"""

import os
import sys

# Make the package importable when run as "python examples/tunneling_animation.py".
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation  # noqa: E402

from schrodinger import SplitStepSolver, analytic, build_grid, gaussian_wavepacket, potentials  # noqa: E402
from schrodinger.plotting import plt  # noqa: E402  (imports with the Agg backend already selected)

FIG_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    # Same physics as tunneling_demo.py: mean energy below the barrier.
    x, _ = build_grid(-60.0, 60.0, 2048)
    V0, width = 3.0, 1.0
    V = potentials.barrier(height=V0, width=width, x0=0.0)
    solver = SplitStepSolver(x, V)

    k0 = 2.0
    E0 = 0.5 * k0**2
    psi = gaussian_wavepacket(x, x0=-20.0, k0=k0, sigma=3.0)

    dt, steps, save_every = 0.005, 5760, 48
    times, frames = solver.evolve(psi, dt=dt, steps=steps, save_every=save_every)
    densities = np.abs(frames) ** 2
    T_pw = analytic.square_barrier_transmission(E0, V0=V0, a=width)

    # --- figure scaffold ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    dens_max = densities.max()
    Vx = V(x)
    ax.fill_between(x, Vx * (dens_max / V0), color="0.85", lw=0, label=f"barrier $V_0={V0}$")
    ax.axvline(width, color="C3", ls="--", lw=0.8)

    (line,) = ax.plot(x, densities[0], color="C0", lw=1.6)
    time_text = ax.text(0.02, 0.92, "", transform=ax.transAxes, fontsize=10)

    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1.15 * dens_max)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$|\psi(x,t)|^2$")
    ax.set_title(
        f"Wavepacket tunneling   $E_0={E0:.1f} < V_0={V0:.1f}$   "
        f"(plane-wave $T={T_pw:.2f}$)"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    def update(i):
        line.set_ydata(densities[i])
        T_now = solver.transmitted_probability(frames[i], x_split=width)
        time_text.set_text(f"t = {times[i]:5.2f}\ntransmitted = {T_now:.3f}")
        return line, time_text

    anim = FuncAnimation(fig, update, frames=len(frames), interval=50, blit=True)

    out = os.path.join(FIG_DIR, "tunneling.gif")
    anim.save(out, writer="pillow", fps=20, dpi=90)
    plt.close(fig)

    print(f"frames: {len(frames)}  (t = 0 .. {times[-1]:.1f})")
    print(f"final transmitted probability: {solver.transmitted_probability(frames[-1], x_split=width):.4f}")
    print(f"plane-wave transmission T(E0): {T_pw:.4f}")
    print(f"norm conserved: {solver.norm(frames[-1]):.10f}")
    print(f"\nAnimation written to {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
