"""Common 1-D potentials ``V(x)``, in natural units (``hbar = m = 1`` by default).

Each factory returns a *vectorized* callable so it can be evaluated on a NumPy
grid and dropped straight into the Hamiltonian, e.g.::

    x, dx = build_grid(-10, 10, 2000)
    V = potentials.harmonic(omega=1.0)
    states = solve(x, V, k=5)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Potential = Callable[[np.ndarray], np.ndarray]

# A 2-D potential takes the meshgrid arrays ``X, Y`` (both shape ``(Nx, Ny)``)
# and returns ``V(x, y)`` of the same shape. See :mod:`schrodinger.tise2d`.
Potential2D = Callable[[np.ndarray, np.ndarray], np.ndarray]


def free() -> Potential:
    """Free particle / infinite square well, ``V(x) = 0``.

    On a finite grid the domain edges act as infinite walls (the solver imposes
    ``psi = 0`` there), so ``free`` on ``[x_min, x_max]`` *is* the particle in a
    box.
    """
    return lambda x: np.zeros_like(x, dtype=float)


def harmonic(omega: float = 1.0, m: float = 1.0) -> Potential:
    """Quantum harmonic oscillator, ``V(x) = 1/2 m omega^2 x^2``."""
    return lambda x: 0.5 * m * omega**2 * x**2


def finite_well(depth: float, width: float, x0: float = 0.0) -> Potential:
    """Square well of given ``depth`` (>0) and ``width``, centered at ``x0``.

    ``V = -depth`` inside the well and ``0`` outside.
    """
    half = width / 2.0
    return lambda x: np.where(np.abs(x - x0) <= half, -abs(depth), 0.0)


def barrier(height: float, width: float, x0: float = 0.0) -> Potential:
    """Rectangular barrier of given ``height`` and ``width`` centered at ``x0``."""
    half = width / 2.0
    return lambda x: np.where(np.abs(x - x0) <= half, float(height), 0.0)


def double_well(a: float = 1.0, b: float = 4.0) -> Potential:
    """Symmetric quartic double well, ``V(x) = a x^4 - b x^2``.

    The classic toy model for tunneling between two minima and for the
    near-degenerate symmetric/antisymmetric ground-state doublet.
    """
    return lambda x: a * x**4 - b * x**2


def linear(field: float = 1.0) -> Potential:
    """Linear potential ``V(x) = field * x`` (a charged particle in a field)."""
    return lambda x: field * x


# --- 2-D potentials --------------------------------------------------------
#
# These return callables ``V(X, Y)`` of the meshgrid arrays, ready to drop into
# :func:`schrodinger.tise2d.solve_2d`.


def separable(Vx: Potential, Vy: Potential) -> Potential2D:
    """Combine two 1-D potentials into a separable ``V(x, y) = Vx(x) + Vy(y)``.

    Anything separable -- an anisotropic oscillator, a well crossed with a
    barrier -- is built this way from the 1-D factories above::

        V = separable(harmonic(omega=1.0), harmonic(omega=2.0))  # anisotropic
    """
    return lambda X, Y: Vx(X) + Vy(Y)


def harmonic_2d(omega: float = 1.0, m: float = 1.0) -> Potential2D:
    """Isotropic 2-D harmonic oscillator, ``V(x, y) = 1/2 m omega^2 (x^2 + y^2)``.

    Its spectrum is ``E = hbar omega (nx + ny + 1)``, so level ``n = nx + ny``
    is ``(n + 1)``-fold degenerate -- the hallmark the tests check.
    """
    return lambda X, Y: 0.5 * m * omega**2 * (X**2 + Y**2)


def box_2d() -> Potential2D:
    """2-D infinite square well / free region, ``V(x, y) = 0``.

    As in the 1-D :func:`free` case, the grid edges act as infinite walls (the
    solver imposes ``psi = 0`` there), so this *is* the rectangular box.
    """
    return lambda X, Y: np.zeros_like(X, dtype=float)
