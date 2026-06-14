"""Smoke tests for the new 2-D plotting helpers.

The Agg backend makes these headless-safe; we only check that the figures are
built with the expected structure (and that the heatmap shows the density we
asked for), not that they look a particular way."""

import numpy as np

from schrodinger import build_grid_2d, potentials, solve_2d
from schrodinger.plotting import plot_density_2d, plot_eigenstates_2d, plt


def _small_states(k=4):
    x, y, _, _ = build_grid_2d(-5.0, 5.0, 31, -5.0, 5.0, 31)
    return solve_2d(x, y, potentials.harmonic_2d(), k=k)


def test_plot_density_2d_shows_requested_density():
    states = _small_states(k=2)
    fig, ax = plot_density_2d(states, n=1)
    # imshow stores the transposed density; recover it and compare.
    shown = ax.images[0].get_array()
    assert np.allclose(np.asarray(shown).T, states.probability_density(1))
    plt.close(fig)


def test_plot_eigenstates_2d_grid_layout():
    states = _small_states(k=4)
    fig, axes = plot_eigenstates_2d(states, n_states=4, ncols=3)
    # 4 states over 3 columns -> 2 rows; the 5th and 6th cells are blank.
    assert axes.shape == (2, 3)
    assert sum(ax.has_data() for ax in axes.flat) == 4
    plt.close(fig)
