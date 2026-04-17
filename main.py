"""Stochastic modeling of radioactive decay.

This script simulates the decay of an initially pure radioactive sample
using a discrete-time stochastic process. At each time step, each
undecayed nucleus has an independent probability of decaying,

    P(decay in dt) = lambda * dt,

which is appropriate for sufficiently small time steps. The number of
decays in a step is therefore binomially distributed, and the ensemble
average approaches the analytical law

    N(t) = N0 * exp(-lambda * t).

The script compares one stochastic realization against the analytical
prediction, performs a chi-squared goodness-of-fit test, and visualizes
both curves.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import chisquare

np.random.seed(42)


def simulate_radioactive_decay(
    initial_atoms: int,
    decay_constant: float,
    time_steps: int,
    delta_t: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate radioactive decay with a binomial stochastic model.

    The number of nuclei that decay in each interval is sampled from a
    binomial distribution with parameters ``n = N_remaining`` and
    ``p = lambda * dt``. This is the discrete stochastic analogue of the
    exponential decay law for independent nuclei.

    Args:
        initial_atoms: Initial number of undecayed nuclei, N0.
        decay_constant: Decay constant, lambda.
        time_steps: Number of discrete time intervals to simulate.
        delta_t: Duration of each time interval.
    Returns:
        A tuple containing:
        - times: Array of time coordinates from 0 to ``time_steps``.
        - stochastic_counts: Number of undecayed nuclei at each time.
    """
    decay_probability = decay_constant * delta_t

    if not 0.0 <= decay_probability <= 1.0:
        msg = "Decay probability lambda * dt must lie in [0, 1]."
        raise ValueError(msg)

    times = np.arange(time_steps + 1, dtype=float) * delta_t
    stochastic_counts = np.empty(time_steps + 1, dtype=int)
    stochastic_counts[0] = initial_atoms

    remaining_atoms = initial_atoms

    for step in range(1, time_steps + 1):
        decays = np.random.binomial(remaining_atoms, decay_probability)
        remaining_atoms -= decays
        stochastic_counts[step] = remaining_atoms

    return times, stochastic_counts


def analytical_decay(
    initial_atoms: int,
    decay_constant: float,
    times: np.ndarray,
) -> np.ndarray:
    """Return the analytical expectation for radioactive decay.

    For a constant decay rate, the continuum solution of

        dN/dt = -lambda * N

    is

        N(t) = N0 * exp(-lambda * t).

    Args:
        initial_atoms: Initial number of undecayed nuclei, N0.
        decay_constant: Decay constant, lambda.
        times: Time coordinates at which to evaluate the solution.

    Returns:
        Expected number of undecayed nuclei at each time.
    """
    return initial_atoms * np.exp(-decay_constant * times)


def main() -> None:
    """Run the simulation, statistical test, and visualization."""
    initial_atoms = 10_000
    time_steps = 100
    decay_constant = 0.05
    delta_t = 1.0

    times, stochastic_counts = simulate_radioactive_decay(
        initial_atoms=initial_atoms,
        decay_constant=decay_constant,
        time_steps=time_steps,
        delta_t=delta_t,
    )
    theoretical_counts = analytical_decay(
        initial_atoms=initial_atoms,
        decay_constant=decay_constant,
        times=times,
    )

    # Compare decay-event frequencies rather than raw N(t) values.
    # The first 100 bins are decays in each step, and the last bin is the
    # surviving population. This guarantees matched totals for chisquare.
    observed_decays = stochastic_counts[:-1] - stochastic_counts[1:]
    expected_decays = theoretical_counts[:-1] - theoretical_counts[1:]
    observed_frequencies = np.append(observed_decays, stochastic_counts[-1])
    expected_frequencies = np.append(expected_decays, theoretical_counts[-1])

    chi_squared_statistic, p_value = chisquare(
        f_obs=observed_frequencies,
        f_exp=expected_frequencies,
    )

    print(f"Chi-squared statistic: {chi_squared_statistic:.6f}")
    print(f"p-value: {p_value:.6f}")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        times,
        stochastic_counts,
        color="tab:blue",
        s=28,
        alpha=0.85,
        label="Stochastic simulation",
    )
    ax.plot(
        times,
        theoretical_counts,
        color="tab:red",
        linewidth=2.5,
        label=r"Theoretical $N(t) = N_0 e^{-\lambda t}$",
    )

    ax.text(
        0.62,
        0.90,
        (
            rf"$\chi^2 = {chi_squared_statistic:.2f}$" "\n"
            rf"$p = {p_value:.4f}$"
        ),
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.7",
            "alpha": 0.9,
        },
    )

    ax.set_title(r"Stochastic Decay Simulation: $N=10,000$", fontsize=14)
    ax.set_xlabel(r"Time, $t$", fontsize=12)
    ax.set_ylabel(r"Undecayed Atoms, $N(t)$", fontsize=12)
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
