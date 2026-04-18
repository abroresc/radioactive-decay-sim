import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import chisquare

np.random.seed(42)


def simulate_decay(initial_atoms: int, decay_constant: float, time_steps: int, delta_t: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    decay_probability = decay_constant * delta_t

    if not 0.0 <= decay_probability <= 1.0:
        msg = "Need 0 <= lambda * dt <= 1 for this discrete step model."
        raise ValueError(msg)

    # lambda is in s^-1 if delta_t is in s, so lambda * dt stays dimensionless.
    # For a clean continuum limit we really want lambda * dt << 1, not merely <= 1.
    times = np.arange(time_steps + 1, dtype=float) * delta_t
    survivors = np.empty(time_steps + 1, dtype=int)
    survivors[0] = initial_atoms

    remaining = initial_atoms

    for step in range(1, time_steps + 1):
        # Independent nuclei + fixed hazard rate -> binomial draw each interval.
        decays = np.random.binomial(remaining, decay_probability)
        remaining -= decays
        survivors[step] = remaining

    return times, survivors


def mean_decay_curve(initial_atoms: int, decay_constant: float, times: np.ndarray) -> np.ndarray:
    # Standard textbook result from dN/dt = -lambda N.
    return initial_atoms * np.exp(-decay_constant * times)


def main() -> None:
    initial_atoms = 10_000
    time_steps = 100
    decay_constant = 0.05
    delta_t = 1.0

    times, survivors = simulate_decay(
        initial_atoms=initial_atoms,
        decay_constant=decay_constant,
        time_steps=time_steps,
        delta_t=delta_t,
    )
    theoretical_counts = mean_decay_curve(
        initial_atoms=initial_atoms,
        decay_constant=decay_constant,
        times=times,
    )

    # For chi^2 the totals must match, so compare the histogram of decay events
    # over each interval and keep the final survivors as the last bin.
    observed_decays = survivors[:-1] - survivors[1:]
    expected_decays = theoretical_counts[:-1] - theoretical_counts[1:]
    observed_frequencies = np.append(observed_decays, survivors[-1])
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
        survivors,
        color="tab:blue",
        s=28,
        alpha=0.85,
        label="One stochastic run",
    )
    ax.plot(
        times,
        theoretical_counts,
        color="tab:red",
        linewidth=2.5,
        label=r"Mean law $N(t) = N_0 e^{-\lambda t}$",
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
    ax.set_xlabel(r"Time, $t$ [s]", fontsize=12)
    ax.set_ylabel(r"Undecayed atoms, $N(t)$", fontsize=12)
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
