# Stochastic Modeling of Radioactive Decay

## Abstract

This project presents a Monte Carlo simulation of radioactive decay using
the Binomial distribution. Starting from an initial population of unstable
nuclei, the code models the number of atoms that decay during each
discrete time step and compares the stochastic trajectory against the
analytical exponential decay law.

## Theory

Radioactive decay is governed by the first-order differential equation

$$
\frac{dN}{dt} = -\lambda N,
$$

where $N(t)$ is the number of undecayed nuclei at time $t$ and $\lambda$
is the decay constant.

Solving this equation gives the standard exponential decay law

$$
N(t) = N_0 e^{-\lambda t},
$$

where $N_0$ is the initial number of nuclei.

In the stochastic formulation used here, each undecayed nucleus has an
independent probability of decaying during a time interval $\Delta t$:

$$
P(\text{decay in } \Delta t) = \lambda \Delta t.
$$

The number of decays in each step is therefore sampled from a Binomial
distribution, which provides a discrete Monte Carlo realization of the
underlying decay process.

## Statistical Validation

To verify that the stochastic simulation is consistent with the expected
theoretical behavior, the project applies a Chi-squared goodness-of-fit
test. The test compares the observed decay-event frequencies from the
simulation with the expected frequencies derived from the analytical
solution, and reports both the Chi-squared statistic and the p-value.

## Usage

Install the required Python packages:

```bash
pip install numpy scipy matplotlib
```

Run the simulation with:

```bash
python3 main.py
```

The script prints the Chi-squared statistic and p-value to the console and
displays a plot of the stochastic decay data together with the theoretical
curve.
