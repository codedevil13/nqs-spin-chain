# nqs-spin-chain

![CI](https://github.com/codedevil13/nqs-spin-chain/actions/workflows/ci.yml/badge.svg)

Neural quantum states (NQS) for small spin systems, checked against exact diagonalisation, plus a test on a combinatorial optimisation problem (the travelling salesperson problem as a QUBO).

This is a work in progress and a learning project. It is clean-room: public tools, public formulations, my own code. The honest summary of what it shows is in [Results](#results) and [Limitations](#limitations).

## What it does

- **Exact answer key.** Transverse-field Ising chain (TFIM) by exact diagonalisation in NumPy, a JAX version, and the closed-form free-fermion energy.
- **Generic Hamiltonians.** Any Hamiltonian given as a Qiskit `SparsePauliOp` is turned into a "connected configurations" function, so the same variational code runs on TFIM, Heisenberg or a QUBO. Checked against Qiskit's own matrices, including a term with a Y operator.
- **Two wavefunctions.** A restricted Boltzmann machine (RBM) and an autoregressive transformer (causal attention, exact independent samples, normalised by construction).
- **Variational Monte Carlo.** Local energy, the covariance gradient, exact enumeration for small chains, Metropolis sampling, and exact autoregressive sampling.
- **Three optimisers.** Gradient descent, Adam (optax), and stochastic reconfiguration (SR).
- **TSP as a QUBO**, a free-energy annealing method that uses the transformer, and simple classical baselines (simulated annealing, random search). Tours are drawn with networkx.

## Results

All numbers are single runs (one seed). They show shapes, not precise rates.

### The optimiser matters more than the network

TFIM ring, N = 6 at the critical point (J = h = 1), RBM, exact gradient, 400 steps. Relative error against exact diagonalisation:

| optimiser | error at step 400 |
|---|---|
| gradient descent | 8e-4 |
| Adam | 7e-5 |
| stochastic reconfiguration | 9e-7 |

![Optimisers](docs/figures/optimisers_n6.png)

Gradient descent sits on a plateau because some parameters change the state much more than others. SR rescales the step with the quantum geometric tensor and removes the plateau. The 1e-6 level in 32-bit floats is a precision limit: a 64-bit run kept falling (1.6e-7).

### Sampling

With Metropolis sampling the energy and gradient are estimates. Samples follow the exact distribution (total variation distance below 0.02 in the tests), and the Monte Carlo error bar shrinks as the state approaches the ground state, as the zero-variance principle says it should.

![Sampling](docs/figures/sampling_n6.png)

### Transformer versus RBM

![Transformer](docs/figures/transformer_n8.png)

At these sizes the transformer is not better than the RBM. For N = 10 (exact enumeration) the RBM with SR reached a relative error of 2.2e-5 in about half a second, the transformer with Adam 1.1e-4 in about 24 seconds. The 1D Ising chain is easy for an RBM. The reasons to build the transformer anyway are exact sampling (no Markov chain, no burn-in) and a route to harder models. That second part is not tested here.

### Travelling salesperson problem

A tour of `n` cities is encoded in `(n-1)^2` bits (city 0 fixed, `x[c,t] = 1` if city `c` is visited at time `t`) with penalty terms for the constraints. The QUBO is checked against brute force: every tour has QUBO energy equal to its length, and the global minimum over all bit vectors is the optimal tour.

The Hamiltonian is diagonal, so this is classical variational optimisation. Plain energy minimisation collapses onto the first decent configuration, so the transformer is trained on the free energy `<E> + T <log p>` with `T` annealed to zero (variational neural annealing).

![Optimal tour and the tour found by the network](docs/figures/tsp_tour_5cities.png)

Same budget of energy evaluations for each method (about 256,000), random Euclidean instances, "found" means the best energy ever sampled equals the optimum:

| cities | bits | instances | neural annealer | simulated annealing | random search |
|---|---|---|---|---|---|
| 5 | 16 | 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| 6 | 25 | 6 | 6 / 6 | 6 / 6 | 0 / 6 |
| 7 | 36 | 4 | 4 / 4 | 4 / 4 | 0 / 4 |

The network does learn the structure of the problem, since random search fails at 6 and 7 cities. But plain simulated annealing solves every instance too, in about a second against 40 to 65 seconds for the network. These instances are small (at most 720 valid tours), so they do not separate the methods.

### A failure case

In most runs the best tour is found in the middle of the run, and then the distribution collapses onto an invalid assignment as the temperature reaches zero (5 of 6 instances at 6 cities, 3 of 4 at 7). The best sample ever seen is still optimal, but the final state is useless.

![Collapse](docs/figures/tsp_collapse.png)

One run with a 3 times slower anneal (1500 steps, smaller learning rate) on one 6-city instance ended on valid tours. That is a hint, not a result.

## Limitations

- Physics: only the 1D TFIM, up to N = 10 with exact enumeration. The amplitudes are real and positive (no sign structure), no symmetries are built in, and nothing here touches a hard many-body problem.
- Scaling: the sequence length of the transformer is `(n-1)^2` bits for `n` cities, and sampling one configuration takes that many sequential passes. Measured: about 40 s per instance at 6 cities and 65 s at 7. I have not measured 10 cities. Simulated annealing does not have this problem.
- The TSP instances are small and easy, and the neural annealer is not competitive with simulated annealing on them. Only one neural seed per instance, and little tuning of the penalty, learning rate or schedule.
- The collapse at low temperature is not fixed.

Next steps I would take: a sign or phase output for models like Heisenberg, a cached sampler, a permutation-aware encoding for tours (n choices per step instead of n^2 bits), and a slower or longer anneal with more samples to fix the collapse.

## Verification

94 tests. The ones that carry the weight:

- ED against the analytic free-fermion energy for N = 4, 6, 8 and several fields.
- The Pauli-based Hamiltonian against Qiskit's matrices (TFIM, Heisenberg, and a Y term).
- Local energy against `H @ psi / psi` from the dense matrix.
- Variational principle: the energy of any state is at or above the exact ground energy.
- Zero variance: for the exact ground state the local energy is the same on every configuration.
- The covariance gradient against autodiff of the exact energy, and the free-energy gradient against autodiff of the exact free energy.
- Transformer: normalised (`sum |psi|^2 = 1`), causal (outputs at site i do not change when later spins change), and samples follow the exact distribution.
- Adam against the textbook formula written out in NumPy.
- TSP QUBO against brute force.

## Run it

Developed on Python 3.14, the version CI uses.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

```bash
python scripts/plot_optimisers.py     # figures land in docs/figures/
python scripts/plot_tsp.py 5 0        # optimal tour next to the network's tour
python scripts/tsp_experiment.py 6 6  # the comparison table, 6 cities, 6 instances
scripts/make_figures.sh               # all figures, about 10 minutes on a CPU
```

With Docker:

```bash
docker build -t nqs-spin-chain .
docker run --rm nqs-spin-chain          # runs the tests
```

## Layout

| file | what it holds |
|---|---|
| `src/nqs/ed.py`, `jed.py` | exact diagonalisation (NumPy, JAX) |
| `src/nqs/hamiltonian.py` | `SparsePauliOp` to "connected configurations" |
| `src/nqs/rbm.py`, `transformer.py` | the two wavefunctions (the transformer also samples exactly) |
| `src/nqs/vmc.py` | configurations, local energy, exact energy |
| `src/nqs/train.py`, `optim.py` | gradients, gradient descent, Adam, SR |
| `src/nqs/sampling.py` | Metropolis chains, sampled energy and gradient, sampled training |
| `src/nqs/qubo.py`, `anneal.py`, `baselines.py` | TSP QUBO, free-energy annealing, classical baselines |
| `src/nqs/plotting.py` | tours with networkx |
| `scripts/` | figures and the TSP comparison |

## Use of AI tools

I used Claude (Claude Code) throughout, as a tutor and a pair programmer. I wrote the exact diagonalisation (`ed.py`) and the first RBM and its tests myself. Most of the rest of the code, the tests and the figure scripts were written by Claude with me directing, reviewing and running them. Every numerical claim in this README comes from a run of the code in this repository, and the tests were written to catch the mistakes I could think of (the Y-operator phase, the causal mask and the gradient formulas were all checked against an independent calculation).

## References

- G. Carleo and M. Troyer, Solving the quantum many-body problem with artificial neural networks, Science 355, 602 (2017).
- O. Sharir, Y. Levine, N. Wies, G. Carleo and A. Shashua, Deep autoregressive models for the efficient variational simulation of many-body quantum systems, Phys. Rev. Lett. 124, 020503 (2020).
- L. L. Viteritti, R. Rende and F. Becca, Transformer variational wave functions for frustrated quantum spin systems, Phys. Rev. Lett. 130, 236401 (2023).
- S. Sorella, Generalized Lanczos algorithm for variational quantum Monte Carlo, Phys. Rev. B 64, 024512 (2001). Stochastic reconfiguration originates in S. Sorella, Phys. Rev. Lett. 80, 4558 (1998).
- D. Wu, L. Wang and P. Zhang, Solving statistical mechanics using variational autoregressive networks, Phys. Rev. Lett. 122, 080602 (2019).
- M. Hibat-Allah, E. M. Inack, R. Wiersema, R. G. Melko and J. Carrasquilla, Variational neural annealing, Nat. Mach. Intell. 3, 952 (2021).
- A. Lucas, Ising formulations of many NP problems, Front. Phys. 2, 5 (2014).
- D. P. Kingma and J. Ba, Adam: a method for stochastic optimization, ICLR 2015 (arXiv:1412.6980).
- A. Vaswani et al., Attention is all you need, NeurIPS 2017 (arXiv:1706.03762).
