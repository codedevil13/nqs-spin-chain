# nqs-spin-chain

![CI](https://github.com/codedevil13/nqs-spin-chain/actions/workflows/ci.yml/badge.svg)

Neural quantum states (NQS) for small spin systems, checked against exact diagonalisation, plus a test on a combinatorial optimisation problem (the travelling salesperson problem as a QUBO).

This is a work in progress and a learning project. It is clean-room: public tools, public formulations, my own code. What it shows, and what it does not show, is in [Results](#results) and [Limitations](#limitations).

## The toolkit

| Component | What it provides | Code | Checked against |
|---|---|---|---|
| **Hamiltonians** | Any Hamiltonian given as a Qiskit `SparsePauliOp` [1] becomes a function `connected(s)` that returns the configurations `H` connects to `s` and the matrix elements. Ready-made: transverse-field Ising chain [2], Heisenberg and J1-J2 chain, the travelling salesperson problem as a QUBO [3]. | `hamiltonian.py`, `qubo.py` | Qiskit's matrices (including a Y term); closed-form energies |
| **Exact references** | Dense ED, sparse Lanczos ED [4] (Ising up to N of about 20; Heisenberg and J1-J2 in the Sz = 0 sector), the free-fermion energy [5, 2]; DMRG for larger rings [6, 7], optional. | `ed.py`, `jed.py`, `sparse_ed.py`, `scripts/dmrg_reference.py` | each other; the four-site ring and the Majumdar-Ghosh point [8] |
| **Wavefunctions** | Restricted Boltzmann machine [9]; autoregressive transformer [10, 11, 12] with layer norm [13], GELU [14], residual connections [15], and learned absolute or relative positions [16, 17]. | `rbm.py`, `transformer.py` | normalisation, causality, samples against the exact distribution |
| **Variational Monte Carlo** | Local energy, covariance gradient, exact enumeration (small N) and sampled estimates with error bars from independent chains [18]. | `vmc.py`, `train.py`, `sampling.py` | autodiff of the exact energy; zero variance for the exact state |
| **Samplers** | Metropolis with single flips or Sz-conserving swaps [19, 20]; exact autoregressive sampling. | `sampling.py`, `transformer.py` | exact distribution (total variation distance) |
| **Optimisers** | Gradient descent, Adam [21], stochastic reconfiguration [22, 23] (natural gradient [24]). | `optim.py` | textbook Adam in NumPy; the SR linear system |
| **Sign handling** | Marshall sign rotation for the antiferromagnetic Heisenberg chain [25, 26]. | `hamiltonian.py` | sign of the exact ground state; spectrum unchanged |
| **Observables** | Energy, `<X>`, `<mz^2>`, correlations, half-chain entanglement entropy [27]. | `observables.py`, `entanglement.py` | sparse ED; product, GHZ and Bell states |
| **Classical optimisation** | Free-energy annealing with the transformer [28, 29], simulated annealing [30], random search. | `anneal.py`, `baselines.py` | brute force |

Built on JAX [31], Optax [32], NumPy [33], SciPy [34], Qiskit [1], NetworkX [35] and Matplotlib [36]; TeNPy [7] for the optional DMRG reference.

### How the pieces fit

```
Pauli list ──► connected(s) ──────────────┐
                                          ▼
log_psi (RBM or transformer) ──► local_energy ──► energy and covariance gradient ──► optimiser ──► new parameters
        ▲                                   ▲                                          (GD, Adam, SR)      │
        │                                   │                                                               │
        └── samples from |psi|^2 (Metropolis or exact autoregressive) ◄──────────────────────────────────────┘
```

Any `log_psi(params, s)` and any `connected(s)` can be combined: the variational code does not depend on the model or on the network.

### Quick start

Train an RBM on a 6-site transverse-field Ising ring with exact gradients and stochastic reconfiguration, and compare with exact diagonalisation:

```python
import jax

from nqs import ed, optim
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.train import train

n = 6
connected = connected_from_pauli(tfim_pauli(n, 1.0, 1.0))        # H as a function of a configuration
params = init_params(jax.random.PRNGKey(0), n, n, scale=0.05)     # RBM with n hidden units
params, history = train(log_psi, params, n, connected, n_steps=200, optimizer=optim.sr(0.1))
e0 = ed.ground_energy(n, 1.0, 1.0)                                # exact reference
print("relative error:", (history["energy"][-1] - e0) / abs(e0))  # about 2e-6
```

The Heisenberg chain on 12 sites, with Monte Carlo sampling, swap moves that keep Sz = 0, and the Marshall sign rotation:

```python
import jax

from nqs import optim, sparse_ed
from nqs.hamiltonian import connected_from_pauli, j1j2_pauli, marshall_rotated
from nqs.rbm import init_params, log_psi
from nqs.sampling import train_sampled

n, j2 = 12, 0.0
connected = marshall_rotated(connected_from_pauli(j1j2_pauli(n, 1.0, j2)))
params = init_params(jax.random.PRNGKey(0), n, 2 * n, scale=0.05)
params, history = train_sampled(log_psi, params, n, connected, jax.random.PRNGKey(1), n_steps=300,
                                optimizer=optim.sr(0.02, 1e-3), move="swap")
e0, _, _ = sparse_ed.ground_state_j1j2_sz0(n, 1.0, j2)           # exact, Sz = 0 sector
print("relative error:", (history["energy"][-1] - e0) / abs(e0))  # a sampled energy: about 1e-4 scatter
```

## Results

Unless a seed count is given, numbers are single runs (one seed). They show shapes, not precise rates.

### The optimiser matters more than the network

TFIM ring, N = 6 at the critical point (J = h = 1), RBM, exact gradient, 400 steps. Relative error against exact diagonalisation:

| optimiser | error at step 400 |
|---|---|
| gradient descent | 8e-4 |
| Adam | 7e-5 |
| stochastic reconfiguration | 9e-7 |

![Optimisers](docs/figures/optimisers_n6.png)

Gradient descent sits on a plateau because some parameters change the state much more than others. SR rescales the step with the quantum geometric tensor and removes the plateau. The 1e-6 level in 32-bit floats is a precision limit: a 64-bit run kept falling (1.6e-7). Data: `results/optimisers_n6.json`, `results/exp_precision_n6.json` (scripts `plot_optimisers.py`, `exp_precision.py`).

### Sampling

With Metropolis sampling the energy and gradient are estimates. Samples follow the exact distribution (total variation distance below 0.02 in the tests), and the Monte Carlo error bar shrinks as the state approaches the ground state, as the zero-variance principle says it should. With 512 samples per step the error bar of the energy falls from 0.098 at the first step to 0.0062 at the last step (600 steps), and with 4096 samples per step from 0.031 to 0.0027. Data: `results/sampling_n6.json` (`scripts/plot_sampling.py`).

![Sampling](docs/figures/sampling_n6.png)

### Transformer versus RBM

![Transformer](docs/figures/transformer_n8.png)

At these sizes the transformer is not better than the RBM. For N = 10 (exact enumeration) the RBM with SR reached a relative error of 2.2e-5 in about half a second, the transformer with Adam 1.1e-4 in about 31 seconds (the times include compilation, and the run lengths differ). Data: `results/exp_transformer_vs_rbm_n10.json` (`scripts/exp_transformer_vs_rbm.py`) and, for the N = 8 curves, `results/transformer_n8.json` (`scripts/plot_transformer.py`). The 1D Ising chain is easy for an RBM. The reasons to build the transformer anyway are exact sampling (no Markov chain, no burn-in) and a route to harder models. That second part is not tested here.

### Absolute and relative positions in the transformer

The default transformer adds a learned vector for each site, so its parameters exist only for the chain length it was trained on. The relative option replaces these vectors by a learned attention bias that depends only on the distance between two sites, so the parameter count does not depend on N and the same parameters can be applied to another N. Applying them to another N works mechanically (the distribution stays normalised and causal); how accurate it is after transfer was not tested. The relative option does not make the state exactly translation invariant, since the autoregressive order and the start token single out the left end of the chain.

TFIM ring, N = 8 at the critical point, exact gradient, Adam (learning rate 0.01), 400 steps, 3 seeds. Relative error against exact diagonalisation at the last step. Data: `results/exp_positions_n8.json`.

| positions | parameters | relative error per seed |
|---|---|---|
| absolute | 2402 | 8.6e-5, 7.9e-5, 7.7e-5 |
| relative | 2290 | 6.0e-4, 1.7e-3, 1.0e-3 |

In this setting the relative option is less accurate than the absolute one. Only one chain length, one optimiser and one training length were tried, so this says nothing about other settings or about transfer between chain lengths.

### Field scan across the Ising transition

RBM at N = 12, 16 and 20 (11 fields from h = 0.4 to 2.0, 3 seeds, 250 SR steps) and the transformer at N = 12 (6 fields) and N = 16 (3 fields), 1 seed, 150 steps. Every field is trained from scratch and compared with sparse exact diagonalisation. The energy is the mean local energy; `<X>` and `<mz^2>` come from 256 x 4000 samples (RBM) or 128 x 1000 (transformer). Full table with error bars: `results/physics_scan_table.md`.

- **Energy (RBM):** relative error from about 3e-7 at h = 2.0 up to 1.9e-4. The largest values are at h = 0.4 (7.2e-5 at N = 12, 1.4e-4 at N = 16, 1.9e-4 at N = 20). At h = 1 it is 4.4e-5, 6.6e-5 and 6.6e-5.
- **`<X>` and `<mz^2>` (RBM):** the largest seed-averaged differences from ED are 2.1e-3 and 1.5e-3 at N = 12, 4.3e-3 and 4.5e-3 at N = 16, 3.6e-3 and 7.9e-3 at N = 20. Counting each of the 33 (field, seed) points, the difference exceeds 3 error bars at 5 (`<X>`) and 6 (`<mz^2>`) points for N = 12, at 10 and 15 points for N = 16, and at 17 and 21 points for N = 20, so at N = 20 many of these differences are errors of the trained states, not just sampling noise.
- **Transformer:** relative energy error 6.8e-5 at h = 1 for N = 12 and 8.7e-5 for N = 16. The largest value seen is 1.1e-4 (h = 0.6, N = 16).

![Field scan](docs/figures/physics_errors.png)

The correlation plot is `docs/figures/physics_correlations.png`.

### Entanglement entropy

Half-chain von Neumann entropy `S1` of the trained RBM, computed from its full amplitude vector, against ED (N = 12 and 16 with 3 seeds, N = 20 with 2 seeds, 250 steps). Table: `results/exp_entanglement_table.md`, figure: `docs/figures/exp_entanglement.png`.

- In the ordered phase the RBM underestimates `S1` at N = 12 and 16. Seed-averaged differences (RBM minus ED) at N = 12: -0.023 (h = 0.4), -0.020 (h = 0.6), -0.007 (h = 0.8). At N = 16: -0.006, -0.027, -0.014. Single seeds go as low as -0.050 (N = 12) and -0.065 (N = 16).
- At N = 20 (2 seeds) the differences are between -0.004 and +0.005 for h up to 1, and change sign.
- For h of 1 and above the difference is at most 0.0023 in size (N = 20, h = 1.05) and about 1e-4 or less from h = 1.5.
- The infidelity 1 - |overlap with ED|, averaged over seeds, is 6.3e-3 (N = 12, h = 0.4) and 6.8e-3 (N = 16, h = 0.6), against 1.1e-4 to 2.8e-4 at h = 1.

### Capacity versus training length

RBM at N = 20, h = 1, with 1, 2 and 4 times N hidden units, 2 seeds, SR, measured at 250, 1000 and 2000 steps of one continuous run. Relative error against ED (mean of the 2 seeds; the error bar of each measurement is 1.4e-6 to 4.4e-6). Table: `results/exp_capacity_table.md`, figure: `docs/figures/exp_capacity.png`.

| hidden units / N | parameters | 250 steps | 1000 steps | 2000 steps |
|---|---|---|---|---|
| 1 | 440 | 6.1e-5 | 5.1e-5 | 4.8e-5 |
| 2 | 860 | 3.7e-5 | 1.5e-5 | 1.1e-5 |
| 4 | 1700 | 2.6e-5 | 8.1e-6 | 5.6e-6 |

At 2000 steps, going from 1 to 4 times N hidden units lowers the error by about a factor of 9. With 1 times N hidden units, going from 250 to 2000 steps lowers it by about 20%.

### Heisenberg and J1-J2 chains

Antiferromagnetic Heisenberg ring with a next-nearest-neighbour coupling J2 (J1 = 1). RBM with 2N hidden units, stochastic reconfiguration (step 0.02, regularisation 1e-3), 400 steps, 64 chains x 32 samples per step, Metropolis with swap moves that keep Sz = 0, 3 seeds per point. The energy is the mean local energy over 128 chains x 2000 samples, compared with exact diagonalisation in the Sz = 0 sector. Energies are in Pauli units (s.s = XX + YY + ZZ, four times the usual spin-1/2 S.S). The network is real and positive. The Hamiltonian is rotated by the Marshall sign, (-1) to the number of up spins on odd sites, so that a positive amplitude describes the ground state when the Marshall sign rule holds. A run is marked collapsed when the chains freeze (acceptance below 0.02). Data: `results/heisenberg_rbm_n12.json`, `results/heisenberg_rbm_n16.json`; table: `results/heisenberg_rbm_table.md`.

| N | J2/J1 | Marshall-sign weight of the exact state (- : no exact state) | seeds | collapsed | relative error (mean of the others) | min | max |
|---|---|---|---|---|---|---|---|
| 12 | 0.0 | 1.000000 | 3 | 0 | +1.7e-05 | +8.0e-06 | +2.4e-05 |
| 12 | 0.2 | 1.000000 | 3 | 0 | +3.9e-05 | +3.1e-05 | +4.9e-05 |
| 12 | 0.4 | 0.999884 | 3 | 0 | +3.1e-04 | +2.8e-04 | +3.5e-04 |
| 12 | 0.5 | 1.000000 | 3 | 0 | +2.1e-04 | +2.0e-04 | +2.4e-04 |
| 12 | 0.6 | 0.874641 | 3 | 0 | +2.2e-02 | +2.1e-02 | +2.2e-02 |
| 12 | 0.8 | 0.679795 | 3 | 1 | +1.1e-01 | +1.0e-01 | +1.1e-01 |
| 16 | 0.0 | 1.000000 | 3 | 0 | +4.7e-05 | +2.8e-05 | +6.1e-05 |
| 16 | 0.2 | 1.000000 | 3 | 0 | +6.9e-05 | +6.7e-05 | +7.1e-05 |
| 16 | 0.4 | 0.999835 | 3 | 0 | +5.5e-04 | +5.5e-04 | +5.5e-04 |
| 16 | 0.5 | 0.677536 | 3 | 0 | +7.2e-04 | +6.9e-04 | +7.6e-04 |
| 16 | 0.6 | 0.880766 | 3 | 0 | +1.7e-02 | +1.7e-02 | +1.8e-02 |
| 24 | 0.0 | - | 3 | 0 | +7.0e-05 | +5.8e-05 | +8.8e-05 |
| 32 | 0.0 | - | 3 | 0 | +1.2e-04 | +1.0e-04 | +1.3e-04 |

![Heisenberg and J1-J2](docs/figures/heisenberg_marshall.png)

- At J2 = 0 the relative error is 1.7e-5 (N = 12) and 4.7e-5 (N = 16), mean of 3 seeds.
- The error grows with J2. At N = 12 it is 3.9e-5 (J2 = 0.2), 3.1e-4 (0.4) and 2.1e-4 (0.5); at N = 16 it is 6.9e-5, 5.5e-4 and 7.2e-4.
- At J2 = 0.6 it is 2.2e-2 (N = 12) and 1.7e-2 (N = 16). At J2 = 0.8 (N = 12 only) it is 1.1e-1 for the two runs that did not collapse; the third run froze onto one configuration and is excluded from the mean.
- Larger sizes against DMRG (J2 = 0 only): the relative error is 7.0e-5 at N = 24 and 1.2e-4 at N = 32 (3 seeds each; ranges 5.8e-5 to 8.8e-5 and 1.0e-4 to 1.3e-4). Together with N = 12 (1.7e-5) and N = 16 (4.7e-5), the error at J2 = 0 grows with N for 2N hidden units and 400 steps. The DMRG references (periodic ring, `scripts/dmrg_reference.py`, optional dependency `physics-tenpy`, results in `results/dmrg_heisenberg_n*.json`) change by 4.3e-7 (N = 24) and 1.0e-6 (N = 32) between two bond dimensions, and agree with ED at N = 16 to better than 1e-8. A run takes about 90 s (N = 24) and 170 s (N = 32) on the CPU.
- In the exact ground state, the share of probability weight with the Marshall sign is 1.000000 at J2 = 0 and 0.2, and 0.9998 at J2 = 0.4 (N = 12 and 16). It is lower from J2 = 0.6. Near J2 = 0.5 the ground state is degenerate and the value depends on which ground state the eigensolver returns (N = 12 gives 1.000000, N = 16 gives 0.6775, and an earlier call at N = 16 gave 0.8973), so the values at J2 = 0.5 are not reliable.

These runs do not show why the error grows with J2: the sign rule failing is consistent with the pattern, but the network size, the training length and the optimiser were not varied, and no network with a learned sign was tried. N = 16 stops at J2 = 0.6, and there is one hyperparameter setting. In exploratory runs with a larger step (0.05), one run at J2 = 0.6 collapsed near the end of training; the scripted runs use 0.02.

### Travelling salesperson problem

A tour of `n` cities is encoded in `(n-1)^2` bits (city 0 fixed, `x[c,t] = 1` if city `c` is visited at time `t`) with penalty terms for the constraints. The QUBO is checked against brute force: every tour has QUBO energy equal to its length, and the global minimum over all bit vectors is the optimal tour.

The Hamiltonian is diagonal, so this is classical variational optimisation. Plain energy minimisation collapses onto the first decent configuration, so the transformer is trained on the free energy `<E> + T <log p>` with `T` annealed to zero (variational neural annealing).

![Optimal tour and the tour found by the network](docs/figures/tsp_tour_5cities.png)

Same budget of energy evaluations for each method (about 256,000), random Euclidean instances, "found" means the best energy ever sampled is at most the optimum plus 1e-6 (a few saved gaps are about -1e-6, which is 32-bit rounding):

| cities | bits | instances | neural annealer | simulated annealing | random search |
|---|---|---|---|---|---|
| 5 | 16 | 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| 6 | 25 | 6 | 6 / 6 | 6 / 6 | 0 / 6 |
| 7 | 36 | 4 | 4 / 4 | 4 / 4 | 0 / 4 |

The network does learn the structure of the problem, since random search fails at 6 and 7 cities. But plain simulated annealing solves every instance too, in 0.5 to 0.6 s per instance, against 22 s (5 cities), 45 s (6 cities) and 73 s (7 cities) for the network (means per instance, from `results/tsp_*cities.json`, on the laptop CPU with other jobs running on other cores). These instances are small (at most 720 valid tours), so they do not separate the methods.

### A failure case

In most runs the best tour is found in the middle of the run, and then the distribution collapses onto an invalid assignment as the temperature reaches zero (5 of 6 instances at 6 cities, 3 of 4 at 7). The best sample ever seen is still optimal, but the final state is useless.

![Collapse](docs/figures/tsp_collapse.png)

In the run of the figure (6 cities, seed 0, 500 steps), the fraction of valid tours reaches 0.93 at step 405 and is 0 at the last step. Data: `results/tsp_collapse_6cities_seed0.json` (`scripts/plot_failure.py`); the counts above come from `results/tsp_*cities.json`.

## Where each result comes from

Every number in the Results section comes from a file in `results/`, written by the script named here.

| Result | Script | Data |
|---|---|---|
| Optimisers, N = 6 | `scripts/plot_optimisers.py` | `results/optimisers_n6.json` |
| 32 bit against 64 bit | `scripts/exp_precision.py` | `results/exp_precision_n6.json` |
| Sampling, N = 6 | `scripts/plot_sampling.py` | `results/sampling_n6.json` |
| RBM and transformer, N = 8 curves | `scripts/plot_transformer.py` | `results/transformer_n8.json` |
| RBM and transformer, N = 10 | `scripts/exp_transformer_vs_rbm.py` | `results/exp_transformer_vs_rbm_n10.json` |
| Absolute and relative positions | `scripts/exp_positions.py` | `results/exp_positions_n8.json` |
| Field scan across the Ising transition | `scripts/physics_scan.py`, `scripts/plot_physics.py` | `results/physics_scan_*.json`, `results/physics_scan_table.md` |
| Entanglement entropy | `scripts/exp_entanglement.py` | `results/exp_entanglement_*.json`, `results/exp_entanglement_table.md` |
| Capacity against training length | `scripts/exp_capacity.py` | `results/exp_capacity_*.json`, `results/exp_capacity_table.md` |
| Heisenberg and J1-J2, N = 12 to 32 | `scripts/heisenberg_scan.py`, `scripts/plot_heisenberg.py` | `results/heisenberg_rbm_n*.json`, `results/heisenberg_rbm_table.md` |
| DMRG references | `scripts/dmrg_reference.py` | `results/dmrg_heisenberg_n*.json` |
| TSP comparison | `scripts/tsp_experiment.py` | `results/tsp_*cities.json` |
| TSP collapse | `scripts/plot_failure.py` | `results/tsp_collapse_6cities_seed0.json` |

## Limitations

- Physics: the 1D TFIM up to N = 20 (the largest ED reference) and the Heisenberg and J1-J2 ring up to N = 16 (and N = 24 and 32 at J2 = 0, against DMRG). The amplitudes are real and positive. For Heisenberg and J1-J2 the sign comes from the Marshall rule through a rotation of the Hamiltonian, which is not exact with frustration, and there is no learned sign yet. No symmetries are built in, and nothing here touches a hard many-body problem.
- Statistics: the Heisenberg runs use 3 seeds, one network size and one training length. The scan and entropy results use 2 to 3 seeds for the RBM and 1 seed for the transformer, with training lengths that differ between the two. They show trends at small sizes, not a scaling law, and the errors of the trained states in `<X>` and `<mz^2>` are larger than their Monte Carlo error bars at many points (see the scan table).
- Scaling: the sequence length of the transformer is `(n-1)^2` bits for `n` cities, and sampling one configuration takes that many sequential passes. Measured: 45 s per instance at 6 cities and 73 s at 7 (mean over instances). I have not measured 10 cities. Simulated annealing does not have this problem.
- The TSP instances are small and easy, and the neural annealer is not competitive with simulated annealing on them. Only one neural seed per instance, and little tuning of the penalty, learning rate or schedule.
- The collapse at low temperature is not fixed.

Next steps I would take: a learned sign or phase output for frustrated models (J2 above about 0.5), a cached sampler, a permutation-aware encoding for tours (n choices per step instead of n^2 bits), and a slower or longer anneal with more samples, to test whether the collapse can be avoided.

## Verification

142 tests. The ones that carry the weight:

- ED against the analytic free-fermion energy for N = 4, 6, 8 and several fields.
- The Pauli-based Hamiltonian against Qiskit's matrices (TFIM, Heisenberg, and a Y term).
- Local energy against `H @ psi / psi` from the dense matrix.
- Variational principle: the energy of any state is at or above the exact ground energy.
- Zero variance: for the exact ground state the local energy is the same on every configuration.
- The covariance gradient against autodiff of the exact energy, and the free-energy gradient against autodiff of the exact free energy.
- Transformer: normalised (`sum |psi|^2 = 1`), causal (outputs at site i do not change when later spins change), and samples follow the exact distribution.
- Adam against the textbook formula written out in NumPy.
- TSP QUBO against brute force.
- Sparse ED against the free-fermion energy at N = 20 (agreement to 1e-9).
- Entanglement entropy against known states: a product state gives 0, a GHZ state gives ln 2, a maximally entangled pair gives ln 2, and a direct eigenvalue computation agrees on a random vector.
- J1-J2 Hamiltonian against Qiskit's matrix, and the Sz = 0 matrix against the matching block of the full matrix.
- Exact energies known in closed form: the four-site Heisenberg ring (-8 in Pauli units) and the Majumdar-Ghosh point (-1.5 N) for N = 6, 8 and 10.
- Marshall sign rule: every amplitude of the Heisenberg ground state carries the sign (-1)^(up spins on odd sites) at N = 8 and 12; the rotated Hamiltonian has the same spectrum and no positive off-diagonal element, and for the exact positive state its local energy is the same on every configuration.
- Swap-move sampler: it conserves Sz, accepts every move for a uniform state, and its samples follow the exact distribution restricted to Sz = 0.
- Relative positions: the bias depends only on the distance, the state stays normalised and causal, it works for another chain length, and sampling needs the chain length given.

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
python scripts/physics_scan.py rbm 16 # field scan against sparse ED (writes results/*.json)
python scripts/exp_capacity.py 2 20 2 # capacity versus training length
python scripts/exp_entanglement.py 12 3 # entanglement scan
python scripts/plot_physics.py        # plots and tables from results/
python scripts/plot_experiments.py
python scripts/exp_positions.py 8 3   # absolute against relative positions
python scripts/heisenberg_scan.py 12 3 0,0.2,0.4,0.5,0.6,0.8   # Heisenberg and J1-J2 against Sz = 0 ED
python scripts/plot_heisenberg.py
pip install physics-tenpy             # optional, only for the DMRG reference
python scripts/dmrg_reference.py 32 200 300   # DMRG reference, then: python scripts/heisenberg_scan.py 32 3 0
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
| `src/nqs/sparse_ed.py` | sparse ED up to N of about 20 (Ising, with exact observables), and the Heisenberg and J1-J2 chains in the Sz = 0 sector |
| `src/nqs/hamiltonian.py` | `SparsePauliOp` to "connected configurations", the J1-J2 Hamiltonian, the Marshall sign rotation |
| `src/nqs/rbm.py`, `transformer.py` | the two wavefunctions (the transformer also samples exactly, with absolute or relative positions) |
| `src/nqs/vmc.py` | configurations, local energy, exact energy |
| `src/nqs/train.py`, `optim.py` | gradients, gradient descent, Adam, SR |
| `src/nqs/sampling.py` | Metropolis chains (single flips or Sz-conserving swaps), sampled energy and gradient, sampled training |
| `src/nqs/qubo.py`, `anneal.py`, `baselines.py` | TSP QUBO, free-energy annealing, classical baselines |
| `src/nqs/observables.py`, `entanglement.py` | observables from samples, half-chain entropy |
| `src/nqs/plotting.py` | tours with networkx |
| `scripts/` | figures, field scan, capacity and entanglement experiments, the TSP comparison |

## Use of AI tools

I wrote the programs with help from Claude (Claude Code), which I used as a tutor and an assistant while learning the method.

## References

Every entry was checked against the DOI registry (Crossref) for journal articles, against the arXiv abstract page for preprints, and against the project's own recommended citation for software. The numbers refer to the toolkit table and the text above.

1. A. Javadi-Abhari, M. Treinish, K. Krsulich et al., Quantum computing with Qiskit (2024), arXiv:2405.08810.
2. P. Pfeuty, The one-dimensional Ising model with a transverse field, Ann. Phys. 57, 79 (1970). doi:10.1016/0003-4916(70)90270-8
3. A. Lucas, Ising formulations of many NP problems, Front. Phys. 2, 5 (2014). doi:10.3389/fphy.2014.00005
4. C. Lanczos, An iteration method for the solution of the eigenvalue problem of linear differential and integral operators, J. Res. Natl. Bur. Stand. 45, 255 (1950). doi:10.6028/jres.045.026
5. E. Lieb, T. Schultz and D. Mattis, Two soluble models of an antiferromagnetic chain, Ann. Phys. 16, 407 (1961). doi:10.1016/0003-4916(61)90115-4
6. S. R. White, Density matrix formulation for quantum renormalization groups, Phys. Rev. Lett. 69, 2863 (1992). doi:10.1103/physrevlett.69.2863
7. J. Hauschild and F. Pollmann, Efficient numerical simulations with Tensor Networks: Tensor Network Python (TeNPy), SciPost Phys. Lect. Notes 5 (2018). doi:10.21468/scipostphyslectnotes.5
8. C. K. Majumdar and D. K. Ghosh, On Next-Nearest-Neighbor Interaction in Linear Chain. I, J. Math. Phys. 10, 1388 (1969). doi:10.1063/1.1664978
9. G. Carleo and M. Troyer, Solving the quantum many-body problem with artificial neural networks, Science 355, 602 (2017). doi:10.1126/science.aag2302
10. O. Sharir, Y. Levine, N. Wies, G. Carleo and A. Shashua, Deep Autoregressive Models for the Efficient Variational Simulation of Many-Body Quantum Systems, Phys. Rev. Lett. 124, 020503 (2020). doi:10.1103/physrevlett.124.020503
11. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser and I. Polosukhin, Attention is all you need, NeurIPS 2017 (arXiv:1706.03762).
12. L. L. Viteritti, R. Rende and F. Becca, Transformer Variational Wave Functions for Frustrated Quantum Spin Systems, Phys. Rev. Lett. 130, 236401 (2023). doi:10.1103/physrevlett.130.236401
13. J. L. Ba, J. R. Kiros and G. E. Hinton, Layer normalization (2016), arXiv:1607.06450.
14. D. Hendrycks and K. Gimpel, Gaussian error linear units (GELUs) (2016), arXiv:1606.08415.
15. K. He, X. Zhang, S. Ren and J. Sun, Deep residual learning for image recognition (2015), arXiv:1512.03385.
16. P. Shaw, J. Uszkoreit and A. Vaswani, Self-attention with relative position representations, NAACL 2018 (arXiv:1803.02155).
17. C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li and P. J. Liu, Exploring the limits of transfer learning with a unified text-to-text transformer (2019), arXiv:1910.10683.
18. W. M. C. Foulkes, L. Mitas, R. J. Needs and G. Rajagopal, Quantum Monte Carlo simulations of solids, Rev. Mod. Phys. 73, 33 (2001). doi:10.1103/revmodphys.73.33
19. N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller and E. Teller, Equation of State Calculations by Fast Computing Machines, J. Chem. Phys. 21, 1087 (1953). doi:10.1063/1.1699114
20. W. K. Hastings, Monte Carlo sampling methods using Markov chains and their applications, Biometrika 57, 97 (1970). doi:10.1093/biomet/57.1.97
21. D. P. Kingma and J. Ba, Adam: a method for stochastic optimization, ICLR 2015 (arXiv:1412.6980).
22. S. Sorella, Green Function Monte Carlo with Stochastic Reconfiguration, Phys. Rev. Lett. 80, 4558 (1998). doi:10.1103/physrevlett.80.4558
23. S. Sorella, Generalized Lanczos algorithm for variational quantum Monte Carlo, Phys. Rev. B 64, 024512 (2001). doi:10.1103/physrevb.64.024512
24. S.-i. Amari, Natural Gradient Works Efficiently in Learning, Neural Comput. 10, 251 (1998). doi:10.1162/089976698300017746
25. W. Marshall, Antiferromagnetism, Proc. R. Soc. Lond. A 232, 48 (1955). doi:10.1098/rspa.1955.0200
26. E. Lieb and D. Mattis, Ordering Energy Levels of Interacting Spin Systems, J. Math. Phys. 3, 749 (1962). doi:10.1063/1.1724276
27. P. Calabrese and J. Cardy, Entanglement entropy and quantum field theory, J. Stat. Mech., P06002 (2004). doi:10.1088/1742-5468/2004/06/p06002
28. D. Wu, L. Wang and P. Zhang, Solving Statistical Mechanics Using Variational Autoregressive Networks, Phys. Rev. Lett. 122, 080602 (2019). doi:10.1103/physrevlett.122.080602
29. M. Hibat-Allah, E. M. Inack, R. Wiersema, R. G. Melko and J. Carrasquilla, Variational neural annealing, Nat. Mach. Intell. 3, 952 (2021). doi:10.1038/s42256-021-00401-3
30. S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, Optimization by Simulated Annealing, Science 220, 671 (1983). doi:10.1126/science.220.4598.671
31. J. Bradbury, R. Frostig, P. Hawkins, M. J. Johnson, Y. Katariya, C. Leary, D. Maclaurin, G. Necula, A. Paszke, J. VanderPlas, S. Wanderman-Milne and Q. Zhang, JAX: composable transformations of Python+NumPy programs (2018), http://github.com/jax-ml/jax.
32. DeepMind, I. Babuschkin et al., The DeepMind JAX ecosystem (2020), http://github.com/google-deepmind (recommended citation of Optax).
33. C. R. Harris et al., Array programming with NumPy, Nature 585, 357 (2020). doi:10.1038/s41586-020-2649-2
34. P. Virtanen et al., SciPy 1.0: fundamental algorithms for scientific computing in Python, Nat. Methods 17, 261 (2020). doi:10.1038/s41592-019-0686-2
35. A. A. Hagberg, D. A. Schult and P. J. Swart, Exploring network structure, dynamics, and function using NetworkX, Proc. 7th Python in Science Conference (SciPy 2008), pp. 11-15.
36. J. D. Hunter, Matplotlib: A 2D Graphics Environment, Comput. Sci. Eng. 9, 90 (2007). doi:10.1109/mcse.2007.55
