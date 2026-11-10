import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nqs import ed
from nqs.observables import sampled_observables
from nqs.sampling import init_chains, sample
from nqs.sparse_ed import ground_state_sparse, state_observables, tfim_sparse


def analytic_energy(n, j, h):
    k = (2 * np.arange(n) + 1) * np.pi / n
    return -np.sqrt(j**2 + h**2 - 2 * j * h * np.cos(k)).sum()


@pytest.mark.parametrize("n,h", [(5, 0.7), (6, 1.0)])
def test_sparse_hamiltonian_equals_dense(n, h):
    assert np.allclose(tfim_sparse(n, 1.0, h).toarray(), ed.tfim_Hamiltonian(n, 1.0, h))


def test_sparse_ground_energy_matches_free_fermion_formula_at_n20():
    e0, vec = ground_state_sparse(20, 1.0, 1.0)
    assert e0 == pytest.approx(analytic_energy(20, 1.0, 1.0), rel=1e-9)
    assert np.linalg.norm(vec) == pytest.approx(1.0)


@pytest.mark.parametrize("h", [0.5, 1.0, 2.0])
def test_exact_observables_reproduce_the_energy(h):
    n = 10
    e0, vec = ground_state_sparse(n, 1.0, h)
    obs = state_observables(vec, n)
    assert -obs["zz"][1] - h * obs["mx"] == pytest.approx(e0 / n, rel=1e-8)
    assert obs["zz"][0] == pytest.approx(1.0)                      # Z^2 = 1


def test_limits_of_the_observables():
    n = 8
    _, strong = ground_state_sparse(n, 1.0, 50.0)                  # field dominates: all X = +1
    assert state_observables(strong, n)["mx"] == pytest.approx(1.0, abs=1e-2)
    assert state_observables(strong, n)["mz2"] == pytest.approx(1.0 / n, abs=1e-2)
    _, weak = ground_state_sparse(n, 1.0, 0.01)                    # coupling dominates: ordered
    assert state_observables(weak, n)["zz"][n // 2] == pytest.approx(1.0, abs=1e-2)


def test_sampled_observables_match_exact_ones_for_the_exact_state():
    n, h = 8, 0.8
    _, vec = ground_state_sparse(n, 1.0, h)
    exact = state_observables(vec, n)
    log_amp = jnp.log(jnp.asarray(vec, dtype=jnp.float32))
    weights = 2 ** jnp.arange(n - 1, -1, -1)

    def log_psi(_, s):
        return log_amp[jnp.sum(((1 - s) / 2).astype(jnp.int32) * weights)]

    states = init_chains(jax.random.PRNGKey(0), 64, n)
    samples, _, _ = sample(log_psi, None, states, jax.random.PRNGKey(1), 600, 100, n)
    got = sampled_observables(log_psi, None, samples)
    for r in range(n // 2 + 1):
        assert abs(float(got["zz"][0][r]) - exact["zz"][r]) < 5 * float(got["zz"][1][r]) + 1e-3
    assert abs(float(got["mz2"][0]) - exact["mz2"]) < 5 * float(got["mz2"][1]) + 1e-3
    assert abs(float(got["mx"][0]) - exact["mx"]) < 5 * float(got["mx"][1]) + 1e-3


def test_sampled_energy_has_almost_no_noise_for_the_exact_state():
    # zero-variance principle: for the exact ground state every sample gives the same E_loc
    from nqs.hamiltonian import connected_from_pauli, tfim_pauli
    from nqs.observables import sampled_energy

    n, h = 8, 0.8
    e0, vec = ground_state_sparse(n, 1.0, h)
    log_amp = jnp.log(jnp.asarray(vec, dtype=jnp.float32))
    weights = 2 ** jnp.arange(n - 1, -1, -1)

    def log_psi(_, s):
        return log_amp[jnp.sum(((1 - s) / 2).astype(jnp.int32) * weights)]

    states = init_chains(jax.random.PRNGKey(0), 16, n)
    samples, _, _ = sample(log_psi, None, states, jax.random.PRNGKey(1), 200, 50, n)
    e, err = sampled_energy(log_psi, None, samples, connected_from_pauli(tfim_pauli(n, 1.0, h)))
    assert float(e) == pytest.approx(e0 / n, rel=1e-4)
    assert float(err) < 1e-4
