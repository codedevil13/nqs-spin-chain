import jax.numpy as jnp
import numpy as np
import pytest

from nqs.entanglement import (amplitudes, renyi2_entropy, schmidt_probabilities,
                              von_neumann_entropy)
from nqs.rbm import init_params, log_psi
from nqs.sparse_ed import ground_state_sparse
from nqs.vmc import all_configs


def test_product_state_has_zero_entropy():
    n = 6
    vec = np.full(2**n, 2 ** (-n / 2))                       # |+>^n
    assert von_neumann_entropy(vec, n) == pytest.approx(0.0, abs=1e-9)
    assert renyi2_entropy(vec, n) == pytest.approx(0.0, abs=1e-9)


def test_ghz_state_has_entropy_ln2_for_any_cut():
    n = 6
    vec = np.zeros(2**n)
    vec[0] = vec[-1] = 2 ** -0.5                             # all up + all down
    for n_a in (1, 3, 5):
        assert von_neumann_entropy(vec, n, n_a) == pytest.approx(np.log(2))
        assert renyi2_entropy(vec, n, n_a) == pytest.approx(np.log(2))


def test_maximally_entangled_pair_across_the_cut():
    # n = 2: (|01> - |10>)/sqrt 2, first site against second site
    vec = np.array([0, 1, -1, 0]) / np.sqrt(2)
    assert von_neumann_entropy(vec, 2, 1) == pytest.approx(np.log(2))


def test_matches_a_direct_eigenvalue_computation_for_a_random_vector():
    rng = np.random.default_rng(0)
    n, n_a = 6, 2
    vec = rng.normal(size=2**n)
    vec /= np.linalg.norm(vec)
    rho = vec.reshape(2**n_a, -1) @ vec.reshape(2**n_a, -1).T      # reduced density matrix
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-15]
    assert von_neumann_entropy(vec, n, n_a) == pytest.approx(-(w * np.log(w)).sum())
    assert schmidt_probabilities(vec, n, n_a).sum() == pytest.approx(1.0)


def test_ed_ground_state_limits_of_the_ising_chain():
    n = 8
    _, strong = ground_state_sparse(n, 1.0, 50.0)            # field dominates: product state
    assert von_neumann_entropy(strong, n) < 0.02
    _, weak = ground_state_sparse(n, 1.0, 0.05)              # cat-like ordered ground state
    assert von_neumann_entropy(weak, n) == pytest.approx(np.log(2), abs=0.05)


def test_amplitudes_are_normalised_and_uniform_for_zero_rbm_parameters():
    n = 6
    params = {"a": jnp.zeros(n), "b": jnp.zeros(n), "W": jnp.zeros((n, n))}
    vec = amplitudes(log_psi, params, n)
    assert np.linalg.norm(vec) == pytest.approx(1.0)
    assert np.allclose(vec, 2 ** (-n / 2))
    assert von_neumann_entropy(vec, n) == pytest.approx(0.0, abs=1e-9)


def test_amplitudes_follow_the_configuration_order_of_all_configs():
    import jax
    n = 4
    params = init_params(jax.random.PRNGKey(0), n, n, scale=0.4)
    vec = amplitudes(log_psi, params, n)
    k = 5
    expected = np.exp(float(log_psi(params, all_configs(n)[k])))
    ratio = vec[k] / vec[0]
    assert ratio == pytest.approx(expected / np.exp(float(log_psi(params, all_configs(n)[0]))), rel=1e-4)
