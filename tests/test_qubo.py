import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nqs import baselines, qubo
from nqs.rbm import log_psi as rbm_log_psi
from nqs.vmc import all_configs, exact_energy, local_energy


def all_bits(m):
    """Every bit vector of length m, shape (2**m, m), same order as all_configs."""
    return ((np.arange(2**m)[:, None] >> np.arange(m - 1, -1, -1)[None, :]) & 1).astype(float)


def energies(Q, offset, X):
    return np.einsum("bi,ij,bj->b", X, Q, X) + offset


@pytest.mark.parametrize("n_cities", [4, 5])
def test_every_tour_has_qubo_energy_equal_to_its_length(n_cities):
    _, D = qubo.random_instance(n_cities, seed=1)
    Q, offset, _ = qubo.tsp_qubo(D)
    for perm in itertools.permutations(range(1, n_cities)):
        tour = (0,) + perm
        x = qubo.encode(tour, n_cities)
        assert qubo.decode(x, n_cities) == tour
        assert qubo.qubo_energy(Q, offset, x) == pytest.approx(qubo.tour_length(D, tour))


@pytest.mark.parametrize("n_cities,seed", [(4, 0), (4, 3), (5, 0), (5, 2)])
def test_global_minimum_of_qubo_is_the_optimal_tour(n_cities, seed):
    _, D = qubo.random_instance(n_cities, seed)
    _, optimum = qubo.brute_force_tour(D)
    Q, offset, _ = qubo.tsp_qubo(D)
    X = all_bits((n_cities - 1) ** 2)
    E = energies(Q, offset, X)
    assert E.min() == pytest.approx(optimum)
    assert qubo.decode(X[E.argmin()], n_cities) is not None
    infeasible = np.array([qubo.decode(x, n_cities) is None for x in X])
    assert E[infeasible].min() > optimum + 1e-6          # no invalid assignment ties or wins


def test_too_small_a_penalty_breaks_the_formulation():
    # documents why the penalty matters: with 0.25 * max(D) an invalid assignment wins
    _, D = qubo.random_instance(4, 0)
    Q, offset, _ = qubo.tsp_qubo(D, penalty=0.25 * D.max())
    X = all_bits(9)
    assert qubo.decode(X[energies(Q, offset, X).argmin()], 4) is None


def test_matrix_is_symmetric_and_sizes_are_right():
    _, D = qubo.random_instance(5, 0)
    Q, _, _ = qubo.tsp_qubo(D)
    assert Q.shape == (16, 16)
    assert np.allclose(Q, Q.T)


def test_decode_rejects_invalid_bits():
    assert qubo.decode(np.zeros(9), 4) is None
    assert qubo.decode(np.ones(9), 4) is None


def test_brute_force_matches_a_hand_computed_square():
    D = np.array([[0, 1, 2, 1], [1, 0, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]], dtype=float)
    tour, length = qubo.brute_force_tour(D)
    assert length == pytest.approx(4.0)                  # around the square
    assert tour[0] == 0


def test_connected_gives_the_qubo_energy_of_the_spin_configuration():
    _, D = qubo.random_instance(4, 0)
    Q, offset, _ = qubo.tsp_qubo(D)
    connected = qubo.qubo_connected(Q, offset)
    s = all_configs(9)[37]
    s_primes, elements = connected(s)
    assert s_primes.shape == (1, 9) and jnp.array_equal(s_primes[0], s)
    x = np.asarray((1 - s) / 2)
    assert float(elements[0]) == pytest.approx(qubo.qubo_energy(Q, offset, x), rel=1e-5)
    params = {"a": jnp.zeros(9), "b": jnp.zeros(9), "W": jnp.zeros((9, 9))}
    assert float(local_energy(rbm_log_psi, params, s, connected).real) == pytest.approx(
        float(elements[0]), rel=1e-5)


def test_uniform_state_energy_is_the_mean_over_all_bit_vectors():
    _, D = qubo.random_instance(4, 0)
    Q, offset, _ = qubo.tsp_qubo(D)
    params = {"a": jnp.zeros(9), "b": jnp.zeros(9), "W": jnp.zeros((9, 9))}
    got = float(exact_energy(rbm_log_psi, params, 9, qubo.qubo_connected(Q, offset)))
    assert got == pytest.approx(energies(Q, offset, all_bits(9)).mean(), rel=1e-4)


def test_simulated_annealing_solves_a_small_instance_and_never_beats_the_optimum():
    _, D = qubo.random_instance(4, 0)
    _, optimum = qubo.brute_force_tour(D)
    Q, offset, _ = qubo.tsp_qubo(D)
    for seed in range(5):
        e, x = baselines.simulated_annealing(Q, offset, 5000, np.random.default_rng(seed))
        assert e >= optimum - 1e-9
        assert e == pytest.approx(qubo.qubo_energy(Q, offset, x))   # bookkeeping is consistent
        assert e == pytest.approx(optimum, abs=1e-6)


def test_random_search_returns_a_consistent_energy():
    _, D = qubo.random_instance(4, 0)
    _, optimum = qubo.brute_force_tour(D)
    Q, offset, _ = qubo.tsp_qubo(D)
    e, x = baselines.random_search(Q, offset, 3000, np.random.default_rng(0))
    assert e == pytest.approx(qubo.qubo_energy(Q, offset, x))
    assert e >= optimum - 1e-9
