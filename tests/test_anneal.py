import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nqs import optim, qubo
from nqs import transformer as T
from nqs.anneal import linear_schedule, train_annealed
from nqs.train import gradient_from_weights
from nqs.vmc import all_configs


def test_linear_schedule_endpoints_and_monotone():
    f = linear_schedule(2.0, 0.0, 11)
    assert f(0) == pytest.approx(2.0) and f(10) == pytest.approx(0.0)
    assert all(f(i) >= f(i + 1) for i in range(10))


def test_free_energy_gradient_matches_autodiff():
    # F(theta) = sum_s p(s) (E(s) + T log p(s)); the covariance formula with
    # E_loc -> E_loc + 2 T log psi must give exactly its gradient
    n, temp = 4, 0.7
    energy = jnp.asarray(np.random.default_rng(0).normal(size=2**n), dtype=jnp.float32)
    configs = all_configs(n)
    params = T.init_params(jax.random.PRNGKey(0), n, d_model=8, n_heads=2, d_ff=8)

    def log_p(p):
        return 2.0 * jax.vmap(lambda s: T.log_psi(p, s))(configs)

    def free_energy(p):
        lp = log_p(p)
        return jnp.sum(jnp.exp(lp) * (energy + temp * lp))

    expected = jax.grad(free_energy)(params)
    weights = jnp.exp(log_p(params))
    _, got = gradient_from_weights(T.log_psi, params, configs, weights,
                                   energy + temp * log_p(params))
    for g, e in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected)):
        assert np.allclose(np.asarray(g), np.asarray(e), atol=1e-4)


def test_train_annealed_on_a_four_city_tour():
    n_cities = 4
    _, D = qubo.random_instance(n_cities, 0)
    _, optimum = qubo.brute_force_tour(D)
    Q, offset, _ = qubo.tsp_qubo(D)
    m = 9
    params = T.init_params(jax.random.PRNGKey(0), m)
    steps = 80
    final, hist, (best_e, best_s) = train_annealed(
        T.log_psi, params, m, qubo.qubo_connected(Q, offset), jax.random.PRNGKey(1), T.sample,
        optim.adam(0.01), n_steps=steps, temperature=(2.0, 0.0), n_chains=8, n_samples=16,
        metric_fn=lambda flat: {"mean_bits": float(np.mean(flat))})
    assert all(len(v) == steps for v in hist.values())
    assert hist["temperature"][0] == pytest.approx(2.0) and hist["temperature"][-1] == 0.0
    assert hist["entropy"][-1] < hist["entropy"][0]            # the distribution narrows
    assert best_e >= optimum - 1e-6                              # nothing beats the true optimum
    assert best_e == pytest.approx(
        qubo.qubo_energy(Q, offset, np.asarray((1 - best_s) / 2)), rel=1e-4)
