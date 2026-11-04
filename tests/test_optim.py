import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from nqs import ed, optim
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.sampling import train_sampled
from nqs.train import _distribution, gradient_from_weights, train
from nqs.vmc import exact_energy

N, J, H = 4, 1.0, 1.0


@pytest.fixture
def setup():
    connected = connected_from_pauli(tfim_pauli(N, J, H))
    params = init_params(jax.random.PRNGKey(0), N, N, scale=0.05)
    return params, connected, ed.ground_energy(N, J, H)


@pytest.fixture
def stats(setup):
    params, connected, _ = setup
    params = init_params(jax.random.PRNGKey(3), N, N, scale=0.3)
    configs, p, e_loc = _distribution(log_psi, params, N, connected)
    return params, configs, p, e_loc


def test_flat_log_derivatives_shape_and_values(stats):
    params, configs, _, _ = stats
    O, unravel = optim.flat_log_derivatives(log_psi, params, configs)
    n_params = ravel_pytree(params)[0].size
    assert O.shape == (2**N, n_params)
    expected, _ = ravel_pytree(jax.grad(log_psi)(params, configs[5]))
    assert np.allclose(np.asarray(O[5]), np.asarray(expected), atol=1e-6)


def test_force_is_half_the_energy_gradient(stats):
    params, configs, p, e_loc = stats
    O, _ = optim.flat_log_derivatives(log_psi, params, configs)
    _, force, _ = optim.force_and_metric(O, e_loc, p)
    _, grads = gradient_from_weights(log_psi, params, configs, p, e_loc)
    assert np.allclose(2 * np.asarray(force), np.asarray(ravel_pytree(grads)[0]), atol=1e-5)


def test_metric_is_symmetric_and_positive_semidefinite(stats):
    params, configs, p, e_loc = stats
    O, _ = optim.flat_log_derivatives(log_psi, params, configs)
    _, _, S = optim.force_and_metric(O, e_loc, p)
    S = np.asarray(S, dtype=np.float64)
    assert np.allclose(S, S.T, atol=1e-6)
    assert np.linalg.eigvalsh(S).min() > -1e-5


def test_sr_direction_solves_the_shifted_system(stats):
    params, configs, p, e_loc = stats
    O, _ = optim.flat_log_derivatives(log_psi, params, configs)
    _, force, S = optim.force_and_metric(O, e_loc, p)
    eps = 1e-2
    delta = optim.sr_direction(force, S, eps)
    residual = (S + eps * jnp.eye(S.shape[0])) @ delta - force
    assert float(jnp.max(jnp.abs(residual))) < 1e-4


def test_sr_with_huge_shift_reduces_to_scaled_force(stats):
    params, configs, p, e_loc = stats
    O, _ = optim.flat_log_derivatives(log_psi, params, configs)
    _, force, S = optim.force_and_metric(O, e_loc, p)
    eps = 1e6
    delta = optim.sr_direction(force, S, eps)
    assert np.allclose(np.asarray(delta) * eps, np.asarray(force), rtol=1e-3, atol=1e-5)


def test_adam_matches_the_textbook_formula(stats):
    # same fixed (configs, weights, E_loc) for both, so only the update rule is compared
    params, configs, p, e_loc = stats
    lr, b1, b2, tiny = 0.01, 0.9, 0.999, 1e-8
    opt = optim.adam(lr)
    state = opt.init(params)
    theta, _ = ravel_pytree(params)
    unravel = ravel_pytree(params)[1]
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    mine = params
    for t in range(1, 4):
        _, g_tree = gradient_from_weights(log_psi, unravel(jnp.asarray(theta)), configs, p, e_loc)
        g = np.asarray(ravel_pytree(g_tree)[0], dtype=np.float64)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        theta = np.asarray(theta, dtype=np.float64) - lr * (m / (1 - b1**t)) / (
            np.sqrt(v / (1 - b2**t)) + tiny)
        mine, state = opt.update(log_psi, mine, state, configs, p, e_loc)
        theta = np.asarray(theta, dtype=np.float32)
        assert np.allclose(np.asarray(ravel_pytree(mine)[0]), theta, atol=1e-5)


def test_adam_training_gets_close_to_ed(setup):
    params, connected, e0 = setup
    _, hist = train(log_psi, params, N, connected, n_steps=400, optimizer=optim.adam(0.01))
    energy = np.array(hist["energy"])
    assert energy.min() >= e0 - 1e-4
    assert (energy[-1] - e0) / abs(e0) < 1e-3


def test_sr_training_gets_very_close_to_ed(setup):
    params, connected, e0 = setup
    _, hist = train(log_psi, params, N, connected, n_steps=100, optimizer=optim.sr(0.1))
    energy = np.array(hist["energy"])
    assert energy.min() >= e0 - 1e-4
    assert (energy[-1] - e0) / abs(e0) < 1e-4


def test_sr_beats_plain_gradient_descent_at_equal_steps(setup):
    params, connected, e0 = setup
    _, gd = train(log_psi, params, N, connected, n_steps=100, optimizer=optim.sgd(0.05))
    _, sr = train(log_psi, params, N, connected, n_steps=100, optimizer=optim.sr(0.1))
    assert sr["energy"][-1] - e0 < 0.1 * (gd["energy"][-1] - e0)


@pytest.mark.parametrize("opt", [optim.adam(0.01), optim.sr(0.1)], ids=["adam", "sr"])
def test_sampled_training_with_better_optimisers(setup, opt):
    params, connected, e0 = setup
    final, hist = train_sampled(log_psi, params, N, connected, jax.random.PRNGKey(1),
                                n_steps=300, optimizer=opt)
    e_final = float(exact_energy(log_psi, final, N, connected))   # judge the state exactly
    assert e_final >= e0 - 1e-4
    assert (e_final - e0) / abs(e0) < 1e-2
