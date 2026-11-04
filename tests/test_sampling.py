import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nqs import ed
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.sampling import init_chains, sample, sampled_estimates, train_sampled
from nqs.train import exact_grad
from nqs.vmc import all_configs, exact_energy

N, J, H = 4, 1.0, 1.0


@pytest.fixture
def setup():
    connected = connected_from_pauli(tfim_pauli(N, J, H))
    params = init_params(jax.random.PRNGKey(5), N, N, scale=0.3)
    return params, connected


def draw(params, n_chains=64, n_samples=1000, seed=0):
    states = init_chains(jax.random.PRNGKey(seed), n_chains, N)
    return sample(log_psi, params, states, jax.random.PRNGKey(seed + 1), n_samples, 50, N)


def test_sample_shapes_and_values(setup):
    params, _ = setup
    samples, states, rate = draw(params, n_chains=8, n_samples=20)
    assert samples.shape == (8, 20, N)
    assert states.shape == (8, N)
    assert set(np.unique(np.asarray(samples))) <= {-1.0, 1.0}
    assert 0.0 < float(rate) <= 1.0


def test_uniform_state_accepts_every_move():
    # psi equal everywhere: the acceptance ratio is 1, so every proposal is accepted
    params = {"a": jnp.zeros(N), "b": jnp.zeros(N), "W": jnp.zeros((N, N))}
    states = init_chains(jax.random.PRNGKey(0), 16, N)
    _, _, rate = sample(log_psi, params, states, jax.random.PRNGKey(1), 10, 5, N)
    assert float(rate) == pytest.approx(1.0)


def test_samples_follow_born_distribution(setup):
    params, _ = setup
    samples, _, _ = draw(params)
    p = jax.nn.softmax(2.0 * jax.vmap(lambda s: log_psi(params, s))(all_configs(N)))
    weights = 2 ** jnp.arange(N - 1, -1, -1)
    idx = np.asarray(((1 - samples.reshape(-1, N)) / 2) @ weights).astype(int)
    empirical = np.bincount(idx, minlength=2**N) / idx.size
    total_variation = 0.5 * np.abs(empirical - np.asarray(p)).sum()
    assert total_variation < 0.02


def test_sampled_energy_matches_exact_within_error_bar(setup):
    params, connected = setup
    samples, _, _ = draw(params)
    e, err, _, _ = sampled_estimates(log_psi, params, samples, connected)
    e_exact = float(exact_energy(log_psi, params, N, connected))
    assert abs(float(e) - e_exact) < 5 * float(err)


def test_sampled_gradient_close_to_exact(setup):
    params, connected = setup
    samples, _, _ = draw(params)
    _, _, _, grads = sampled_estimates(log_psi, params, samples, connected)
    _, exact = exact_grad(log_psi, params, N, connected)
    for name in ("a", "b", "W"):
        assert np.max(np.abs(np.asarray(grads[name]) - np.asarray(exact[name]))) < 0.05


def test_error_bar_shrinks_with_more_samples(setup):
    params, connected = setup
    _, err_small, _, _ = sampled_estimates(log_psi, params, draw(params, n_samples=100)[0], connected)
    _, err_large, _, _ = sampled_estimates(log_psi, params, draw(params, n_samples=1600)[0], connected)
    assert float(err_large) < 0.6 * float(err_small)


def test_sampled_training_approaches_ed():
    connected = connected_from_pauli(tfim_pauli(N, J, H))
    e0 = ed.ground_energy(N, J, H)
    params = init_params(jax.random.PRNGKey(0), N, N, scale=0.05)
    final, hist = train_sampled(log_psi, params, N, connected, jax.random.PRNGKey(1),
                                eta=0.05, n_steps=300)
    assert hist["energy"][-1] < hist["energy"][0]
    e_final = float(exact_energy(log_psi, final, N, connected))   # judge the trained state exactly
    assert e_final >= e0 - 1e-4
    assert (e_final - e0) / abs(e0) < 2e-2
