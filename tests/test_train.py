import jax
import numpy as np
import pytest

from nqs import ed
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.train import covariance_grad, exact_grad, train

N, J, H = 4, 1.0, 1.0


@pytest.fixture
def setup():
    connected = connected_from_pauli(tfim_pauli(N, J, H))
    params = init_params(jax.random.PRNGKey(0), N, N, scale=0.05)
    return params, connected, ed.ground_energy(N, J, H)


def test_covariance_gradient_matches_autodiff(setup):
    params, connected, _ = setup
    params = init_params(jax.random.PRNGKey(5), N, N, scale=0.3)
    e1, g1 = exact_grad(log_psi, params, N, connected)
    e2, g2 = covariance_grad(log_psi, params, N, connected)
    assert float(e1) == pytest.approx(float(e2), rel=1e-4)
    for name in ("a", "b", "W"):
        assert g2[name].shape == g1[name].shape
        assert np.allclose(np.asarray(g2[name]), np.asarray(g1[name]), atol=1e-4)


def test_training_lowers_energy_and_respects_variational_bound(setup):
    params, connected, e0 = setup
    _, hist = train(log_psi, params, N, connected, eta=0.05, n_steps=300)
    energy = np.array(hist["energy"])
    assert energy[-1] < energy[0]
    assert np.all(energy >= e0 - 1e-4)                     # never below the exact energy


def test_training_gets_close_to_ed(setup):
    params, connected, e0 = setup
    _, hist = train(log_psi, params, N, connected, eta=0.05, n_steps=500)
    rel_err = (hist["energy"][-1] - e0) / abs(e0)
    assert 0 <= rel_err + 1e-6
    assert rel_err < 1e-2


def test_variance_shrinks(setup):
    params, connected, _ = setup
    _, hist = train(log_psi, params, N, connected, eta=0.05, n_steps=500)
    assert hist["variance"][-1] < hist["variance"][0]


def test_covariance_gradient_also_trains(setup):
    params, connected, e0 = setup
    _, hist = train(log_psi, params, N, connected, eta=0.05, n_steps=300,
                    grad_fn=covariance_grad)
    assert hist["energy"][-1] < hist["energy"][0]
    assert min(hist["energy"]) >= e0 - 1e-4
