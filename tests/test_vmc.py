import jax
import jax.numpy as jnp
import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from nqs import ed
from nqs.hamiltonian import connected_from_pauli, heisenberg_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.vmc import all_configs, exact_energy, local_energy


def rbm_params(n, seed=0, scale=0.3):
    return init_params(jax.random.PRNGKey(seed), n, n, scale=scale)


def test_all_configs_order_matches_ed():
    c = all_configs(3)
    assert c.shape == (8, 3)
    assert jnp.all(c[0] == 1)                      # row 0: all up
    assert jnp.all(c[-1] == -1)                    # last row: all down
    assert jnp.array_equal(c[1], jnp.array([1., 1., -1.]))   # last site changes fastest


def test_local_energy_uniform_state_all_up():
    # worked example from the chapter: n=3, J=h=1, uniform psi, s = +++ gives -6
    n = 3
    params = {"a": jnp.zeros(n), "b": jnp.zeros(n), "W": jnp.zeros((n, n))}
    connected = connected_from_pauli(tfim_pauli(n, 1.0, 1.0))
    e = local_energy(log_psi, params, jnp.ones(n), connected)
    assert float(e.real) == pytest.approx(-6.0, rel=1e-5)


@pytest.mark.parametrize("n", [3, 4])
def test_local_energy_matches_ed_matrix(n):
    # E_loc(s) = (H psi)(s) / psi(s), with H the dense matrix from ed.py
    j, h = 1.0, 0.7
    params = rbm_params(n)
    configs = all_configs(n)
    psi = jnp.exp(jax.vmap(lambda s: log_psi(params, s))(configs))
    expected = (ed.tfim_Hamiltonian(n, j, h) @ np.asarray(psi)) / np.asarray(psi)

    connected = connected_from_pauli(tfim_pauli(n, j, h))
    got = jax.vmap(lambda s: local_energy(log_psi, params, s, connected))(configs)
    assert np.allclose(np.asarray(got.real), expected, rtol=1e-4)
    assert np.allclose(np.asarray(got.imag), 0.0, atol=1e-5)


def qiskit_order_configs(n):
    """Qiskit's matrix has qubit 0 as the least significant bit."""
    k = np.arange(2**n)[:, None]
    bits = (k >> np.arange(n)[None, :]) & 1
    return jnp.asarray(1 - 2 * bits, dtype=jnp.float32)


@pytest.mark.parametrize("make_op", [
    lambda n: tfim_pauli(n, 1.0, 0.7),
    lambda n: heisenberg_pauli(n),
    # a single-Y term makes the matrix elements complex: tests the Y phase
    lambda n: heisenberg_pauli(n) + tfim_pauli(n, 0.5, 0.2)
              + SparsePauliOp.from_sparse_list([("Y", [0], 0.3)], num_qubits=n),
])
def test_connected_matches_qiskit_matrix(make_op):
    n = 3
    op = make_op(n)
    params = rbm_params(n, seed=3)
    configs = qiskit_order_configs(n)
    psi = np.asarray(jnp.exp(jax.vmap(lambda s: log_psi(params, s))(configs)))
    expected = (op.to_matrix() @ psi) / psi

    connected = connected_from_pauli(op)
    got = jax.vmap(lambda s: local_energy(log_psi, params, s, connected))(configs)
    assert np.allclose(np.asarray(got), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n", [3, 4])
def test_exact_energy_matches_rayleigh_quotient(n):
    j, h = 1.0, 0.7
    params = rbm_params(n, seed=1)
    configs = all_configs(n)
    psi = np.asarray(jnp.exp(jax.vmap(lambda s: log_psi(params, s))(configs)),
                     dtype=np.float64)
    H = ed.tfim_Hamiltonian(n, j, h)
    expected = psi @ H @ psi / (psi @ psi)

    connected = connected_from_pauli(tfim_pauli(n, j, h))
    assert float(exact_energy(log_psi, params, n, connected)) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("seed", range(5))
def test_variational_principle(seed):
    n, j, h = 4, 1.0, 1.0
    params = rbm_params(n, seed=seed, scale=0.5)
    connected = connected_from_pauli(tfim_pauli(n, j, h))
    assert float(exact_energy(log_psi, params, n, connected)) >= ed.ground_energy(n, j, h) - 1e-5


def test_zero_variance_at_exact_ground_state():
    # for an exact eigenstate E_loc(s) is the same number for every s
    n, j, h = 4, 1.0, 0.7
    e0, vec = ed.ground_state(n, j, h)
    log_amp = jnp.log(jnp.abs(jnp.asarray(vec, dtype=jnp.float32)))
    weights = 2 ** jnp.arange(n - 1, 0 - 1, -1)

    def exact_log_psi(_, s):
        idx = jnp.sum(((1 - s) / 2).astype(jnp.int32) * weights)
        return log_amp[idx]

    connected = connected_from_pauli(tfim_pauli(n, j, h))
    configs = all_configs(n)
    e_loc = jax.vmap(lambda s: local_energy(exact_log_psi, None, s, connected))(configs)
    assert np.allclose(np.asarray(e_loc.real), e0, atol=1e-3)
