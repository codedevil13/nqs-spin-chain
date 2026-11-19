"""Heisenberg and J1-J2 chains: the Hamiltonian, the Sz = 0 exact reference and the Marshall sign.

Independent checks: Qiskit's matrices, exact energies known in closed form (the n = 4 ring and the
Majumdar-Ghosh point), and the Marshall sign rule of the bipartite chain.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nqs import optim
from nqs import sparse_ed as S
from nqs.sampling import init_chains_sz0, sample, train_sampled
from nqs.hamiltonian import (connected_from_pauli, j1j2_pauli, marshall_rotated,
                             marshall_sign)
from nqs.rbm import init_params, log_psi
from nqs.vmc import all_configs, local_energy


def bit_reverse(k, n):
    """Index of the same configuration in Qiskit's order (qubit 0 = least significant bit)."""
    out = np.zeros_like(k)
    for b in range(n):
        out |= ((k >> b) & 1) << (n - 1 - b)
    return out


def qiskit_order_configs(n):
    k = np.arange(2**n)[:, None]
    bits = (k >> np.arange(n)[None, :]) & 1
    return jnp.asarray(1 - 2 * bits, dtype=jnp.float32)


def marshall_signs_of(basis, n):
    up_odd = np.zeros(basis.size)
    for i in range(1, n, 2):
        up_odd += 1 - ((basis >> (n - 1 - i)) & 1)
    return 1 - 2 * (up_odd % 2)


# ---- the Hamiltonian ----------------------------------------------------------------------

@pytest.mark.parametrize("j2", [0.0, 0.4])
def test_j1j2_connected_matches_qiskit_matrix(j2):
    n = 6
    op = j1j2_pauli(n, 1.0, j2)
    params = init_params(jax.random.PRNGKey(3), n, n, scale=0.3)
    configs = qiskit_order_configs(n)
    psi = np.asarray(jnp.exp(jax.vmap(lambda s: log_psi(params, s))(configs)))
    expected = (op.to_matrix() @ psi) / psi
    connected = connected_from_pauli(op)
    got = jax.vmap(lambda s: local_energy(log_psi, params, s, connected))(configs)
    assert np.allclose(np.asarray(got), expected, rtol=1e-4, atol=1e-4)


def test_next_nearest_neighbour_bonds_need_five_sites():
    with pytest.raises(AssertionError):
        j1j2_pauli(4, 1.0, 0.5)


# ---- the Sz = 0 exact reference -----------------------------------------------------------

@pytest.mark.parametrize("j2", [0.0, 0.3])
def test_sz0_matrix_is_the_sz0_block_of_the_full_matrix(j2):
    n = 6
    full = j1j2_pauli(n, 1.0, j2).to_matrix().real
    h, basis = S.j1j2_sz0(n, 1.0, j2)
    q = bit_reverse(basis, n)
    assert basis.size == 20                                   # C(6, 3)
    assert np.allclose(h.toarray(), full[np.ix_(q, q)])


def test_four_site_heisenberg_ring_energy():
    # S.S ring of 4 spins-1/2 has E0 = -2; in these units (s.s = 4 S.S) that is -8
    e, _, _ = S.ground_state_j1j2_sz0(4, 1.0, 0.0)
    assert e == pytest.approx(-8.0, abs=1e-9)


@pytest.mark.parametrize("n", [6, 8, 10])
def test_majumdar_ghosh_point_energy(n):
    # at j2 = j1 / 2 the ground state is a product of singlets with E0 = -1.5 n j1 (these units)
    e, _, _ = S.ground_state_j1j2_sz0(n, 1.0, 0.5)
    assert e == pytest.approx(-1.5 * n, abs=1e-8)


def test_ground_state_is_normalised_and_an_eigenvector():
    n = 8
    e, vec, basis = S.ground_state_j1j2_sz0(n, 1.0, 0.2)
    h, _ = S.j1j2_sz0(n, 1.0, 0.2)
    assert np.linalg.norm(vec) == pytest.approx(1.0)
    assert np.allclose(h @ vec, e * vec, atol=1e-8)


def test_embed_puts_amplitudes_on_the_right_configurations():
    n = 6
    _, vec, basis = S.ground_state_j1j2_sz0(n)
    full = S.embed_sz0(vec, basis, n)
    assert full.shape == (2**n,)
    assert np.allclose(full[basis], vec)
    assert np.count_nonzero(full) <= basis.size


# ---- the Marshall sign --------------------------------------------------------------------

@pytest.mark.parametrize("n,j2", [(8, 0.0), (12, 0.0), (8, 0.2)])
def test_marshall_sign_rule_holds_without_frustration(n, j2):
    # every amplitude of the ground state has the sign (-1)^(up spins on odd sites), up to one global sign
    _, vec, basis = S.ground_state_j1j2_sz0(n, 1.0, j2)
    keep = np.abs(vec) > 1e-9
    rotated = vec[keep] * marshall_signs_of(basis, n)[keep]
    assert np.all(rotated > 0) or np.all(rotated < 0)


def test_marshall_sign_function_matches_the_definition():
    s = jnp.array([1., -1., 1., 1., -1., 1.])        # odd sites 1, 3, 5 hold -1, +1, +1: two up spins
    assert float(marshall_sign(s)) == +1.0
    assert float(marshall_sign(-s)) == -1.0          # flipped: only site 1 is up on the odd sites


def dense_from_connected(connected, n):
    """The full 2**n matrix built from a `connected` function (repo configuration order)."""
    configs = all_configs(n)
    weights = 2 ** jnp.arange(n - 1, -1, -1)
    m = np.zeros((2**n, 2**n), dtype=complex)
    for k in range(2**n):
        s_primes, elements = connected(configs[k])
        idx = np.asarray(((1 - s_primes) / 2) @ weights).astype(int)
        for i, el in zip(idx, np.asarray(elements)):
            m[k, i] += el
    return m


def test_marshall_rotation_is_a_similarity_transform_and_makes_it_stoquastic():
    n = 6
    connected = connected_from_pauli(j1j2_pauli(n, 1.0, 0.0))
    plain = dense_from_connected(connected, n)
    rotated = dense_from_connected(marshall_rotated(connected), n)
    # same spectrum
    assert np.allclose(np.linalg.eigvalsh(plain.real), np.linalg.eigvalsh(rotated.real), atol=1e-4)
    # no positive off-diagonal element left: the Hamiltonian is stoquastic
    off = rotated.real - np.diag(np.diag(rotated.real))
    assert off.max() <= 1e-6


def test_rotated_local_energy_is_constant_for_the_positive_exact_state():
    # zero-variance check through the whole chain: connected -> rotation -> local energy
    n = 6
    e0, vec, basis = S.ground_state_j1j2_sz0(n, 1.0, 0.0)
    amp = np.abs(S.embed_sz0(vec, basis, n))                  # positive amplitudes, zero outside Sz = 0
    table = jnp.asarray(np.log(np.where(amp > 0, amp, 1e-30)), dtype=jnp.float32)
    weights = 2 ** jnp.arange(n - 1, -1, -1)

    def log_amp(_, s):
        return table[(((1 - s) / 2) @ weights).astype(jnp.int32)]

    connected = marshall_rotated(connected_from_pauli(j1j2_pauli(n, 1.0, 0.0)))
    configs = all_configs(n)[jnp.asarray(basis)]
    e_loc = jax.vmap(lambda s: local_energy(log_amp, None, s, connected))(configs).real
    assert np.allclose(np.asarray(e_loc), e0, atol=1e-3)


# ---- the Sz-conserving sampler ------------------------------------------------------------

def sector_energy(params, n, connected):
    """Exact energy of the RBM state restricted to the Sz = 0 sector."""
    configs = all_configs(n)[jnp.asarray(S.sz0_basis(n))]
    log_amp = jax.vmap(lambda s: log_psi(params, s))(configs)
    p = jax.nn.softmax(2.0 * log_amp)
    e_loc = jax.vmap(lambda s: local_energy(log_psi, params, s, connected))(configs).real
    return float(jnp.sum(p * e_loc))


def test_sz0_chains_have_equal_numbers_of_up_and_down_spins():
    chains = init_chains_sz0(jax.random.PRNGKey(0), 50, 10)
    assert chains.shape == (50, 10)
    assert np.all(np.asarray(chains.sum(axis=1)) == 0)
    assert len({tuple(np.asarray(c)) for c in chains}) > 1          # not all the same configuration


def test_swap_moves_conserve_sz_and_accept_everything_for_a_uniform_state():
    n = 8
    uniform = {"a": jnp.zeros(n), "b": jnp.zeros(n), "W": jnp.zeros((n, n))}
    states = init_chains_sz0(jax.random.PRNGKey(0), 8, n)
    samples, final, rate = sample(log_psi, uniform, states, jax.random.PRNGKey(1), 20, 10, 4,
                                  move="swap")
    assert float(rate) == pytest.approx(1.0)                        # all ratios are 1
    assert np.all(np.asarray(samples.sum(axis=-1)) == 0)
    assert np.all(np.asarray(final.sum(axis=-1)) == 0)
    assert set(np.unique(np.asarray(samples))) <= {-1.0, 1.0}


def test_swap_sampler_follows_the_distribution_restricted_to_sz0():
    n = 6
    params = init_params(jax.random.PRNGKey(4), n, n, scale=0.3)
    basis = S.sz0_basis(n)
    configs = all_configs(n)[jnp.asarray(basis)]
    p = np.asarray(jax.nn.softmax(2.0 * jax.vmap(lambda s: log_psi(params, s))(configs)))
    states = init_chains_sz0(jax.random.PRNGKey(0), 64, n)
    samples, _, rate = sample(log_psi, params, states, jax.random.PRNGKey(1), 2000, 200, 6,
                              move="swap")
    weights = 2 ** jnp.arange(n - 1, -1, -1)
    idx = np.asarray(((1 - samples.reshape(-1, n)) / 2) @ weights).astype(int)
    empirical = np.bincount(idx, minlength=2**n)[basis] / idx.size
    assert empirical.sum() == pytest.approx(1.0)                    # nothing outside the sector
    assert 0.5 * np.abs(empirical - p).sum() < 0.02
    assert 0.0 < float(rate) <= 1.0


def test_sampled_sr_training_of_the_marshall_rotated_heisenberg_chain_approaches_ed():
    n = 6
    e0, _, _ = S.ground_state_j1j2_sz0(n, 1.0, 0.0)
    connected = marshall_rotated(connected_from_pauli(j1j2_pauli(n, 1.0, 0.0)))
    params = init_params(jax.random.PRNGKey(0), n, 2 * n, scale=0.05)
    final, hist = train_sampled(log_psi, params, n, connected, jax.random.PRNGKey(1),
                                n_steps=200, n_chains=64, n_samples=32,
                                optimizer=optim.sr(0.05, 1e-3), move="swap")
    e_final = sector_energy(final, n, connected)
    assert e_final >= e0 - 1e-3                                     # variational bound
    assert hist["energy"][-1] < hist["energy"][0]
    assert (e_final - e0) / abs(e0) < 1e-2
