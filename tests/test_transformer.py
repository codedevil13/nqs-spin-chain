import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nqs import ed, optim
from nqs import transformer as T
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.sampling import train_sampled
from nqs.train import train
from nqs.vmc import all_configs, exact_energy

N, J, H = 4, 1.0, 1.0


@pytest.fixture
def params():
    return T.init_params(jax.random.PRNGKey(0), N)


@pytest.fixture
def connected():
    return connected_from_pauli(tfim_pauli(N, J, H))


def test_param_shapes_follow_hyperparameters():
    p = T.init_params(jax.random.PRNGKey(0), 6, d_model=8, n_heads=4, d_ff=12, n_layers=2)
    assert p["pos"].shape == (6, 8)
    assert len(p["layers"]) == 2
    assert p["layers"][0]["Wq"].shape == (4, 8, 2)          # (heads, d_model, d_head)
    assert p["layers"][1]["W1"].shape == (8, 12)
    assert T.logits(p, jnp.ones(6)).shape == (6, 2)


def test_wavefunction_is_normalised_by_construction(params):
    log_amp = jax.vmap(lambda s: T.log_psi(params, s))(all_configs(N))
    assert float(jnp.sum(jnp.exp(2 * log_amp))) == pytest.approx(1.0, rel=1e-4)


def test_normalised_for_other_architectures():
    p = T.init_params(jax.random.PRNGKey(3), 5, d_model=8, n_heads=4, d_ff=8, n_layers=2)
    log_amp = jax.vmap(lambda s: T.log_psi(p, s))(all_configs(5))
    assert float(jnp.sum(jnp.exp(2 * log_amp))) == pytest.approx(1.0, rel=1e-4)


def test_causality_output_at_i_ignores_sites_from_i_onwards(params):
    s = all_configs(N)[3]
    base = T.logits(params, s)
    for i in range(N):
        for j in range(i, N):
            changed = T.logits(params, s.at[j].multiply(-1.0))
            assert np.allclose(np.asarray(changed[: i + 1]), np.asarray(base[: i + 1]), atol=1e-6)


def test_output_does_depend_on_earlier_sites(params):
    # the converse of causality: flipping s_0 must change the conditional for later sites
    s = all_configs(N)[3]
    changed = T.logits(params, s.at[0].multiply(-1.0))
    assert not np.allclose(np.asarray(changed[1:]), np.asarray(T.logits(params, s)[1:]))


def test_samples_shape_and_values(params):
    s = T.sample(params, jax.random.PRNGKey(1), (3, 5))
    assert s.shape == (3, 5, N)
    assert set(np.unique(np.asarray(s))) <= {-1.0, 1.0}


def test_samples_follow_born_distribution(params):
    samples = T.sample(params, jax.random.PRNGKey(1), (32, 500))
    p = jnp.exp(2 * jax.vmap(lambda s: T.log_psi(params, s))(all_configs(N)))
    weights = 2 ** jnp.arange(N - 1, -1, -1)
    idx = np.asarray(((1 - samples.reshape(-1, N)) / 2) @ weights).astype(int)
    empirical = np.bincount(idx, minlength=2**N) / idx.size
    assert 0.5 * np.abs(empirical - np.asarray(p)).sum() < 0.02


def test_gradient_is_finite_for_every_parameter(params):
    grads = jax.grad(T.log_psi)(params, all_configs(N)[2])
    for g in jax.tree_util.tree_leaves(grads):
        assert jnp.all(jnp.isfinite(g))


def test_energy_respects_variational_bound(params, connected):
    assert float(exact_energy(T.log_psi, params, N, connected)) >= ed.ground_energy(N, J, H) - 1e-4


def test_exact_training_with_adam_approaches_ed(params, connected):
    e0 = ed.ground_energy(N, J, H)
    _, hist = train(T.log_psi, params, N, connected, n_steps=250, optimizer=optim.adam(0.01))
    energy = np.array(hist["energy"])
    assert energy.min() >= e0 - 1e-4
    assert (energy[-1] - e0) / abs(e0) < 1e-2


def test_training_with_exact_autoregressive_samples(params, connected):
    e0 = ed.ground_energy(N, J, H)
    final, hist = train_sampled(T.log_psi, params, N, connected, jax.random.PRNGKey(2),
                                n_steps=150, n_chains=32, n_samples=16,
                                optimizer=optim.adam(0.01), sampler=T.sample)
    e_final = float(exact_energy(T.log_psi, final, N, connected))
    assert hist["energy"][-1] < hist["energy"][0]
    assert e_final >= e0 - 1e-4
    assert (e_final - e0) / abs(e0) < 2e-2


def test_attention_weights_are_causal_and_sum_to_one(params):
    out, att = T.logits(params, all_configs(N)[5], return_attention=True)
    assert att.shape == (1, 2, N, N)                         # (layers, heads, query, key)
    assert np.allclose(np.asarray(att.sum(axis=-1)), 1.0, atol=1e-5)    # each row is a softmax
    assert np.allclose(np.asarray(jnp.triu(att[0, 0], k=1)), 0.0)       # nothing above the diagonal
    assert out.shape == (N, 2)


# ---- relative positions -------------------------------------------------------------------

@pytest.fixture
def rel_params():
    return T.init_params(jax.random.PRNGKey(0), N, position="relative")


def _n_params(p):
    return sum(x.size for x in jax.tree_util.tree_leaves(p))


def test_relative_has_no_position_table_and_its_size_does_not_depend_on_n():
    p4 = T.init_params(jax.random.PRNGKey(0), 4, position="relative", max_dist=4)
    p9 = T.init_params(jax.random.PRNGKey(0), 9, position="relative", max_dist=4)
    assert "pos" not in p4
    assert p4["layers"][0]["rel"].shape == (2, 4)           # (heads, distances)
    assert _n_params(p4) == _n_params(p9)


def test_absolute_is_unchanged_by_the_new_option():
    # same random keys: the shared parts of the two kinds of parameters are identical
    a = T.init_params(jax.random.PRNGKey(5), N)
    r = T.init_params(jax.random.PRNGKey(5), N, position="relative")
    assert "pos" in a and "rel" not in a["layers"][0]
    assert np.allclose(np.asarray(a["embed"]), np.asarray(r["embed"]))
    assert np.allclose(np.asarray(a["W_out"]), np.asarray(r["W_out"]))


def test_relative_bias_depends_only_on_the_distance():
    rel = jax.random.normal(jax.random.PRNGKey(1), (2, 5))
    n = 7
    bias = np.asarray(T._relative_bias(rel, n))
    assert bias.shape == (2, n, n)
    for i in range(n):
        for j in range(i + 1):                               # the causal part, j <= i
            assert np.allclose(bias[:, i, j], np.asarray(rel[:, min(i - j, 4)]))   # clipped at 4
            if i + 1 < n:
                assert np.allclose(bias[:, i + 1, j + 1], bias[:, i, j])           # shift invariant


def test_relative_bias_changes_the_output():
    p = T.init_params(jax.random.PRNGKey(0), N, position="relative")
    q = jax.tree_util.tree_map(lambda x: x, p)
    q["layers"][0]["rel"] = q["layers"][0]["rel"].at[:, 1].set(3.0)
    s = all_configs(N)[7]
    assert not np.allclose(np.asarray(T.logits(p, s)), np.asarray(T.logits(q, s)))


def test_relative_is_normalised(rel_params):
    log_amp = jax.vmap(lambda s: T.log_psi(rel_params, s))(all_configs(N))
    assert float(jnp.sum(jnp.exp(2 * log_amp))) == pytest.approx(1.0, rel=1e-4)


def test_relative_parameters_work_for_a_different_chain_length(rel_params):
    # trained-for-4 parameters applied to 6 sites: still a normalised distribution
    log_amp = jax.vmap(lambda s: T.log_psi(rel_params, s))(all_configs(6))
    assert float(jnp.sum(jnp.exp(2 * log_amp))) == pytest.approx(1.0, rel=1e-4)


def test_absolute_parameters_refuse_a_different_chain_length(params):
    with pytest.raises(ValueError):
        T.logits(params, jnp.ones(6))


def test_relative_is_causal(rel_params):
    s = all_configs(N)[3]
    base = T.logits(rel_params, s)
    for i in range(N):
        for j in range(i, N):
            changed = T.logits(rel_params, s.at[j].multiply(-1.0))
            assert np.allclose(np.asarray(changed[: i + 1]), np.asarray(base[: i + 1]), atol=1e-6)


def test_relative_samples_follow_born_distribution_and_need_n(rel_params):
    samples = T.sample(rel_params, jax.random.PRNGKey(1), (32, 500), n=N)
    p = jnp.exp(2 * jax.vmap(lambda s: T.log_psi(rel_params, s))(all_configs(N)))
    weights = 2 ** jnp.arange(N - 1, -1, -1)
    idx = np.asarray(((1 - samples.reshape(-1, N)) / 2) @ weights).astype(int)
    empirical = np.bincount(idx, minlength=2**N) / idx.size
    assert 0.5 * np.abs(empirical - np.asarray(p)).sum() < 0.02
    with pytest.raises(ValueError):
        T.sample(rel_params, jax.random.PRNGKey(1), (2, 2))


def test_relative_gradient_is_finite_for_every_parameter(rel_params):
    grads = jax.grad(T.log_psi)(rel_params, all_configs(N)[2])
    for g in jax.tree_util.tree_leaves(grads):
        assert jnp.all(jnp.isfinite(g))


def test_relative_exact_training_with_adam_approaches_ed(rel_params, connected):
    e0 = ed.ground_energy(N, J, H)
    _, hist = train(T.log_psi, rel_params, N, connected, n_steps=250, optimizer=optim.adam(0.01))
    energy = np.array(hist["energy"])
    assert energy.min() >= e0 - 1e-4
    assert (energy[-1] - e0) / abs(e0) < 2e-2
