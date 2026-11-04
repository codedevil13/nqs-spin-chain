import math

import jax
import jax.numpy as jnp
import pytest
from nqs.rbm import init_params, log_psi


def zero_params(n, m):
    return {"a": jnp.zeros(n), "b": jnp.zeros(m), "W": jnp.zeros((m, n))}


def test_init_shapes():
    params = init_params(jax.random.PRNGKey(0), 3, 4)
    assert params["a"].shape == (3,)
    assert params["b"].shape == (4,)
    assert params["W"].shape == (4, 3)


def test_init_same_key_same_params():
    p1 = init_params(jax.random.PRNGKey(7), 3, 3)
    p2 = init_params(jax.random.PRNGKey(7), 3, 3)
    for name in ("a", "b", "W"):
        assert jnp.array_equal(p1[name], p2[name])


def test_init_respects_scale():
    params = init_params(jax.random.PRNGKey(0), 50, 50, scale=0.05)
    for name in ("a", "b", "W"):
        assert float(jnp.std(params[name])) == pytest.approx(0.05, rel=0.2)


def test_log_psi_returns_scalar():
    params = init_params(jax.random.PRNGKey(0), 3, 3)
    out = log_psi(params, jnp.array([1., 1., -1.]))
    assert out.shape == ()


@pytest.mark.parametrize("s", [[1., 1., 1.], [1., 1., -1.], [-1., 1., -1.]])
def test_zero_params_give_m_log2(s):
    n, m = 3, 4
    out = log_psi(zero_params(n, m), jnp.array(s))
    assert float(out) == pytest.approx(m * math.log(2.0), rel=1e-5)


def test_flip_symmetry_without_visible_bias():
    # a = b = 0: cosh is even, so flipping every spin leaves log psi unchanged
    params = init_params(jax.random.PRNGKey(1), 5, 5, scale=0.5)
    params["a"] = jnp.zeros(5)
    params["b"] = jnp.zeros(5)
    s = jnp.array([1., -1., 1., 1., -1.])
    assert float(log_psi(params, s)) == pytest.approx(float(log_psi(params, -s)), rel=1e-5)


@pytest.mark.parametrize("w", [0.1, 0.5, 1.0])
def test_two_spin_hand_example(w):
    # N=2, M=1, a=b=0, W=[w, w]: psi(++) = 2cosh(2w), psi(+-) = 2
    params = {"a": jnp.zeros(2), "b": jnp.zeros(1), "W": jnp.array([[w, w]])}
    aligned = log_psi(params, jnp.array([1., 1.]))
    anti = log_psi(params, jnp.array([1., -1.]))
    assert float(aligned) == pytest.approx(math.log(2 * math.cosh(2 * w)), rel=1e-5)
    assert float(anti) == pytest.approx(math.log(2.0), rel=1e-5)
    assert aligned > anti


def test_visible_bias_adds_a_dot_s():
    # W = 0, b = 0: log psi = a . s + M log 2
    params = {"a": jnp.array([0.3, -0.2]), "b": jnp.zeros(2), "W": jnp.zeros((2, 2))}
    s = jnp.array([1., -1.])
    expected = 0.3 * 1 + (-0.2) * (-1) + 2 * math.log(2.0)
    assert float(log_psi(params, s)) == pytest.approx(expected, rel=1e-5)


def test_no_overflow_for_large_weights():
    params = {"a": jnp.zeros(1), "b": jnp.zeros(1), "W": jnp.array([[1000.]])}
    out = log_psi(params, jnp.array([1.]))
    assert jnp.isfinite(out)
    assert float(out) == pytest.approx(1000.0, rel=1e-4)


def test_gradient_is_finite():
    # training needs d log psi / d params, so make sure autodiff works end to end
    params = init_params(jax.random.PRNGKey(2), 4, 4, scale=0.1)
    s = jnp.array([1., -1., 1., -1.])
    grads = jax.grad(log_psi)(params, s)
    for name in ("a", "b", "W"):
        assert grads[name].shape == params[name].shape
        assert jnp.all(jnp.isfinite(grads[name]))
