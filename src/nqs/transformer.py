"""Autoregressive transformer wavefunction for a chain of n spins.

    p(s) = prod_i p(s_i | s_<i)        each conditional is a 2-way softmax
    psi(s) = sqrt(p(s))                real and positive, normalised by construction

The network reads the shifted sequence [START, s_1, ..., s_{n-1}] and, at position i, outputs
the logits of s_i. A causal mask stops position i from seeing anything after it, so the output
at i depends on s_<i only. Samples are exact and independent (no Markov chain).

Hyperparameters are read from the array shapes in `params`, so params holds only arrays
and works directly with jax.grad. Spin +1 is bit 0, spin -1 is bit 1 (same as ed.py).
"""
from functools import partial

import jax
import jax.numpy as jnp

START = 2    # token id for the start symbol (spins use 0 and 1)


def _normal(key, shape, fan_in):
    return jax.random.normal(key, shape) / jnp.sqrt(fan_in)


def init_params(key, n, d_model=16, n_heads=2, d_ff=32, n_layers=1, out_scale=0.02):
    """Random parameters. d_model must be divisible by n_heads."""
    assert d_model % n_heads == 0
    d_head = d_model // n_heads
    keys = iter(jax.random.split(key, 3 + 6 * n_layers))
    params = {
        "embed": 0.1 * jax.random.normal(next(keys), (3, d_model)),
        "pos": 0.1 * jax.random.normal(next(keys), (n, d_model)),
        "layers": [],
        "ln_f_g": jnp.ones(d_model), "ln_f_b": jnp.zeros(d_model),
        "W_out": out_scale * jax.random.normal(next(keys), (d_model, 2)),
        "b_out": jnp.zeros(2),
    }
    for _ in range(n_layers):
        params["layers"].append({
            "ln1_g": jnp.ones(d_model), "ln1_b": jnp.zeros(d_model),
            "Wq": _normal(next(keys), (n_heads, d_model, d_head), d_model),
            "Wk": _normal(next(keys), (n_heads, d_model, d_head), d_model),
            "Wv": _normal(next(keys), (n_heads, d_model, d_head), d_model),
            "Wo": _normal(next(keys), (n_heads, d_head, d_model), d_model),
            "ln2_g": jnp.ones(d_model), "ln2_b": jnp.zeros(d_model),
            "W1": _normal(next(keys), (d_model, d_ff), d_model), "b1": jnp.zeros(d_ff),
            "W2": _normal(next(keys), (d_ff, d_model), d_ff), "b2": jnp.zeros(d_model),
        })
    return params


def _layer_norm(x, gain, bias, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mean) / jnp.sqrt(var + eps) + bias


def logits(params, s, return_attention=False):
    """(n, 2) logits: row i scores s_i = +1 (column 0) and s_i = -1 (column 1) given s_<i.

    With return_attention=True also returns the attention weights, shape (layers, heads, n, n).
    """
    n = params["pos"].shape[0]
    bits = ((1.0 - s) / 2.0).astype(jnp.int32)                    # +1 -> 0, -1 -> 1
    tokens = jnp.concatenate([jnp.array([START]), bits[:-1]])     # shift right by one
    x = params["embed"][tokens] + params["pos"]                   # (n, d_model)
    causal = jnp.tril(jnp.ones((n, n), dtype=bool))               # position i sees j <= i
    attention = []

    for layer in params["layers"]:
        h = _layer_norm(x, layer["ln1_g"], layer["ln1_b"])
        q = jnp.einsum("nd,hde->hne", h, layer["Wq"])
        k = jnp.einsum("nd,hde->hne", h, layer["Wk"])
        v = jnp.einsum("nd,hde->hne", h, layer["Wv"])
        scores = jnp.einsum("hne,hme->hnm", q, k) / jnp.sqrt(q.shape[-1])
        scores = jnp.where(causal, scores, -1e30)
        weights = jax.nn.softmax(scores, axis=-1)                 # (heads, n, n)
        attention.append(weights)
        heads = jnp.einsum("hnm,hme->hne", weights, v)
        x = x + jnp.einsum("hne,hed->nd", heads, layer["Wo"])    # sum over heads

        h = _layer_norm(x, layer["ln2_g"], layer["ln2_b"])
        x = x + jax.nn.gelu(h @ layer["W1"] + layer["b1"]) @ layer["W2"] + layer["b2"]

    x = _layer_norm(x, params["ln_f_g"], params["ln_f_b"])
    out = x @ params["W_out"] + params["b_out"]
    return (out, jnp.stack(attention)) if return_attention else out


def log_psi(params, s):
    """log psi(s) = 1/2 sum_i log p(s_i | s_<i)."""
    log_p = jax.nn.log_softmax(logits(params, s), axis=-1)
    bits = ((1.0 - s) / 2.0).astype(jnp.int32)
    return 0.5 * jnp.sum(log_p[jnp.arange(s.shape[0]), bits])


@partial(jax.jit, static_argnames="shape")
def sample(params, key, shape):
    """Exact, independent samples from |psi|^2, shape (*shape, n), by sampling site by site.

    Each pass runs the full network on the partly filled configuration; the causal mask
    hides the unfilled sites, so only s_<i influences the logits used for site i.
    """
    n = params["pos"].shape[0]

    def one(key):
        def body(i, carry):
            s, key = carry
            key, k = jax.random.split(key)
            bit = jax.random.categorical(k, logits(params, s)[i])
            return s.at[i].set(1.0 - 2.0 * bit), key
        s, _ = jax.lax.fori_loop(0, n, body, (jnp.zeros(n), key))
        return s

    total = 1
    for d in shape:
        total *= d
    flat = jax.vmap(one)(jax.random.split(key, total))
    return flat.reshape(*shape, n)
