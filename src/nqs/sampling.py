"""Metropolis sampling of |psi(s)|^2 and the Monte Carlo (sampled) energy and gradient.

Many independent chains run side by side (jax.vmap). Chain states persist between
training steps, so after the first step only a short burn-in is needed.
"""
from functools import partial

import jax
import jax.numpy as jnp

from nqs.optim import sgd
from nqs.train import gradient_from_weights
from nqs.vmc import local_energy


def init_chains(key, n_chains, n):
    """Random starting configurations, shape (n_chains, n), entries +1 / -1."""
    return jnp.where(jax.random.bernoulli(key, 0.5, (n_chains, n)), 1.0, -1.0)


def init_chains_sz0(key, n_chains, n):
    """Random starting configurations with exactly n/2 up spins (total Sz = 0), shape (n_chains, n)."""
    base = jnp.where(jnp.arange(n) < n // 2, 1.0, -1.0)
    return jax.vmap(lambda k: jax.random.permutation(k, base))(jax.random.split(key, n_chains))


def _swap_step(log_psi, params, s, key):
    """Propose swapping one random up spin with one random down spin (keeps Sz fixed), accept with
    probability min(1, |psi(s')|^2/|psi(s)|^2). The proposal is symmetric: with n/2 up and n/2 down
    spins, every (up, down) pair is chosen with probability 1/(n/2)^2 in both directions."""
    k_up, k_down, k_u = jax.random.split(key, 3)
    i = jax.random.categorical(k_up, jnp.where(s > 0, 0.0, -jnp.inf))
    j = jax.random.categorical(k_down, jnp.where(s < 0, 0.0, -jnp.inf))
    s_new = s.at[i].set(-1.0).at[j].set(1.0)
    log_ratio = 2.0 * (log_psi(params, s_new) - log_psi(params, s))
    accept = jnp.log(jax.random.uniform(k_u)) < log_ratio
    return jnp.where(accept, s_new, s), accept


def _flip_step(log_psi, params, s, key):
    """Propose flipping one random spin, accept with probability min(1, |psi(s')|^2/|psi(s)|^2)."""
    k_site, k_u = jax.random.split(key)
    i = jax.random.randint(k_site, (), 0, s.shape[0])
    s_new = s.at[i].multiply(-1.0)
    log_ratio = 2.0 * (log_psi(params, s_new) - log_psi(params, s))
    accept = jnp.log(jax.random.uniform(k_u)) < log_ratio
    return jnp.where(accept, s_new, s), accept


@partial(jax.jit, static_argnames=("log_psi", "n_samples", "burn_in", "thin", "move"))
def sample(log_psi, params, states, key, n_samples, burn_in, thin, move="flip"):
    """Advance every chain: `burn_in` flip attempts (discarded), then `n_samples` samples,
    one every `thin` flip attempts.

    move: "flip" (flip one spin) or "swap" (swap an up and a down spin: keeps total Sz, the chains
    must start in one Sz sector, see init_chains_sz0).

    Returns (samples (n_chains, n_samples, n), final states (n_chains, n), acceptance rate).
    """
    n_chains = states.shape[0]
    step = {"flip": _flip_step, "swap": _swap_step}[move]

    def advance(s, key, n_steps):
        def body(carry, k):
            s, acc = carry
            s, a = step(log_psi, params, s, k)
            return (s, acc + a.astype(jnp.int32)), None
        (s, acc), _ = jax.lax.scan(body, (s, jnp.zeros((), jnp.int32)),
                                   jax.random.split(key, n_steps))
        return s, acc

    def one_chain(s, key):
        k_burn, k_run = jax.random.split(key)
        s, acc_burn = advance(s, k_burn, burn_in)

        def body(carry, k):
            s, acc = carry
            s, a = advance(s, k, thin)
            return (s, acc + a), s

        (s, acc), samples = jax.lax.scan(body, (s, jnp.zeros((), jnp.int32)),
                                         jax.random.split(k_run, n_samples))
        return samples, s, acc + acc_burn

    samples, new_states, acc = jax.vmap(one_chain)(states, jax.random.split(key, n_chains))
    rate = jnp.sum(acc) / (n_chains * (burn_in + n_samples * thin))
    return samples, new_states, rate


@partial(jax.jit, static_argnames=("log_psi", "connected"))
def sampled_stats(log_psi, params, samples, connected):
    """Flattened samples, their uniform weights 1/M, and E_loc for each, plus the error bar.

    The error bar comes from the spread of the per-chain means, so it stays honest when
    neighbouring samples within a chain are correlated (chains are independent).
    """
    n_chains, n_samples, n = samples.shape
    flat = samples.reshape(-1, n)
    e_loc = jax.vmap(lambda s: local_energy(log_psi, params, s, connected))(flat).real
    weights = jnp.full(flat.shape[0], 1.0 / flat.shape[0])
    chain_means = e_loc.reshape(n_chains, n_samples).mean(axis=1)
    err = jnp.std(chain_means, ddof=1) / jnp.sqrt(n_chains)
    return flat, weights, e_loc, err


def sampled_estimates(log_psi, params, samples, connected):
    """Monte Carlo (energy, error bar, variance of E_loc, gradient) from samples."""
    flat, weights, e_loc, err = sampled_stats(log_psi, params, samples, connected)
    e, grads = gradient_from_weights(log_psi, params, flat, weights, e_loc)
    return e, err, jnp.var(e_loc), grads


def train_sampled(log_psi, params, n, connected, key, eta=0.05, n_steps=300,
                  n_chains=64, n_samples=32, burn_in=None, first_burn_in=None, thin=None,
                  optimizer=None, sampler=None, move="flip"):
    """Training with Monte Carlo estimates of the energy and gradient.

    optimizer: an Optimizer from nqs.optim (sgd, adam or sr); default plain gradient
    descent with step `eta`. sampler: optional function (params, key, shape) -> samples of
    shape (*shape, n), for wavefunctions that sample exactly (nqs.transformer.sample); then
    no Markov chain is run and thin / burn_in are unused. Otherwise Metropolis, with defaults
    thin = n (one sweep), burn_in = 2 sweeps per step, first_burn_in = 50 sweeps.
    move: "flip" (default) or "swap" for Metropolis; "swap" keeps total Sz = 0 (even n), the
    right choice for Heisenberg-type Hamiltonians.
    Returns (final params, history) with energy, error, variance, acceptance per step.
    """
    thin = thin or n
    burn_in = 2 * n if burn_in is None else burn_in
    first_burn_in = 50 * n if first_burn_in is None else first_burn_in
    if optimizer is None:
        optimizer = sgd(eta)
    update = jax.jit(optimizer.update, static_argnums=0)
    opt_state = optimizer.init(params)

    key, k0 = jax.random.split(key)
    states = (init_chains_sz0 if move == "swap" else init_chains)(k0, n_chains, n)
    history = {"energy": [], "error": [], "variance": [], "acceptance": []}
    for i in range(n_steps):
        key, k = jax.random.split(key)
        if sampler is None:
            samples, states, rate = sample(log_psi, params, states, k, n_samples,
                                           first_burn_in if i == 0 else burn_in, thin, move)
        else:
            samples, rate = sampler(params, k, (n_chains, n_samples)), 1.0   # nothing rejected
        flat, weights, e_loc, err = sampled_stats(log_psi, params, samples, connected)
        history["energy"].append(float(jnp.sum(weights * e_loc)))
        history["error"].append(float(err))
        history["variance"].append(float(jnp.var(e_loc)))
        history["acceptance"].append(float(rate))
        params, opt_state = update(log_psi, params, opt_state, flat, weights, e_loc)
    return params, history
