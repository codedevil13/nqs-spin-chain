"""Variational Monte Carlo pieces that work for any Hamiltonian and any log_psi.

log_psi(params, s) -> log amplitude of one configuration s (entries +1 / -1).
connected(s) -> (s_primes, elements), see nqs.hamiltonian.
"""
import jax
import jax.numpy as jnp


def all_configs(n):
    """All 2**n configurations, shape (2**n, n), entries +1 / -1.

    Same order as ed.py: site 0 is the most significant bit, row 0 is all up.
    """
    k = jnp.arange(2**n)[:, None]
    shifts = jnp.arange(n - 1, -1, -1)[None, :]
    bits = (k >> shifts) & 1
    return (1 - 2 * bits).astype(jnp.float32)


def local_energy(log_psi, params, s, connected):
    """E_loc(s) = sum_{s'} H_{s s'} psi(s') / psi(s)."""
    s_primes, elements = connected(s)
    log_ratio = jax.vmap(lambda sp: log_psi(params, sp))(s_primes) - log_psi(params, s)
    return jnp.sum(elements * jnp.exp(log_ratio))


def exact_energy(log_psi, params, n, connected):
    """E = sum_s p(s) E_loc(s) over all 2**n configurations (small n only)."""
    configs = all_configs(n)
    log_amp = jax.vmap(lambda s: log_psi(params, s))(configs)
    p = jax.nn.softmax(2.0 * log_amp)                     # |psi|^2, normalised, stable
    e_loc = jax.vmap(lambda s: local_energy(log_psi, params, s, connected))(configs)
    return jnp.sum(p * e_loc).real
