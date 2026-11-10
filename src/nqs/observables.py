"""Observables of a trained wavefunction from samples s ~ |psi|^2 (TFIM ring).

zz[r]  <Z_i Z_{i+r}>, r = 0 .. n//2, averaged over the ring
mz2    <(sum_i Z_i / n)^2>, the squared magnetisation along z
mx     <X_i> averaged over sites: the mean of sum_i psi(s with spin i flipped) / psi(s) / n
energy the mean of the local energy per site (low variance: it vanishes for an eigenstate)

Samples have shape (n_chains, n_samples, n). Error bars come from the spread of per-chain
means, so samples within one chain may be correlated (Metropolis) as long as the chains are
independent. Chains are processed one at a time (jax.lax.map) to keep memory small.
"""
from functools import partial

import jax
import jax.numpy as jnp

from nqs.vmc import local_energy


def _x_local(log_psi, params, s):
    n = s.shape[0]
    flipped = jnp.where(jnp.eye(n, dtype=bool), -s[None, :], s[None, :])      # (n, n)
    log_ratio = jax.vmap(lambda sp: log_psi(params, sp))(flipped) - log_psi(params, s)
    return jnp.mean(jnp.exp(log_ratio))


@partial(jax.jit, static_argnames=("log_psi",))
def _chain_means_x(log_psi, params, samples):
    one_chain = lambda chain: jax.vmap(lambda s: _x_local(log_psi, params, s))(chain).mean()
    return jax.lax.map(one_chain, samples)                                    # (n_chains,)


@partial(jax.jit, static_argnames=("log_psi", "connected"))
def _chain_means_energy(log_psi, params, samples, connected):
    def one_chain(chain):
        e_loc = jax.vmap(lambda s: local_energy(log_psi, params, s, connected).real)(chain)
        return e_loc.mean()
    return jax.lax.map(one_chain, samples)                                     # (n_chains,)


def _mean_and_error(chain_means, axis=0):
    n_chains = chain_means.shape[axis]
    return chain_means.mean(axis=axis), chain_means.std(axis=axis, ddof=1) / jnp.sqrt(n_chains)


def sampled_energy(log_psi, params, samples, connected):
    """(energy per site, error bar) as the mean local energy over all samples."""
    n = samples.shape[-1]
    mean, err = _mean_and_error(_chain_means_energy(log_psi, params, samples, connected))
    return mean / n, err / n


def sampled_observables(log_psi, params, samples, max_x_per_chain=None):
    """{name: (mean, error bar)} for zz (array over r), mz2 and mx.

    max_x_per_chain limits how many samples per chain enter the mx estimate, which costs n
    network calls per sample (default: all).
    """
    n_chains, n_samples, n = samples.shape
    s = samples
    zz = jnp.stack([(s * jnp.roll(s, -r, axis=-1)).mean(axis=-1) for r in range(n // 2 + 1)],
                   axis=-1)                           # (n_chains, n_samples, n//2 + 1)
    mz2 = (s.sum(axis=-1) / n) ** 2
    sub = s if max_x_per_chain is None else s[:, :max_x_per_chain]
    return {"zz": _mean_and_error(zz.mean(axis=1)),
            "mz2": _mean_and_error(mz2.mean(axis=1)),
            "mx": _mean_and_error(_chain_means_x(log_psi, params, sub))}
