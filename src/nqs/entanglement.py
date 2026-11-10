"""Entanglement entropy of a wavefunction on a ring of n spins, by exact enumeration (n up to about 20).

The full amplitude vector is built from a trained log_psi, normalised, and cut into a block
of n_a contiguous sites (sites 0 .. n_a-1, the most significant bits in the repo's ordering)
and the rest. The Schmidt values are the singular values of the (2^n_a x 2^(n-n_a)) matrix.
"""
from functools import partial

import jax
import numpy as np

from nqs.vmc import all_configs


@partial(jax.jit, static_argnames=("log_psi",))
def _log_amp_chunk(log_psi, params, configs):
    return jax.vmap(lambda s: log_psi(params, s))(configs)


def amplitudes(log_psi, params, n, chunk=2**16):
    """Normalised amplitude vector over all 2^n configurations, in all_configs order."""
    configs = all_configs(n)
    parts = [_log_amp_chunk(log_psi, params, configs[i:i + chunk]) for i in range(0, 2**n, chunk)]
    log_amp = np.concatenate([np.asarray(p) for p in parts]).astype(np.float64)
    psi = np.exp(log_amp - log_amp.max())
    return psi / np.linalg.norm(psi)


def schmidt_probabilities(vec, n, n_a=None):
    """Squared Schmidt coefficients across a cut after the first n_a sites."""
    n_a = n // 2 if n_a is None else n_a
    s = np.linalg.svd(np.asarray(vec).reshape(2**n_a, 2**(n - n_a)), compute_uv=False)
    p = s**2
    return p / p.sum()


def von_neumann_entropy(vec, n, n_a=None):
    """S = -sum p ln p over the Schmidt probabilities (natural logarithm)."""
    p = schmidt_probabilities(vec, n, n_a)
    p = p[p > 1e-15]
    return float(-(p * np.log(p)).sum())


def renyi2_entropy(vec, n, n_a=None):
    """S_2 = -ln sum p^2."""
    p = schmidt_probabilities(vec, n, n_a)
    return float(-np.log((p**2).sum()))
