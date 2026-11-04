"""Optimisers for VMC. Each one turns (configurations, weights, local energies) into a
parameter update, so the same optimiser works with exact enumeration (weights = p(s)) and
with Monte Carlo samples (weights = 1/M).

    sgd(eta)            theta <- theta - eta * dE/dtheta
    adam(lr)            Adam from optax (per-parameter adaptive step sizes)
    sr(eta, eps)        stochastic reconfiguration: theta <- theta - eta (S + eps I)^-1 F

An optimiser is a pair (init, update):
    init(params) -> state
    update(log_psi, params, state, configs, weights, e_loc) -> (new_params, new_state)
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax.flatten_util import ravel_pytree

from nqs.train import gradient_from_weights


class Optimizer(NamedTuple):
    init: Callable
    update: Callable


def flat_log_derivatives(log_psi, params, configs):
    """O_k(s) = d log psi(s) / d theta_k as a matrix (n_configs, n_params), plus the
    function that turns a flat parameter vector back into the params dict."""
    flat, unravel = ravel_pytree(params)
    grad_one = jax.grad(lambda v, s: log_psi(unravel(v), s))
    return jax.vmap(grad_one, in_axes=(None, 0))(flat, configs), unravel


def force_and_metric(O, e_loc, weights):
    """Energy, force F_k = <O_k E_loc> - <O_k><E_loc>, metric S_kl = <O_k O_l> - <O_k><O_l>."""
    e = jnp.sum(weights * e_loc)
    o_mean = weights @ O
    force = (weights * e_loc) @ O - e * o_mean
    metric = (O * weights[:, None]).T @ O - jnp.outer(o_mean, o_mean)
    return e, force, metric


def sr_direction(force, metric, eps):
    """Solve (S + eps I) delta = F. Never invert S: it is nearly singular."""
    return jnp.linalg.solve(metric + eps * jnp.eye(metric.shape[0]), force)


def sgd(eta):
    def init(params):
        return None

    def update(log_psi, params, state, configs, weights, e_loc):
        _, grads = gradient_from_weights(log_psi, params, configs, weights, e_loc)
        return jax.tree_util.tree_map(lambda q, g: q - eta * g, params, grads), state

    return Optimizer(init, update)


def adam(lr, b1=0.9, b2=0.999):
    tx = optax.adam(lr, b1=b1, b2=b2)

    def update(log_psi, params, state, configs, weights, e_loc):
        _, grads = gradient_from_weights(log_psi, params, configs, weights, e_loc)
        updates, state = tx.update(grads, state, params)
        return optax.apply_updates(params, updates), state

    return Optimizer(tx.init, update)


def sr(eta, eps=1e-3):
    """Stochastic reconfiguration. Uses F (half of dE/dtheta), as in the map, so eta is the
    imaginary-time step. The dense solve is fine up to a few hundred parameters."""
    def init(params):
        return None

    def update(log_psi, params, state, configs, weights, e_loc):
        O, unravel = flat_log_derivatives(log_psi, params, configs)
        _, force, metric = force_and_metric(O, e_loc, weights)
        flat, _ = ravel_pytree(params)
        return unravel(flat - eta * sr_direction(force, metric, eps)), state

    return Optimizer(init, update)
