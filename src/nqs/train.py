"""Gradient descent on the exact (fully enumerated) energy. Works for any log_psi and any
Hamiltonian given as a `connected` function, small n only.

Two interchangeable gradients:
    exact_grad       jax.grad straight through exact_energy
    covariance_grad  2 (<O E_loc> - <O><E_loc>), the formula that sampling will reuse
"""
import jax
import jax.numpy as jnp

from nqs.vmc import all_configs, exact_energy, local_energy


def _distribution(log_psi, params, n, connected):
    """Configs, their probabilities p(s) and real local energies E_loc(s)."""
    configs = all_configs(n)
    log_amp = jax.vmap(lambda s: log_psi(params, s))(configs)
    p = jax.nn.softmax(2.0 * log_amp)
    e_loc = jax.vmap(lambda s: local_energy(log_psi, params, s, connected))(configs).real
    return configs, p, e_loc


def energy_variance(log_psi, params, n, connected):
    """Var(E_loc) under p(s): zero exactly when psi is an eigenstate."""
    _, p, e_loc = _distribution(log_psi, params, n, connected)
    e = jnp.sum(p * e_loc)
    return jnp.sum(p * (e_loc - e) ** 2)


def exact_grad(log_psi, params, n, connected):
    """(energy, gradient) by autodiff through exact_energy."""
    return jax.value_and_grad(lambda p: exact_energy(log_psi, p, n, connected))(params)


def gradient_from_weights(log_psi, params, configs, weights, e_loc):
    """(energy, gradient) from dE/dtheta_k = 2 (<O_k E_loc> - <O_k><E_loc>).

    The averages <.> are weighted sums over `configs` with `weights` (summing to 1):
    p(s) for exact enumeration, 1/M for M samples drawn from p(s).
    """
    e = jnp.sum(weights * e_loc)
    O = jax.vmap(jax.grad(log_psi), in_axes=(None, 0))(params, configs)   # O_k(s) per config

    def force(o):
        o = o.reshape(o.shape[0], -1)                                     # (configs, params)
        return 2.0 * ((weights * e_loc) @ o - e * (weights @ o))

    grads = jax.tree_util.tree_map(lambda o, q: force(o).reshape(q.shape), O, params)
    return e, grads


def covariance_grad(log_psi, params, n, connected):
    """(energy, gradient) by the covariance formula, summing over all configurations."""
    configs, p, e_loc = _distribution(log_psi, params, n, connected)
    return gradient_from_weights(log_psi, params, configs, p, e_loc)


def train(log_psi, params, n, connected, eta=0.05, n_steps=500, grad_fn=exact_grad,
          optimizer=None):
    """Gradient-based training on the exact energy. Returns (final params, history).

    By default plain gradient descent with `grad_fn`. Pass `optimizer` (see nqs.optim) to use
    Adam or stochastic reconfiguration instead; then `eta` and `grad_fn` are ignored.
    history["energy"][i] is the energy before step i, history["variance"][i] is Var(E_loc).
    """
    if optimizer is None:
        @jax.jit
        def step(params, state):
            e, grads = grad_fn(log_psi, params, n, connected)
            var = energy_variance(log_psi, params, n, connected)
            new_params = jax.tree_util.tree_map(lambda q, g: q - eta * g, params, grads)
            return new_params, state, e, var

        state = None
    else:
        @jax.jit
        def step(params, state):
            configs, p, e_loc = _distribution(log_psi, params, n, connected)
            e = jnp.sum(p * e_loc)
            var = jnp.sum(p * (e_loc - e) ** 2)
            new_params, state = optimizer.update(log_psi, params, state, configs, p, e_loc)
            return new_params, state, e, var

        state = optimizer.init(params)

    energies, variances = [], []
    for _ in range(n_steps):
        params, state, e, var = step(params, state)
        energies.append(float(e))
        variances.append(float(var))
    return params, {"energy": energies, "variance": variances}
