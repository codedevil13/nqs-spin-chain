"""Variational annealing: minimise the free energy F = <E> + T <log p> instead of <E>.

For a diagonal (classical) Hamiltonian the ground state is a single configuration, so plain
energy minimisation tends to collapse onto the first decent configuration it finds. The
entropy term keeps the distribution wide while T is large; lowering T to 0 then squeezes it
onto low-energy configurations. With psi = sqrt(p), log p = 2 log psi and

    grad F = 2 ( <O (E_loc + T log p)> - <O> <E_loc + T log p> )

i.e. the usual covariance formula with E_loc replaced by E_loc + 2 T log psi, so every
optimiser in nqs.optim works unchanged. Needs exact sampling and a normalised psi
(the autoregressive transformer), because log p must be the true log-probability.
Idea after Hibat-Allah et al., variational neural annealing, Nat. Mach. Intell. 3, 952 (2021).
"""
import jax
import jax.numpy as jnp
import numpy as np

from nqs.sampling import sampled_stats


def linear_schedule(t_start, t_end, n_steps):
    """Temperature at step i, falling linearly from t_start to t_end."""
    return lambda i: t_start + (t_end - t_start) * i / max(n_steps - 1, 1)


def train_annealed(log_psi, params, n, connected, key, sampler, optimizer, n_steps=500,
                   temperature=(1.0, 0.0), n_chains=16, n_samples=32, metric_fn=None):
    """Free-energy training with exact samples.

    temperature: (t_start, t_end) for a linear schedule, or a function step -> T.
    metric_fn: optional function (samples, shape (M, n)) -> dict of floats, recorded per step.
    Returns (final params, history, best) where best = (lowest sampled energy, its configuration).
    history has energy, entropy (-<log p>), temperature, batch_min, plus any metric_fn keys.
    """
    if not callable(temperature):
        temperature = linear_schedule(*temperature, n_steps)
    update = jax.jit(optimizer.update, static_argnums=0)
    opt_state = optimizer.init(params)
    history = {"energy": [], "entropy": [], "temperature": [], "batch_min": []}
    best_e, best_s = np.inf, None

    for i in range(n_steps):
        key, k = jax.random.split(key)
        t = temperature(i)
        samples = sampler(params, k, (n_chains, n_samples))
        flat, weights, e_loc, _ = sampled_stats(log_psi, params, samples, connected)
        log_p = 2.0 * jax.vmap(lambda s: log_psi(params, s))(flat)
        params, opt_state = update(log_psi, params, opt_state, flat, weights, e_loc + t * log_p)

        j = int(jnp.argmin(e_loc))
        if float(e_loc[j]) < best_e:
            best_e, best_s = float(e_loc[j]), np.asarray(flat[j])
        history["energy"].append(float(jnp.mean(e_loc)))
        history["entropy"].append(float(-jnp.mean(log_p)))
        history["temperature"].append(float(t))
        history["batch_min"].append(float(e_loc[j]))
        if metric_fn is not None:
            for name, value in metric_fn(np.asarray(flat)).items():
                history.setdefault(name, []).append(float(value))
    return params, history, (best_e, best_s)
