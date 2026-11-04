"""Plain classical baselines for QUBO problems, to judge the neural-network optimiser against.

Both work on bit vectors x in {0, 1}^m with E(x) = x^T Q x + offset (Q symmetric).
"""
import numpy as np


def random_search(Q, offset, n_samples, rng):
    """Best energy over `n_samples` uniformly random bit vectors. Returns (energy, x)."""
    m = len(Q)
    best_e, best_x = np.inf, None
    for start in range(0, n_samples, 4096):
        X = rng.integers(0, 2, size=(min(4096, n_samples - start), m)).astype(float)
        E = np.einsum("bi,ij,bj->b", X, Q, X) + offset
        k = int(E.argmin())
        if E[k] < best_e:
            best_e, best_x = float(E[k]), X[k].copy()
    return best_e, best_x


def simulated_annealing(Q, offset, n_steps, rng, t_start=2.0, t_end=0.02, x0=None):
    """Single-bit-flip Metropolis annealing with a geometric cooling schedule.

    Flipping bit i by d = 1 - 2 x_i changes the energy by 2 d (Q x)_i + Q_ii, so each step
    costs one row of Q. Returns (best energy seen, its x).
    """
    m = len(Q)
    x = rng.integers(0, 2, size=m).astype(float) if x0 is None else np.array(x0, float)
    e = float(x @ Q @ x + offset)
    Qx = Q @ x
    best_e, best_x = e, x.copy()
    cooling = (t_end / t_start) ** (1.0 / max(n_steps - 1, 1))
    t = t_start
    for _ in range(n_steps):
        i = rng.integers(m)
        d = 1.0 - 2.0 * x[i]
        delta = 2.0 * d * Qx[i] + Q[i, i]
        if delta <= 0 or rng.random() < np.exp(-delta / t):
            x[i] += d
            Qx += d * Q[:, i]
            e += delta
            if e < best_e - 1e-12:
                best_e, best_x = e, x.copy()
        t *= cooling
    return best_e, best_x
