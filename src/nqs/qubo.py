"""Travelling salesperson problem (TSP) as a QUBO, and a Hamiltonian for the VMC code.

Variables: x[c, t] = 1 if city c is visited at time t, for c, t = 1 .. n_cities-1. City 0 is
fixed at time 0, which removes the rotation symmetry and leaves m = (n_cities-1)^2 bits.

    E(x) = B * (tour length)  +  A * sum_c (1 - sum_t x_ct)^2  +  A * sum_t (1 - sum_c x_ct)^2

written as E(x) = x^T Q x + offset with x in {0, 1}. A feasible x (a valid tour) has zero
penalty, so E(x) is its length. Spins and bits are related by s = +1 <-> x = 0 (as elsewhere).
Formulation after Lucas, "Ising formulations of many NP problems", Front. Phys. 2, 5 (2014).
"""
import itertools

import jax.numpy as jnp
import numpy as np


def random_instance(n_cities, seed=0):
    """Random cities in the unit square. Returns (coordinates, distance matrix)."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n_cities, 2))
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    return pts, D


def tour_length(D, tour):
    """Length of the closed tour visiting `tour` in order and returning to its start."""
    return float(sum(D[a, b] for a, b in zip(tour, list(tour[1:]) + [tour[0]])))


def brute_force_tour(D):
    """Best tour starting at city 0, by trying all (n-1)! orders. Fine up to about n = 10."""
    n = len(D)
    best = min(itertools.permutations(range(1, n)), key=lambda p: tour_length(D, (0,) + p))
    best = (0,) + best
    return best, tour_length(D, best)


def tsp_qubo(D, penalty=None, distance_weight=1.0):
    """Return (Q, offset, penalty): symmetric Q of shape (m, m) and the constant offset.

    penalty defaults to 1.25 * max(D) * distance_weight. It must be large enough that no
    invalid assignment beats the best real tour: checked against brute force on 10 random
    instances each for 4 and 5 cities (1.0 * max(D) passed, 0.75 * max(D) failed half of them).
    """
    D = np.asarray(D, dtype=float)
    n = len(D)
    k = n - 1                                      # cities 1..k at times 1..k
    m = k * k
    A = 1.25 * D.max() * distance_weight if penalty is None else penalty
    B = distance_weight

    def idx(c, t):                                 # c, t in 1..k
        return (c - 1) * k + (t - 1)

    Q = np.zeros((m, m))
    offset = 0.0
    for c in range(1, n):                          # leg 0 -> city at time 1, and last -> 0
        Q[idx(c, 1), idx(c, 1)] += B * D[0, c]
        Q[idx(c, k), idx(c, k)] += B * D[c, 0]
    for t in range(1, k):                          # legs between time t and t+1
        for c in range(1, n):
            for c2 in range(1, n):
                if c != c2:
                    i, j = idx(c, t), idx(c2, t + 1)
                    Q[i, j] += B * D[c, c2] / 2
                    Q[j, i] += B * D[c, c2] / 2

    def add_exactly_one(indices):                  # A * (sum_i x_i - 1)^2, with x^2 = x
        nonlocal offset
        for i in indices:
            Q[i, i] += -A
        for i, j in itertools.combinations(indices, 2):
            Q[i, j] += A
            Q[j, i] += A
        offset += A

    for c in range(1, n):
        add_exactly_one([idx(c, t) for t in range(1, n)])
    for t in range(1, n):
        add_exactly_one([idx(c, t) for c in range(1, n)])
    return Q, offset, A


def qubo_energy(Q, offset, x):
    """E(x) = x^T Q x + offset for a bit vector x."""
    return x @ Q @ x + offset


def decode(x, n_cities):
    """Bits -> tour starting at 0, or None if the bits are not a valid tour."""
    k = n_cities - 1
    grid = np.asarray(x).reshape(k, k)            # grid[c-1, t-1]
    if not (np.all(grid.sum(axis=0) == 1) and np.all(grid.sum(axis=1) == 1)):
        return None
    return (0,) + tuple(int(np.argmax(grid[:, t])) + 1 for t in range(k))


def encode(tour, n_cities):
    """Tour starting at 0 -> bit vector x."""
    k = n_cities - 1
    grid = np.zeros((k, k))
    for t, c in enumerate(tour[1:]):
        grid[c - 1, t] = 1.0
    return grid.reshape(-1)


def qubo_connected(Q, offset):
    """Hamiltonian for the VMC code: H is diagonal, H(s) = E(x = (1 - s) / 2).

    connected(s) returns the single connected configuration s itself with matrix element
    H(s), so local_energy(s) = H(s) at the cost of one network evaluation.
    """
    Q = jnp.asarray(Q)

    def connected(s):
        x = (1.0 - s) / 2.0
        return s[None, :], jnp.array([x @ Q @ x + offset])

    return connected
