"""Sparse exact diagonalisation of the TFIM ring and exact observables, up to n of about 24.

Same conventions as ed.py: site 0 is the most significant bit, bit 0 means spin +1.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def _spins(n):
    """Spin values (+-1) of every site for every basis state, shape (n, 2**n)."""
    k = np.arange(2**n)
    return np.array([1 - 2 * ((k >> (n - 1 - i)) & 1) for i in range(n)], dtype=np.int8)


def tfim_sparse(n, j, h):
    """H = -j sum Z_i Z_{i+1} - h sum X_i on a ring, as a scipy sparse matrix."""
    dim = 2**n
    k = np.arange(dim)
    s = _spins(n)
    diag = -j * sum(s[i].astype(np.float64) * s[(i + 1) % n] for i in range(n))
    rows = np.concatenate([k] * n)
    cols = np.concatenate([k ^ (1 << (n - 1 - i)) for i in range(n)])
    flips = sp.csr_matrix((np.full(rows.size, -h), (rows, cols)), shape=(dim, dim))
    return sp.diags(diag) + flips


def ground_state_sparse(n, j, h):
    """(E0, state vector) from Lanczos. The vector is real, normalised, with positive sum."""
    e, v = sla.eigsh(tfim_sparse(n, j, h), k=1, which="SA")
    vec = v[:, 0]
    return float(e[0]), vec * np.sign(vec.sum())


def state_observables(vec, n):
    """Exact observables of a state vector, averaged over the ring (translation invariance).

    zz[r] = <Z_i Z_{i+r}> for r = 0 .. n//2, mx = <X_i>, mz2 = <(sum_i Z_i / n)^2>.
    """
    p = np.abs(vec) ** 2
    p = p / p.sum()
    s = _spins(n).astype(np.float64)
    zz = np.array([np.mean([p @ (s[i] * s[(i + r) % n]) for i in range(n)])
                   for r in range(n // 2 + 1)])
    mz2 = float(p @ (s.sum(axis=0) / n) ** 2)
    k = np.arange(2**n)
    mx = np.mean([vec @ vec[k ^ (1 << (n - 1 - i))] for i in range(n)]) / (vec @ vec)
    return {"zz": zz, "mx": float(mx), "mz2": mz2}
