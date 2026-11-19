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


# ---- Heisenberg and J1-J2 chains in the Sz = 0 sector -------------------------------------

def sz0_basis(n):
    """Indices k (ascending) of the configurations with n/2 up spins: bit 0 means spin +1, site 0
    is the most significant bit, as everywhere in this repo."""
    k = np.arange(2**n)
    down = np.zeros(2**n, dtype=np.int8)
    for b in range(n):
        down += ((k >> b) & 1).astype(np.int8)
    return k[down == n // 2]


def j1j2_sz0(n, j1=1.0, j2=0.0):
    """H = j1 sum_i s_i.s_{i+1} + j2 sum_i s_i.s_{i+2} (ring, s.s = XX + YY + ZZ) restricted to Sz = 0.

    Returns (H as a scipy sparse matrix, basis) where basis[r] is the configuration index of row r.
    Diagonal: j s_a s_b. A bond with antiparallel spins swaps them with matrix element 2 j.
    Same bond convention and units as nqs.hamiltonian.j1j2_pauli. Needs even n.
    """
    assert n % 2 == 0
    basis = sz0_basis(n)
    dim = basis.size
    index = np.full(2**n, -1, dtype=np.int64)
    index[basis] = np.arange(dim)
    diag = np.zeros(dim)
    rows, cols, vals = [], [], []
    for dist, j in ((1, j1), (2, j2)):
        if j == 0:
            continue
        for i in range(n):
            a, b = i, (i + dist) % n
            bit_a = (basis >> (n - 1 - a)) & 1
            bit_b = (basis >> (n - 1 - b)) & 1
            diag += j * (1 - 2 * bit_a) * (1 - 2 * bit_b)
            src = np.nonzero(bit_a != bit_b)[0]
            swapped = basis[src] ^ ((1 << (n - 1 - a)) | (1 << (n - 1 - b)))
            rows.append(src)
            cols.append(index[swapped])
            vals.append(np.full(src.size, 2.0 * j))
    off = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(dim, dim))
    return (sp.diags(diag) + off).tocsr(), basis


def ground_state_j1j2_sz0(n, j1=1.0, j2=0.0):
    """(E0, amplitudes on the Sz = 0 basis, basis). The overall sign is fixed so that the amplitude
    of largest magnitude is positive; the relative signs are the sign structure of the state."""
    h, basis = j1j2_sz0(n, j1, j2)
    e, v = sla.eigsh(h, k=1, which="SA")
    vec = v[:, 0]
    return float(e[0]), vec * np.sign(vec[np.argmax(np.abs(vec))]), basis


def embed_sz0(vec, basis, n):
    """Full 2**n amplitude vector (zero outside Sz = 0), in the order of nqs.vmc.all_configs."""
    full = np.zeros(2**n)
    full[basis] = vec
    return full
