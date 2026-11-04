"""Hamiltonians as "connected configuration" functions.

A Hamiltonian is described by a Qiskit SparsePauliOp (a list of Pauli strings with
coefficients). `connected_from_pauli` turns it into a function

    connected(s) -> (s_primes, elements)

where, for a spin configuration s (entries +1 / -1, site i = qubit i):
    s_primes[t] : the configuration that Pauli string t connects s to
    elements[t] : the matrix element <s| c_t P_t |s_primes[t]>

so that  (H psi)(s) = sum_t elements[t] * psi(s_primes[t]).
The number of terms T is fixed, which keeps the function jit-friendly.
"""
import jax.numpy as jnp
from qiskit.quantum_info import SparsePauliOp


def tfim_pauli(n, j, h):
    """H = -j sum_i Z_i Z_{i+1} - h sum_i X_i on a ring of n >= 2 spins."""
    terms = [("ZZ", [i, (i + 1) % n], -j) for i in range(n)]
    terms += [("X", [i], -h) for i in range(n)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def heisenberg_pauli(n, jx=1.0, jy=1.0, jz=1.0):
    """H = sum_i (jx X_i X_{i+1} + jy Y_i Y_{i+1} + jz Z_i Z_{i+1}) on a ring."""
    terms = []
    for i in range(n):
        bond = [i, (i + 1) % n]
        terms += [("XX", bond, jx), ("YY", bond, jy), ("ZZ", bond, jz)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def connected_from_pauli(op):
    """Build connected(s) -> (s_primes, elements) from a SparsePauliOp.

    Per Pauli string P with coefficient c, and s' = s with the X and Y sites flipped:
        <s| P |s'> = prod_{Z sites} s_i * prod_{Y sites} (-i s_i)
    (Z gives the sign s_i, Y gives i*s_i on the way in, conjugated on the way back.)
    """
    x = jnp.asarray(op.paulis.x)          # (T, n) True where the string has X or Y
    z = jnp.asarray(op.paulis.z)          # (T, n) True where the string has Z or Y
    coeffs = jnp.asarray(op.coeffs)       # (T,)
    n_y = jnp.sum(x & z, axis=1)          # number of Y's in each string

    def connected(s):
        s_primes = jnp.where(x, -s, s)                       # (T, n)
        sign = jnp.prod(jnp.where(z, s, 1.0), axis=1)        # (T,)
        elements = coeffs * sign * (-1j) ** n_y
        return s_primes, elements

    return connected
