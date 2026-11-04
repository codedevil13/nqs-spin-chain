from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)   # must come before any array is made

X = jnp.array([[0., 1.], [1., 0.]])
Z = jnp.array([[1., 0.], [0., -1.]])
I = jnp.eye(2)

def site_op(op, i, n):          # unchanged: the loop is plain Python
    mat = jnp.ones((1, 1))
    for site in range(n):
        mat = jnp.kron(mat, op if site == i else I)
    return mat

@partial(jax.jit, static_argnums=0)
def tfim_hamiltonian(n, j, h):
    H = jnp.zeros((2**n, 2**n))
    for i in range(n):
        H += -j * site_op(Z, i, n) @ site_op(Z, (i + 1) % n, n)
        H += -h * site_op(X, i, n)
    return H

@partial(jax.jit, static_argnums=0)
def ground_state(n, j, h):
    e_val, e_vec = jnp.linalg.eigh(tfim_hamiltonian(n, j, h))
    return e_val[0], e_vec[:, 0]