import jax
import jax.numpy as jnp

def init_params(key, n, m, scale=0.05):
    """
    key,n,m, scale
    n : number of visible spins
    m : number of hidden spins
    scale: size of starting random numbers
    key : seed for rng

    output:
    a,b,W : Weights of NQS
    """
    ka, kb, kW = jax.random.split(key, 3)
    a = scale*jax.random.normal(ka, (n,))   # a made with seed ka (n,0)
    b = scale*jax.random.normal(kb, (m,))   # b made with seed kb (0,m)
    W = scale*jax.random.normal(kW, (m, n)) # W made with seed kW (m,n)

    return {"a": a, "b": b, "W": W}

def log_psi(params, s):
    """
        real layer with spins initiated. and params generated to virtual hidden layer
        output: log of state as the rbm state 
    """

    a = params["a"]
    b = params["b"]
    W = params["W"]

    theta = b + jnp.dot(W, s)

    result = jnp.dot(a,s) + jnp.sum(jnp.logaddexp(theta, -theta))

    return result


