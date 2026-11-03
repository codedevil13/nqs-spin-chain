# ed.py is to implement exact diagonalization. We implement this as a class 
# import qiskit Hamiltonian as the tensor product of paulis.
import numpy as np
import scipy.linalg as la

# Introduce Pauli Matrices
X = np.array([[0,1],[1,0]])
Y = np.array([[0,1j],[-1j,0]])
Z = np.array([[1,0],[0,-1]])
I = np.identity(2)

# Build site ops for the hamiltonian
def site_op(op, i, n):
    """
    Operator op at site i in n-spin chain. 
    Output: 2**n x 2**n effective operator
    """
    mat = 1
    for site in range(n): 
        if site==i:
            mat = np.kron(mat,op)
        else:
            mat = np.kron(mat,I)

    return mat

# Build the TFIM_Hamiltonian from siteops
def tfim_Hamiltonian(n,j,h):
    H = 0
    for i in range(n):
        H += -j*site_op(Z,i,n)@site_op(Z,(i+1)%n,n)

    for i in range(n):
        H += -h*site_op(X,i,n)

    return H

# Exact Diagonalization
def ground_state(n, j, h):
    H = tfim_Hamiltonian(n,j,h)
    e_val, e_vec = la.eigh(H)
    return e_val[0], e_vec[:, 0]

def ground_energy(n,j,h):
    ev,_ = ground_state(n,j,h)
    return ev

