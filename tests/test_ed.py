import pytest
from nqs.ed import ground_energy
import numpy as np


def exact_energy(n, j, h):
    E0 = 0
    for m in range(n):                      # was: for j in range(n)
        k = (2*m + 1)*np.pi/n               # was: 2*j + 1
        E0 -= np.sqrt(j**2 + h**2 - 2*j*h*np.cos(k))   # was: +=
    return E0

@pytest.mark.parametrize("n",[4,6,8])
@pytest.mark.parametrize("h",[0.5,1.0,2.0])


def test_generic_jn(n,h):
    j = 1.0
    assert ground_energy(n,j,h) == pytest.approx(exact_energy(n,j,h))