import pytest

jax = pytest.importorskip("jax")

from nqs import ed
from nqs import jed as ed_jax


@pytest.mark.parametrize("n", [4, 6])
def test_jax_matches_numpy(n):
    e_np, _ = ed.ground_state(n, 1.0, 0.7)
    e_jx, _ = ed_jax.ground_state(n, 1.0, 0.7)
    assert float(e_jx) == pytest.approx(e_np, rel=1e-9)