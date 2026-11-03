import pytest
from nqs.ed import ground_energy


def test_zero_field_gives_minus_jn():
    assert ground_energy(3, 1.0, 0.0) == pytest.approx(-3.0)

def test_zero_site_gives_minus_jn():
    assert ground_energy(3, 0.0, 1.5) == pytest.approx(-4.5)

