"""Hand-checked volumes and areas of the synthetic test parts (mm, mm^2, mm^3)."""
import numpy as np
import pytest

import parts

S3 = np.sqrt(3.0)


def test_cube():
    m = parts.cube(10)
    assert m.is_watertight
    assert m.volume == pytest.approx(1000.0)
    assert m.area == pytest.approx(600.0)
    assert m.bounds[0][2] == pytest.approx(0.0)


def test_ledge_part():
    # cross-section = 10x10 square + wedge 1/2 * 5 * 5/sqrt3; extruded 10 mm
    m = parts.ledge_part()
    assert m.is_watertight
    assert m.volume == pytest.approx(10 * (100 + 25 / (2 * S3)))  # 1072.17
    # caps 2(100 + 25/(2 sqrt3)) + bottom 100 + back 100 + top 150
    # + front 10(10 - 5/sqrt3) + underside 10 * 10/sqrt3 = 650 + 75/sqrt3
    assert m.area == pytest.approx(650 + 75 / S3)  # 693.30


def test_thin_wall_part():
    m = parts.thin_wall_part()
    assert m.is_watertight
    assert m.volume == pytest.approx(10 * 10 * 5 + 0.4 * 10 * 5)  # 520
    assert m.bounds[1] == pytest.approx([10, 10, 10])


def test_cube_with_sealed_sphere():
    m = parts.cube_with_sealed_sphere(10, 3)
    assert m.is_watertight
    # icosphere (subdiv 4) volume is within 0.5 % below 4/3 pi R^3
    v_sphere = 1000 - m.volume
    assert v_sphere == pytest.approx(4 / 3 * np.pi * 27, rel=5e-3)
    assert v_sphere < 4 / 3 * np.pi * 27
