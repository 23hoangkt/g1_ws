"""The carried tote as the depth camera sees it from above (pure numpy).  Run: venv/bin/python -m pytest sim/test_tote_perception.py"""
import math

import numpy as np
import pytest

from tote_perception import tote_from_top


def nose(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0.0, -math.sin(a)], [0.0, 1.0, 0.0], [math.sin(a), 0.0, math.cos(a)]])


def face(c, R, rng, n=2500, noise=0.0015):
    """Points on the top of a tote and on the board / floor beyond its front edge."""
    top = np.column_stack([rng.uniform(-0.12, 0.15, n), rng.uniform(-0.2, 0.2, n), np.full(n, 0.10)]) @ R.T + c
    back = np.column_stack([rng.uniform(0.45, 0.9, n), rng.uniform(-0.3, 0.3, n), rng.uniform(-0.1, 0.02, n)])
    return np.vstack([top, back]) + rng.normal(0, noise, (2 * n, 3))


@pytest.mark.parametrize("pitch", (-25, -12, 0, 12))
def test_pitch_and_place_are_found_though_the_robot_believes_the_tote_level(pitch):
    rng = np.random.default_rng(1)
    c = np.array([0.30, 0.0, 0.20])
    got = tote_from_top(face(c + [0.012, 0.0, -0.01], nose(pitch), rng), c, np.eye(3), pixel=0.0)
    assert got is not None
    assert math.degrees(math.asin(got[1][2, 0])) == pytest.approx(pitch, abs=0.7)
    assert np.linalg.norm(got[0] - (c + [0.012, 0.0, -0.01])) < 0.006


def test_no_tote_no_answer():
    rng = np.random.default_rng(2)
    assert tote_from_top(np.column_stack([rng.uniform(0, 1, 3000), rng.uniform(-1, 1, 3000), np.full(3000, -0.7)]), np.array([0.3, 0, 0.2]), np.eye(3)) is None
