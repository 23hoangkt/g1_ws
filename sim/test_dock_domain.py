"""Unit tests for dock_domain.py (pure logic: no MuJoCo, no ROS).  Run: venv/bin/python -m pytest sim/test_dock_domain.py"""
import math

import numpy as np
import pytest

from dock_domain import (ArrivalDetector, DockController, Goal, MovingAverage, Params, PoseSensor, SensorSpec,
                         body_error, wrap, window_stats)

G = Goal(0.0, 0.0, 0.0)


def test_wrap():
    assert wrap(3 * math.pi) == pytest.approx(-math.pi) or wrap(3 * math.pi) == pytest.approx(math.pi)
    assert wrap(0.3) == pytest.approx(0.3)
    assert wrap(-0.3 + 2 * math.pi) == pytest.approx(-0.3)


def test_body_error_frames():
    # robot 2 m east of the goal facing west: the goal is straight ahead
    ex, ey, ew = body_error(G, (2.0, 0.0, math.pi))
    assert (ex, ey) == pytest.approx((2.0, 0.0), abs=1e-9) and abs(ew) == pytest.approx(math.pi)
    # robot 1 m south of the goal facing east: the goal is on its left
    ex, ey, _ = body_error(G, (0.0, -1.0, 0.0))
    assert (ex, ey) == pytest.approx((0.0, 1.0), abs=1e-9)


def test_moving_average_survives_yaw_wrap():
    ma = MovingAverage(4)
    out = [ma.update((0.0, 0.0, y)) for y in (math.pi - 0.05, -math.pi + 0.05, math.pi - 0.05, -math.pi + 0.05)]
    assert abs(abs(out[-1][2]) - math.pi) < 0.06      # still near +-pi, not near 0


def test_far_phase_drives_toward_goal_and_respects_limits():
    c = DockController(G, "p")
    cmds = [c.step((5.0, 0.0, math.pi)) for _ in range(200)]   # goal dead ahead
    vx = [k[0] for k in cmds]
    assert vx[-1] == pytest.approx(Params().vmax, abs=1e-6)
    assert all(abs(b - a) <= Params().acc * 0.02 + 1e-9 for a, b in zip(vx, vx[1:]))   # rate limited


def test_integral_is_bounded():
    c = DockController(G, "pi")
    for _ in range(5000):                                       # stuck 20 cm ahead of the goal for 100 s
        c.step((-0.2, 0.0, 0.0))
    assert abs(c.i[0]) * Params().ki <= Params().i_max + 1e-9


def test_stop_mode_freezes_inside_tolerance():
    c = DockController(G, "stop")
    for _ in range(200):
        c.step((-0.5, 0.0, 0.0))                                # 50 cm short of the goal, already facing it
    assert not c.frozen and c.cmd[0] > 0.3                      # was driving
    c.step((0.02, 0.01, 0.0))                                   # inside 5 cm / 5 deg
    assert c.frozen
    for _ in range(100):                                        # the command ramps to zero (rate limited) ...
        out = c.step((1.0, 1.0, 0.0))                           # ... and stays frozen even if the pose leaves the tolerance
    assert out == (0.0, 0.0, 0.0)


def test_arrival_needs_a_sustained_hold():
    det = ArrivalDetector(G, 0.03, math.radians(3), avg_ticks=10, hold_ticks=20)
    assert not any(det.update((0.01, 0.0, 0.0)) for _ in range(15))
    assert any(det.update((0.01, 0.0, 0.0)) for _ in range(20))
    det2 = ArrivalDetector(G, 0.03, math.radians(3), avg_ticks=10, hold_ticks=20)
    assert not any(det2.update((0.2, 0.0, 0.0)) for _ in range(100))


def test_window_stats_separates_sway_from_offset():
    t = np.arange(250) * 0.02
    sway = 0.02 * np.sin(2 * math.pi * t / 0.8)                  # +-2 cm gait sway around the goal
    poses = [(x, 0.0, 0.0) for x in sway]
    s = window_stats(poses[40:], G, history=poses[:40])
    assert s["inst_max"] == pytest.approx(0.02, abs=2e-3)
    assert s["avg_max"] < 0.002                                  # a full-period average cancels the sway
    cold = window_stats(poses[40:], G)                           # without history the first period is biased
    assert cold["avg_max"] > 5 * s["avg_max"]


# ---- PoseSensor -------------------------------------------------------------------------------------------
def test_sensor_default_is_transparent():
    s = PoseSensor(SensorSpec(), seed=1)
    for k in range(10):
        p = (0.1 * k, -0.2 * k, 0.01 * k)
        assert s.measure(p) == pytest.approx(p)


def test_sensor_latency_and_rate():
    s = PoseSensor(SensorSpec(rate_hz=10, latency_s=0.1), seed=1)      # an update every 5 ticks, 5 ticks old
    out = [s.measure((float(k), 0.0, 0.0))[0] for k in range(20)]
    assert out[:10] == [0.0] * 10                                      # tick 0 and tick 5 both deliver the pose of tick 0
    assert out[10:15] == [5.0] * 5                                     # tick 10 delivers the pose of tick 5, held for 5 ticks
    assert out[15] == 10.0


def test_sensor_bias_has_the_requested_size():
    x, y, w = PoseSensor(SensorSpec(bias_pos=0.03, bias_yaw=0.05), seed=7).measure((0.0, 0.0, 0.0))
    assert math.hypot(x, y) == pytest.approx(0.03) and abs(w) == pytest.approx(0.05)


def test_sensor_noise_is_shared_across_sigmas():
    a, b = PoseSensor(SensorSpec(sigma_pos=0.01), seed=3), PoseSensor(SensorSpec(sigma_pos=0.02), seed=3)
    for _ in range(5):
        m1, m2 = a.measure((0.0, 0.0, 0.0)), b.measure((0.0, 0.0, 0.0))
        assert m2[0] == pytest.approx(2 * m1[0]) and m2[1] == pytest.approx(2 * m1[1])


def test_sensor_head_2d_is_exact_upright_and_wrong_when_leaning():
    lever, yaw = (0.0095, 0.0233), 0.7
    c, sn = math.cos(yaw), math.sin(yaw)
    base = (1.0, 2.0, yaw)
    head = (1.0 + c * lever[0] - sn * lever[1], 2.0 + sn * lever[0] + c * lever[1], yaw)
    spec = SensorSpec(mount="head_2d", lever_xy=lever)
    assert PoseSensor(spec, seed=1).measure(base, head) == pytest.approx(base)
    leaning = (head[0] + 0.06 * c, head[1] + 0.06 * sn, yaw)             # head 6 cm ahead of where an upright robot has it
    est = PoseSensor(spec, seed=1).measure(base, leaning)
    assert math.hypot(est[0] - base[0], est[1] - base[1]) == pytest.approx(0.06)
