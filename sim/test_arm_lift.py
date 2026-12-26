"""The lift at Rack A, with physics and true poses (~12 s a run).  Until 2026-12-25 the tote swung out 14 cm sideways in almost every run and the hands hit the totes beside it.
Run: venv/bin/python -m pytest sim/test_arm_lift.py"""
import dataclasses

import numpy as np
import pytest

import arms_mission as am


def pick(monkeypatch, tmp_path, seed, slot, dy, seen_off=0.0):
    """One pick up to the turn away from Rack A, with the tote seen `seen_off` m beside where it is.  -> result, rows of phase, true tote y z, pelvis x y"""
    rows = []

    class Watch(am.ContactMonitor):
        def __call__(self, env, phase):
            super().__call__(env, phase)
            rows.append((phase, env.d.xpos[env.tote_body][1], env.d.xpos[env.tote_body][2], env.d.xpos[env.pelvis][0], env.d.xpos[env.pelvis][1]))

    see = am.check_pick
    monkeypatch.setattr(am, "check_pick", lambda *a, **k: (lambda r: dataclasses.replace(r, y_center=r.y_center + seen_off))(see(*a, **k)))
    monkeypatch.setattr(am, "ContactMonitor", Watch)
    monkeypatch.setattr(am, "_w_domain", 0, raising=False)
    opts = dict(use_slam=False, use_nav2=False, localize=False, blocked=False, dynamic=False, stop_before="turn_a")
    r = am.batch_trial((seed, slot, dy, (0.0, 0.0, 0.0), "multiroom", opts, str(tmp_path), None, 0.6))
    assert "turn_a" in r["why"], r["why"]
    assert not r["hits"] and not r["rack_touch"]
    return r, lambda *ph: np.array([v[1:] for v in rows if v[0] in ph])


@pytest.mark.parametrize("seed,slot,dy", [(3, 1, 0.02), (8, 2, -0.02)])
def test_the_tote_leaves_the_shelf_without_swinging_into_its_neighbours(monkeypatch, tmp_path, seed, slot, dy):
    _, at = pick(monkeypatch, tmp_path, seed, slot, dy)
    a = at("lift", "back_out")
    assert np.abs(a[:, 0] - a[0, 0]).max() < 0.095                              # m sideways: the hands have about 0.13 on each side
    assert a[-1, 1] > am.Z_TOP + 0.10 + 0.04 and a[:, 2].max() < 0.42                              # it is up, and the chest (beam at 0.45) stayed clear


@pytest.mark.parametrize("seen_off", [0.025, -0.025])
def test_a_tote_seen_beside_its_place_is_taken_without_the_first_hand_pushing_the_robot_away(monkeypatch, tmp_path, seen_off):
    r, at = pick(monkeypatch, tmp_path, 3, 1, 0.0, seen_off)
    c = at("pick_cls", "touch", "grasp")
    assert np.ptp(c[:, 3]) < 0.11                                               # m, the body sideways: its sway alone is 0.05
    assert 0.4 < r["grip_shift"] / -seen_off < 1.6                          # it moved its grip to where the tote really is
