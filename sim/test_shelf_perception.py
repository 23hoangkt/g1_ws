"""Tests of the shelf perception: the slab test on its own, then the whole chain in the vision scene (lidar -> observer).
Run: venv/bin/python -m pytest sim/test_shelf_perception.py"""
import numpy as np
import pytest

import layout as L
from shelf_perception import ShelfObserver, check_pick, choose_place, segment_box, slot_box


def test_segment_box_through_inside_and_miss():
    lo, hi = np.array([0.5, -0.1, 1.0]), np.array([0.9, 0.1, 1.2])
    o = np.array([-1.0, 0.0, 1.1])
    hits = np.array([[2.0, 0.0, 1.1],       # crosses the whole box, lands behind it
                     [0.7, 0.0, 1.1],       # lands inside
                     [2.0, 0.5, 1.1],       # passes beside it
                     [0.3, 0.0, 1.1]])      # stops in front of it
    end_in, span = segment_box(o, hits, lo, hi)
    assert list(end_in) == [False, True, False, False]
    assert span[0] == pytest.approx(0.4) and span[1] == pytest.approx(0.2) and span[2] == 0.0 and span[3] == 0.0


def test_rack_constants_match_station_py():
    import station
    assert (L.XF, L.BEAM_FRONT, L.BOARD_DEPTH) == (station.XF, station.BEAM_FRONT, station.BOARD_DEPTH)
    assert tuple(L.SLOT_Y) == tuple(station.SLOT_Y) and tuple(L.BEAM_Z) == tuple(station.BEAM_Z) and tuple(L.POST_Y) == tuple(station.POSTS_Y)


@pytest.fixture(scope="module")
def world():
    import mujoco
    from dock_env import G1Env
    from lidar_model import LidarSim
    from station import StationScene
    env = G1Env("scene_vision.xml")
    return env, StationScene(env.m), LidarSim(env.m, env.d, seed=0), mujoco


def look(world, x, seed, frames=6, force_on=(), force_off=()):
    import vision_study as V
    env, A, lidar, mujoco = world
    V.hold_posture(env, int(env.m.body_mocapid[mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_BODY, "mission_tote")]), 0.0, None, x, secs=6.0)
    placed = A.apply("clutter", np.random.default_rng(seed), fill=0.55, recess=L.RECESS, force_on=force_on, force_off=force_off, jitter_forced=True)
    mujoco.mj_forward(env.m, env.d)
    ob = ShelfObserver()
    for k in range(frames):
        o, P = V.lidar_frame(lidar, seed * frames + k)
        ob.add(o, P)
    return ob.result(), placed


def test_from_1p5_m_the_lidar_tells_every_chest_level_slot_and_locates_the_totes(world):
    x = L.XF + L.BEAM_FRONT - 1.5
    for seed in range(3):
        obs, placed = look(world, x, seed)
        occupied = {(l, s): (y, r) for l, s, y, r in placed}
        for s in range(4):
            o = obs[(1, s)]
            assert o.state == ("occupied" if (1, s) in occupied else "free"), (seed, s, o)
            if (1, s) in occupied:
                y, r = occupied[(1, s)]
                assert o.face is not None and o.face["ok"]
                assert abs(o.face["y_center"] - y) < 0.02 and abs(o.face["x_front"] - (L.XF + r)) < 0.02


def test_unseen_slots_are_unknown_not_guessed(world):
    """From the dock pose the far slots (+-0.9 m) are seen at a grazing angle: an empty one cannot be told from a hidden one."""
    x = L.XF + L.BEAM_FRONT - 0.53
    wrong = unknown = 0
    for seed in range(4):
        obs, placed = look(world, x, seed, force_off=[(1, 0), (1, 3)])
        for s in (0, 3):
            st = obs[(1, s)].state
            wrong += st == "occupied"
            unknown += st == "unknown"
    assert wrong == 0 and unknown >= 4


def test_decisions(world):
    x = L.XF + L.BEAM_FRONT - 1.5
    obs, placed = look(world, x, 1, force_on=[(1, 2)], force_off=[(1, 1)])
    assert check_pick(obs, 1, 2).ok and not check_pick(obs, 1, 1).ok
    pick = check_pick(obs, 1, 2)
    y_true = [y for l, s, y, r in placed if (l, s) == (1, 2)][0]
    assert abs(pick.y_center - y_true) < 0.02
    ch = choose_place(obs, 1)
    assert ch.slot is not None and (1, ch.slot) not in {(l, s) for l, s, y, r in placed}
    assert choose_place({k: type(v)(v.level, v.slot, "occupied", 99, 0) for k, v in obs.items()}, 1).slot is None
    assert choose_place({k: type(v)(v.level, v.slot, "unknown", 0, 0) for k, v in obs.items()}, 1).slot is None


def test_face_ignores_sparse_upright_noise_tail_on_far_slot():
    """Regression for Step 5 far-slot failure: ~35 noisy upright returns leaking past the +-5 cm post exclusion
    must not inflate the measured tote width or cause a false cut-off rejection."""
    rng = np.random.default_rng(42)
    ob = ShelfObserver()
    z0 = L.BEAM_Z[1] + 0.045
    y_true = 0.86                                          # slot 3 (nominal 0.90), jittered -4 cm
    n_face = 1500
    face_pts = np.column_stack([
        rng.normal(L.XF + 0.02, 0.004, n_face),
        rng.uniform(y_true - 0.20, y_true + 0.20, n_face),
        rng.uniform(z0 + 0.03, z0 + 0.17, n_face),
    ])
    # 40 sparse noise points smeared inward from the upright at y = 1.20 past the 1.15 exclusion edge
    tail_pts = np.column_stack([
        rng.normal(L.XF + 0.02, 0.006, 40),
        rng.uniform(1.09, 1.148, 40),
        rng.uniform(z0 + 0.03, z0 + 0.17, 40),
    ])
    ob.add(np.array([-1.0, 0.0, 1.2]), np.vstack([face_pts, tail_pts]))
    f = ob.face(1, 3)
    assert f is not None and f["ok"], f
    assert abs(f["y_center"] - y_true) < 0.01, f
    assert abs(f["width"] - 0.40) < 0.03, f


def test_a_downward_camera_does_not_mistake_the_noisy_shelf_board_for_a_tote(world):
    """The D435's depth noise (1-3 cm at 1.5-2 m) scatters returns of the shelf board up into the slot above it; a downward-looking camera sees a
    lot of board.  An empty slot must stay empty (unknown at worst), never 'occupied'."""
    import vision_study as V
    from depth_camera import CameraSpec, DepthCamera
    env, A, lidar, mujoco = world
    cam = DepthCamera(env.m, env.d, env.pelvis, CameraSpec().with_pitch_deg(20.0), seed=5)
    x = L.XF + L.BEAM_FRONT - 1.5
    V.hold_posture(env, int(env.m.body_mocapid[mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_BODY, "mission_tote")]), 0.0, None, x, secs=6.0)
    false_occupied = 0
    for seed in range(6):
        placed = A.apply("clutter", np.random.default_rng(100 + seed), fill=0.4, recess=L.RECESS)
        mujoco.mj_forward(env.m, env.d)
        ob = ShelfObserver()
        for _ in range(10):
            fr = cam.capture()
            T = np.eye(4); T[:3, :3], T[:3, 3] = env.d.xmat[env.pelvis].reshape(3, 3), env.d.xpos[env.pelvis]
            ob.add(fr.T_wc[:3, 3], cam.to_world(fr.pts_cam, T))
        full = {(l, s) for l, s, *_ in placed}
        for (l, s), o in ob.result().items():
            false_occupied += o.state == "occupied" and (l, s) not in full
    assert false_occupied == 0


def test_next_to_an_upright_the_tote_goes_to_the_middle_of_the_free_gap():
    from shelf_perception import SlotObs, place_y
    face = 1.17
    seen = lambda y, ok=True: dict(x_front=0.56, y_center=y, width=0.40, n=200, ok=ok)
    for slot, nb, side in ((3, 2, 1.0), (0, 1, -1.0)):
        for y in (0.26, 0.30, 0.345):
            obs = {(1, s): SlotObs(1, s, "free" if s == slot else "occupied", 100, 0, None) for s in range(4)}
            obs[(1, nb)].face = seen(side * y)
            c = side * place_y(obs, 1, slot, face)
            assert abs((face - c - 0.2) - (c - 0.2 - y - 0.2)) < 1e-9 and 0.80 <= c <= 0.90       # as much room on one side as on the other, inside its slot
            obs[(1, nb)].face = seen(side * y, ok=False)                                           # half hidden: do not believe its edges
            assert abs(side * place_y(obs, 1, slot, face) - 0.835) < 1e-9
    assert place_y(obs, 1, 1, face) == L.SLOT_Y[1] and place_y(obs, 1, 2, face) == L.SLOT_Y[2]


def test_room_beside_a_tote_is_what_the_robot_saw():
    from shelf_perception import SlotObs, side_room
    face = 1.17
    seen = lambda y, ok=True: dict(x_front=0.56, y_center=y, width=0.40, n=200, ok=ok)
    obs = {(1, s): SlotObs(1, s, "occupied", 100, 0, seen(L.SLOT_Y[s])) for s in range(4)}
    assert side_room(obs, 1, 1, -0.30, face) == pytest.approx(0.20)
    obs[(1, 0)].face = seen(-0.85)                                             # the right neighbour stands 5 cm nearer
    assert side_room(obs, 1, 1, -0.30, face) == pytest.approx(0.15)
    assert side_room(obs, 1, 1, -0.33, face) == pytest.approx(0.12)
    obs[(1, 0)].face = seen(-0.85, ok=False)                                   # half hidden: do not believe its edges
    assert side_room(obs, 1, 1, -0.30, face) == pytest.approx(0.20)
    obs[(1, 0)].state = "free"
    obs[(1, 2)].state = "free"
    assert side_room(obs, 1, 1, -0.30, face) == pytest.approx(0.60)
    assert side_room(obs, 1, 3, 0.90, face) == pytest.approx(0.07)             # next to an upright
