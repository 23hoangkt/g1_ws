Shelf at 0.70 m with a tag strip at its back (2026-12-26).  See "Kệ thấp ngang thân" in CLAUDE.md.
  run_low_shelf_batches.sh   the 80 full missions of results/run_slot0_batches.sh again -> unseen, multistory, edge, new, multiroom (.json, .log, _trials/)
  compare_full.py            compares them with arms_slot0 (shelf at 0.86 m), same scenarios
  set_down_from_b.py         set-down only, no ROS; body motion after the release
  tags_in_view.py            tags read per phase and height of hands, tote and shoulder, one mission, no ROS
  before_release_fix/        first full missions with the low shelf (12 hard ones, 20 beside an upright): hips hit the beam in 2 of 20
  before_freeze/             17 missions after that fix: one hip against the beam before the release (#1351)
  camera_link.log            camera pictures in the lidar's ROS participant (old) or in one of their own (new), under load
