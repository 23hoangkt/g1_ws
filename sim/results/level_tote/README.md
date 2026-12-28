The hands close on the middle of the tote (`GRIP_DX` -7.5 mm -> 0, 2026-12-28).  See "Thùng không còn bị đặt hụt ra ngoài" in CLAUDE.md.

  run_level_tote_batches.sh   the 80 full missions of results/reach_door again -> unseen, multistory, edge, new, multiroom (.json, .log, _trials/)
  whole_cycle_long_walk.py    whole cycles without ROS with the walk to Rack B three times as long, 10 Hz record of the tote in the hands; summary: hang.py OUT
  creep_by_motion.py          how the tote turns and creeps between the fingertips: walking in a circle, straight, on the spot

Compare with the previous version: `python sim/results/low_shelf/compare_full.py reach_door level_tote`

Between the fingertips the tote is a pendulum.  Gripped 7.5 mm behind its middle (right for the old chest-high shelf) it turned from 12 deg nose up at Rack A to ~9 deg nose down at Rack B,
too far for the capped reach to make up, and was set down short.  The bench had not shown it because its walk was too short.

| 80 full missions, same scenarios              | before (reach_door) | after       |
|-----------------------------------------------|---------------------|-------------|
| placement along the shelf depth               | -14 +- 14 mm        | -2 +- 11 mm |
| ... one floor / two floors (longest walk)     | -12 / -24 mm        | -1 / -10 mm |
| placed within 3 cm / 2 cm                     | 68 / 51 of 78       | 77 / 73 of 78 |
| largest error                                 | 40 mm               | 34 mm       |
| body deepest under the rack (beam at ~43)     | 39.0 cm             | 36.3 cm     |
| completed / without any contact               | 80 / 79             | 79 / 78 (worse) |

The mission that failed (new #87): Nav2 turned on the spot with alternating sign for 25 s, the robot drifted and swung the tote into the wall beside door 2.  Not caused by this change: such spells
of more than 15 s occur in 3, 4 and 4 of 80 missions in low_shelf, reach_door and level_tote, and #87 got past that wall in 3 of 3 repeats.  It is still open.

Limits: the fingertips creep ~1 mm per 12 s of walking (in this simulation), so a longer walk ends more nose down; a load 1 cm off the middle towards the robot put a hip on the beam in 1 of 22
bench runs (before: 0), away from the robot 0 of 22 went wrong (before: 4).
