Capped reach at the set-down and a guard that expects standing strangers to step out (2026-12-26).  See "Thân không còn nhích vào sát xà" in CLAUDE.md.

  run_reach_door_batches.sh   the 80 full missions of results/low_shelf again -> unseen, multistory, edge, new, multiroom (.json, .log, _trials/)
  replay_door.py              14 critical encounters behind door 2, five departure times each, no ROS (door_encounters.json)

Compare with the previous version: `python sim/results/low_shelf/compare_full.py low_shelf reach_door`

| 80 full missions, same scenarios           | before (low_shelf) | after      |
|--------------------------------------------|--------------------|------------|
| completed / without any contact            | 79 / 77            | 80 / 79    |
| body deepest under the rack (beam at ~43)  | 42.4 cm            | 39.0 cm    |
| missions deeper than 36 cm                 | 17                 | 2          |
| closest to a person or cart                | 0.02 m (fell)      | 0.40 m     |
| placement along the shelf depth            | +0 +- 14 mm        | -14 +- 14 mm (worse) |
| placed within 3 cm                         | 74 of 77           | 68 of 78 (worse) |

The placement got worse because the tote hangs 13-15 deg nose down after the real walk and the capped reach cuts off part of the compensation.  A cap of 0.42 m removes ~10 mm of it but lets the body in to 40.6 cm.
