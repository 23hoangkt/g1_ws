The hands no longer brush the next tote or the upright when they let go at Rack B (2026-12-28).  See "Tay không còn quẹt vật bên cạnh lúc buông" in CLAUDE.md.

  run_open_hands_batches.sh   the 80 full missions of results/nav2_turning again -> unseen, multistory, edge, new, multiroom (.json, .log, _trials/)
  hand_clearance.py           whole pick - carry - place without ROS (recorded FAST-LIO2 errors replayed), true distance of both hands to everything beside them at 50 Hz (~50 s a run, 11 at a time)
  clearance_stats.py, hand_jump.py, narrowest.py    what those records say;  pick_scenarios.py   finds scenarios beside an upright

Compare the full batches: `cd sim && ../venv/bin/python results/low_shelf/compare_full.py nav2_turning open_hands`

Cause: led down onto the board, the arms end up resting on the tote.  When the squeeze faded and the friction with it, the hands fell 2-6 cm and sprang out up to 6.6 cm, in a gap where they have
about 4 cm.  Now what the arm targets still push fades out while the squeeze still holds, so that the motors carry the arms before the hands are free.  Two smaller things: the open hands follow the
rack as its tags show it (localization alone wanders by up to 1 cm in those seconds), and the motors are told the joint speeds as well (`dq`), so that the hands lag less behind the body's sway.

| whole cycle without ROS, next to an upright        | before | after |
|----------------------------------------------------|--------|-------|
| 40 scenarios not used while tuning: runs touching  | 1      | 0     |
| 37 scenarios used while tuning: runs touching      | 2      | 0     |
| least gap of a hand to what stands beside it       | touch  | 12 mm |

| 80 full missions, same scenarios                   | before (nav2_turning) | after |
|----------------------------------------------------|--------|-------|
| runs touching the next tote or an upright          | 2      | 0     |
| completed / without any contact                    | 78 / 78 | 79 / 79 |
| within 3 cm of the aim                             | 78 of 78 | 75 of 77 |
| within 2 cm                                        | 73     | 70    |
| deepest body position                              | 35.6 cm | 38.2 cm |

2 -> 0 of 80 alone proves little; the clearances are the stronger evidence.  The code up to the release did not change, so the slightly wider scatter of the placement is taken to be chance.

The one failed mission (multiroom #62) never got to Rack B: the mover guard held the robot in doorway 2 for 135 s until the time ran out.  Repeated three times it went through.  Still open.

The arms' weight comes from the robot model, which is exact in simulation.  With 0, 70 and 130 % of it (six of the narrowest scenarios each) nothing was touched and the least gap was 11-13 mm.
