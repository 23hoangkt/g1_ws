Nav2 no longer turns on the spot with alternating sign (2026-12-28).  See "Nav2 hết quay tại chỗ" in CLAUDE.md.

  run_nav2_turning_batches.sh   the 80 full missions of results/level_tote again -> unseen, multistory, edge, new, multiroom (.json, .log, _trials/)
  odometry_variants.py          the real Nav2 with a kinematic robot whose hips sway as measured (hip_sway.py first): only what /odom says about the turn rate changes, ~2 min
  legs_to_rack_b.py             full missions up to the look at Rack B, with every /cmd_vel beside the twist told in /odom (SCENE=multistory for two floors)
  longest_spell.py GLOB...      longest time without forward speed from Nav2 in each trial_XX_guard.npy

Compare with the previous version: `python sim/results/low_shelf/compare_full.py level_tote nav2_turning`

Both the rotation shim and the pure pursuit controller limit their turn rate around the one in /odom.  That was the momentary velocity of the pelvis (the simulator's true one), and the hips of a
walking robot swing by up to 1.2 rad/s with every step: Nav2 sent that swing back as its command, up to 1.6 rad/s with changing sign instead of a steady 0.45, and the robot hardly turned.  Now
/odom carries the velocity the robot is told to walk at.  `closed_loop: false` of the shim alone is not enough, pure pursuit has no such switch.

| 80 full missions, same scenarios                     | before (level_tote) | after  |
|------------------------------------------------------|---------------------|--------|
| Nav2 turning while the guard let it drive, mean / max | 4.7 / 41 s         | 2.4 / 12.8 s |
| missions with a spell without forward speed > 15 s   | 4                   | 1 (#86, walking for most of it: the guard sidesteps) |
| closest to a wall or machine (body centre)           | 0.39 m, one hit     | 0.58 m, no hit |
| walk to Rack B, one floor                            | 66.5 s              | 64.5 s |
| placed within 3 cm                                   | 77 of 78            | 78 of 78 |
| completed / without any contact                      | 79 / 78             | 78 / 78 |

The two missions that failed (multiroom #75, new #92): the left hand brushed the next tote (1.4 and 3.6 N) while it opened at Rack B.  The set-down code did not change; the four batches since
2026-12-26 have 2, 1, 1 and 2 such touches in 80, until now all on an upright, which does not count as a failure.  Still open.
