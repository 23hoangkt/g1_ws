# Bench for "left hand touches the neighbouring tote at slot 0 of Rack B" (fixed 2026-12-25)
No ROS; it replays the localization errors recorded in the batches that ran with SLAM. Every hand-to-object distance is the TRUE distance in the simulator (`mj_geomDistance`); the robot does not know them.
- `cyc.py SIMDIR OUT N_WORKERS [NAME=VALUE ...] -- idx...`: the WHOLE pick, carry and place cycle (~65 s for 22 runs, 11 workers). `cy.py RUN[+RUN2] ...` prints the table for the slots next to a post, `inn.py` for the inner slots, `margin.py NAME=RUN+RUN` the smallest gap of a whole run, `depth.py` how deep the body goes in.
- `twist.py SIMDIR N_WORKERS -- idx...`: twist between the two hands in each phase, against the rotation of the tote at Rack B. `yawhist.py`: the phase in which the tote starts to turn. `slope.py SIMDIR N_WORKERS -- idx...`: how much the tote turns per degree of wrongly recorded twist (old code: -0.66; r = -0.93).
- `shot.py SIMDIR IMAGE.png IDX`: picture from above when the left hand is closest to the object beside it (`before_after_1110.png`). `full_slot0.py [OLD NEW]`: compares batches of full missions, on the same scenarios and on the new ones separately.
- `pr.sh NAME SIMDIR TUNE|UNSEEN [NAME=VALUE ...]`: the Rack B part only, starting with the tote held perfectly STRAIGHT (~60 s for 44 runs); `ps.py`, `yerr.py`, `ret.py` print the tables. This bench can NOT show the root cause, because the error arises at Rack A.
- `NAME=VALUE` overrides a constant of `arms_mission.py`. `sets.sh`: the sets of scenarios.

`runs/` (not in the git repository; each `.json` is one batch; `*_trials/c_IDX.npy` at 25 Hz: t, phase (0 raise … 6 retract), left hand to tote, left hand to post, right hand to tote, right hand to post [mm], tote angle, body angle, believed minus true angle [deg], body x y, tote x y z):
- Whole cycle, slots next to a post: `_U` 22 scenarios not used before, `_T` 22 used while tuning, `f*` 44 never used for anything. `cO_*`, `fO` old code · **`dR_*`, `fR` the version chosen (old code + `note_seat`)** · `dA_*`, `mUT`, `fA` + hands cancelling the sway, original step rate · `dN_*`, `fN` + hands cancelling the sway, step rate x1.25.
- Inner slots, 22 scenarios: `cO_I` old, `rI` chosen, `mI` sway cancelled at the original step rate, `V6_I` step rate x1.25. `rF`, `mF`: the main code against the copy that was tested (identical).
- `off_centre/`: tote seen 2–2.5 cm off, or standing 2–3 cm off at Rack A (`tw2.py`), old and new.
- From Rack B only: `P0`/`U0` old code (TUNE/UNSEEN) · `A1`/`UA`, `A6`, `B12` sway cancelled, original step rate · `V6`/`W6` step rate x1.25.

`experiment_firm_hold/`: the hands cancel all sideways sway on the way in and while lowering, and yield to force once the board carries the tote. Wider gaps, but the tote turns 17° in the hands (instead of 8°) and the body goes in as deep as 41 cm (instead of 36): NOT used.
`experiment_step_rate/`: the same + step rate x1.25 + joint velocities fed to the motors (also needs the `dock_env.py` in that folder). Widest gaps, but the policy then runs at a rate it was never trained for: NOT used.
