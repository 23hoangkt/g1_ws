"""FFDock: station keeping while the arms hold or place the tote.  The command that keeps the policy in place depends on where the arms carry the weight; it is
measured (ff_hold_calib.py) and fed forward.  The place sequence itself is in arms_mission.run_mission."""
import numpy as np

from dock_domain import DockController

# Command (vx, vy, wz) that keeps the robot in place with the tote in the carrying pose: add it to a wanted walking velocity.  Measured on open floor (2026-12-24):
# v = 1.04 * vx + 0.10 m/s (vx -0.65 ... 0.55), 63 % of a change after 0.6 s.  (It was -0.28 until then: Nav2 asked for 0.36 m/s and got 0.23.)
CARRY_BIAS = (-0.10, 0.0, 0.0)
PLACE_PARAMS = dict(i_max=0.9, vmax=0.9, vlim0=0.9)


def ff_terms(x, z):
    return np.array([1.0, x, z, z * z, x * z, x * x])


# command (vx, vy, wz) that holds the policy in place with the 3 kg tote in its hands, as a function of the tote's pose in the pelvis frame:
#   c = K . ff_terms(x, z), (x, z) = the middle of the hands (ff_hold_calib.py, 2026-12-26, friction grip: 24 poses, x 0.24-0.40, z 0.03-0.30, residual <= 0.024).
#   Calibrate again whenever the hands take the tote in another way: the arm pose moves the robot's centre of mass.
FF_K = np.array([[-0.140, 1.525, 1.062, -1.894, -2.552, -4.822], [-0.213, 1.512, 0.468, -0.473, -1.236, -2.611], [-1.080, 6.359, 1.410, -0.914, -3.833, -9.665]])


def hold_command(x, z):
    """Command (vx, vy, wz) that keeps the robot in place with the tote at (x, z) in the pelvis frame; clipped to where it was measured."""
    return FF_K @ ff_terms(np.clip(x, 0.24, 0.40), np.clip(z, 0.03, 0.31))


class FFDock(DockController):
    """pi_avg whose integral term is the arm-pose feed-forward c(x, z) plus a small learned residual: the command that holds the robot still is known the
    moment the arms move, instead of being learned by an integrator that needs 10+ s (and loses against a 0.6 m/s drift)."""

    def __init__(self, env, *a, **k):
        super().__init__(*a, **k)
        self.env, self.res = env, np.zeros(3)            # res: integral of the remaining error, body (x, y, yaw)
        self.ff_on = True                                # False: arms empty, `i` is used as set by the caller
        self.load = 1.0                                  # share of the tote's weight in the hands: < 1 while a shelf carries the rest
        self.ff_empty = np.zeros(3)                      # hold command with the arms out and nothing in them (load = 0)
        self.v_ff = np.zeros(3)                          # command feed-forward of a moving goal, body (x, y, yaw) [m/s, rad/s]
        self.ff_fix = None                               # hold command (vx, vy, wz) to use instead of the one computed from the arm pose
        self.ff_now = np.zeros(3)                        # the arm-pose feed-forward last computed
        self.learn = True                                # False: keep `res` as it is (a moving goal is always a little ahead; that is not a drift to learn)

    def step(self, pose):
        P = self.p
        ki, lim = np.array([P.ki, P.ki, P.kiw]), np.array([P.i_max, P.i_max, P.iw_max])
        ff = np.array(self.v_ff, float)
        if self.ff_on:
            rel = self.env.held_in_pelvis()
            self.ff_now = self.load * hold_command(rel[0], rel[2]) + (1.0 - self.load) * self.ff_empty
            ff = ff + (self.ff_now if self.ff_fix is None else self.ff_fix)
            keep = self.res
        else:
            keep = self.i.copy()
        base = np.clip(ff + ki * keep, -lim, lim) / ki
        self.i = base.copy()
        out = super().step(pose)
        new = np.clip(keep + (self.i - base if self.learn else 0.0), -0.5 * lim / ki, 0.5 * lim / ki)
        if self.ff_on:
            self.res = new
        else:
            self.i = new
        return out
