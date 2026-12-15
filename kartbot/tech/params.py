"""Parameters for the technique physics.

EVERY technique value below is a GUESS (see docs/TECH_PLAN.md), not the real game's value. The
base kart values are copied from kartbot.physics.KartParams. The sim is a plausible model of the
techniques, tuned so that the scripted scenarios in tests/test_tech_techniques.py behave as
described; it is not the game's physics.

Units: SI (m, s, rad), except gauge (0..1), momentum T (dimensionless, 0..tan_max).

Final values that differ from docs/TECH_PLAN.md (all GUESSES, tuned so the scripted scenarios in
tests/test_tech_techniques.py give the described ordering with margin):
    drift_yaw_mult  1.5  -> 0.35   (plan value gives steady slip 1.3 rad, outside plan thresholds)
    r_g             0.9  -> 0.45   (new-cut gauge split between 24.5 and 20 m/s)
    g_newcut        0.15 -> 0.10   (same)
    k_proj          0.4  -> 0.55   (regrip loss 4-8 m/s more than a chained counter-drift)
Added (not in the plan): slide_grip 5 (kept), beta_cap 0.8 / beta_cap_spin 1.4, tan_max 1.0,
t_ib_max 0.8 (link cap), max_windows 2, max_boosters 2, tap_kick 0.12, t_kkeul 0.15,
v_kkeul_cap 40, t_proj_scale 0.8 (regrip momentum factor, plan's 1 - 0.8 T), start_boost_duration 1.0.
SLIDE escape: see kartbot/tech/physics.py for the stated deviation from the plan's v >= v_esc.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TechParams:
    # --- control timing -------------------------------------------------------------------
    dt_ctrl: float = 0.05        # s, control step (20 Hz)
    n_sub: int = 4               # physics substeps per control step

    # --- base kart (copied from KartParams; same meaning) ---------------------------------
    vmax: float = 30.0           # m/s
    accel: float = 10.0          # m/s^2 with up held
    brake: float = 25.0          # m/s^2 with down held
    drag: float = 0.04           # 1/s, deceleration = drag * v
    yaw_max: float = 2.2         # rad/s at full steer
    yaw_speed_ref: float = 6.0   # m/s, steering scaled by min(1, v / ref)
    grip: float = 10.0           # 1/s, velocity lerp rate in GRIP
    drift_v_min: float = 12.0    # m/s, below this a drift cannot start or continue
    boost_accel: float = 15.0    # m/s^2 added while a booster runs and a forward key is held
    boost_vmax: float = 40.0     # m/s cap while a booster runs
    boost_duration: float = 1.5  # s per booster
    boost_pad_duration: float = 1.0
    offtrack_speed_cap: float = 10.0
    offtrack_drag_mult: float = 4.0

    # --- drift state machine (GUESSES) ----------------------------------------------------
    # Plan value for the drift yaw multiplier is 1.5; with grip 2.5 that gives a steady
    # slip of 1.3 rad, far outside the plan's own slip thresholds (0.12-0.35 rad). Tuned to 0.35
    # so a full-steer drift settles near 0.25 rad after ~0.5 s. GUESS.
    drift_grip: float = 2.5      # 1/s, velocity lerp rate in DRIFT (Shift held)
    drift_yaw_mult: float = 0.35  # GUESS (plan: 1.5, see note above)
    slide_grip: float = 5.0      # 1/s, velocity lerp rate in SLIDE (Shift released)
    beta_cap: float = 0.8        # rad, slip clamp in DRIFT/SLIDE (GUESS)
    beta_cap_spin: float = 1.4   # rad, slip clamp while spinning (GUESS)
    t_swallow: float = 0.25      # s, drift starts closer than this to the previous start are swallowed
    t_short: float = 0.12        # s, Shift held shorter than this = short drift
    beta_opt: float = 0.25       # rad, max slip below this = optimised drift
    beta_ib: float = 0.12        # rad, max slip at or above this opens an instant-boost window
    beta_end: float = 0.05       # rad, SLIDE ends when |slip| falls below this
    k_entry: float = 2.0         # yaw multiplier during the entry kick
    t_entry: float = 0.12        # s, entry kick duration
    k_ty: float = 0.5            # yaw bonus per unit momentum T when steering to T's side
    k_scrub: float = 0.25        # 1/s, DRIFT speed loss = k_scrub * v * |sin(slip)|
    dv_esc: float = 1.0          # m/s, SLIDE escape: speed must fall dv_esc below the reference
    beta_kkeul_lo: float = 0.05  # rad, drag tap adds acceleration only for slip in [lo, hi]
    beta_kkeul_hi: float = 0.35  # rad
    tap_kick: float = 0.12       # rad, slip added by a drag tap (toward the drift side)
    a_kkeul: float = 5.0         # m/s^2, drag-tap acceleration
    t_kkeul: float = 0.15        # s, drag-tap acceleration duration
    v_kkeul_cap: float = 40.0    # m/s, drag-tap speed cap
    k_proj: float = 0.55         # regrip: dv = k_proj * v * |dpsi| * (1 - 0.8 T); plan guess 0.4 (see notes)
    t_regrip: float = 0.6        # s, regrip speed loss applies this long after a drift
    t_proj_scale: float = 0.8    # momentum T reduces regrip loss by this factor per unit T

    # --- gauge, momentum T ----------------------------------------------------------------
    g_v_lo: float = 14.0         # m/s, g(v) = clip((v - lo) / (hi - lo), 0, 1)
    g_v_hi: float = 26.0         # m/s
    g_init: float = 0.10         # gauge at drift start, scaled by g(v) and (1 + k_tg T)
    r_g: float = 0.45            # 1/s, gauge rate during DRIFT (plan guess 0.9)
    tau_g: float = 0.5           # s, gauge rate decays as exp(-t_drift / tau_g)
    beta_g: float = 0.3          # rad, gauge rate ramps with min(1, |slip| / beta_g)
    k_tg: float = 0.6            # gauge bonus per unit momentum T
    g_newcut: float = 0.10       # gauge bonus of a new cut at full speed weight
    v_newcut: float = 24.0       # m/s, new cut earns its bonus fully at this speed (ramp 18..24)
    r_t: float = 2.5             # 1/s, momentum build rate, times min(1, |slip| / 0.3)
    d_t_init: float = 0.2        # momentum added at each drift start
    tau_t: float = 0.35          # s, momentum decay time constant
    tan_max: float = 1.0         # cap on momentum T

    # --- instant boost, link (GUESSES) ----------------------------------------------------
    w_ib: float = 0.6            # s, window opened at a drift release, shared by the queue
    t_ib: float = 0.4            # s, instant boost duration per fire
    t_ib_max: float = 0.8        # s, link can extend a running boost up to this remaining time
    a_ib: float = 14.0           # m/s^2 while an instant boost runs and a forward key is held
    v_ib_cap: float = 34.0       # m/s cap while an instant boost runs
    max_windows: int = 2         # queued instant-boost windows (oldest dropped)
    max_boosters: int = 2        # gauge overflow beyond this is clipped

    # --- start boost (plan window) --------------------------------------------------------
    start_lo: float = -0.10      # s relative to GO
    start_hi: float = 0.05
    start_boost_duration: float = 1.0

    # --- spin (experimental, GUESS) -------------------------------------------------------
    spin_yaw_mult: float = 1.6
    spin_grip_mult: float = 0.5

    @property
    def dt(self) -> float:
        """Physics substep, s (12.5 ms with the defaults)."""
        return self.dt_ctrl / self.n_sub

    def __post_init__(self) -> None:
        if self.n_sub < 1:
            raise ValueError("n_sub must be >= 1")
        if self.dt_ctrl <= 0.0:
            raise ValueError("dt_ctrl must be positive")
        if not self.start_lo <= self.start_hi:
            raise ValueError("start window must satisfy start_lo <= start_hi")


DEFAULT_TECH_PARAMS = TechParams()
