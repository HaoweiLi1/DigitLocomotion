"""Study-only COM height reduction after an unexplained backward push, in SI units.

Input: completed MuJoCo ticks and the step period (s). Output: a reduction (m) in
[0, MAX_REDUCTION_M] of the COM height above the stance toe. Backward is world -X, which assumes
a +X command and small heading. Only momentum and ground force are read, never a push label.
"""

import math

import mujoco

# Cap the transient offset. The nominal walking height stays unchanged.
MAX_REDUCTION_M = 0.005
# Default, about 48 N on the nominal model. capture-xy passes the lateral trigger instead.
TRIGGER_M_S2 = 1.0
# Full depth. By estimate a 100 N push reaches it in 0.04 s, or 0.06 s when diagonal.
FULL_DELTA_V_M_S = 0.08
# Backward IK failures came on the first or second support after onset. Hold through both.
HOLD_PERIODS = 3
# Time constant of each of two lags. Lowering reaches 95% in 1.2 periods, and the recorded
# backward failures came at least 1.7 periods after onset. Raising is twice as slow.
LOWER_PERIODS = 0.25
RAISE_PERIODS = 0.5


class SupportHeight:
    """Lower the COM in proportion to a backward velocity disturbance, hold, then restore it."""

    def __init__(self, model: mujoco.MjModel, trigger_m_s2: float = TRIGGER_M_S2) -> None:
        """Use the model's total mass and physics clock for the momentum balance."""
        if (type(trigger_m_s2) not in (int, float) or not math.isfinite(trigger_m_s2)
                or trigger_m_s2 <= 0):
            raise ValueError("Support height trigger must be a positive finite number in m/s2")
        self.model = model
        self.trigger_m_s2 = trigger_m_s2
        self.reset()

    def reset(self) -> None:
        """Discard the previous episode's momentum, request and lag states."""
        self.previous_velocity = None
        self.ground_acceleration = 0.
        self.delta_v_m_s = 0.
        self.forward_relief_m_s = 0.
        self.request_m = 0.
        self.until_s = 0.
        self.lag_m = 0.
        self.reduction_m = 0.

    def update(self, data: mujoco.MjData, period_s: float) -> float:
        """Consume one completed physics tick and return the height reduction in m."""
        dt = self.model.opt.timestep
        # As in LateralRecovery, velocity and reaction both belong to the pre-integration state.
        mujoco.mj_subtreeVel(self.model, data)
        velocity = data.subtree_linvel[0, 0]
        if data.time >= self.until_s:
            self.request_m = 0.
        if self.previous_velocity is not None:
            disturbance = (velocity - self.previous_velocity) / dt - self.ground_acceleration
            self.delta_v_m_s *= 1 - dt / period_s
            if abs(disturbance) > self.trigger_m_s2:
                self.delta_v_m_s += disturbance * dt
            if disturbance < -self.trigger_m_s2:
                scale = min(1., max(0., -self.delta_v_m_s / FULL_DELTA_V_M_S))
                request = MAX_REDUCTION_M * scale
                # A weaker spike neither deepens nor prolongs the current request.
                if request > 0 and request >= self.request_m:
                    self.request_m = request
                    self.until_s = data.time + HOLD_PERIODS * period_s
        # Follow the unexpected speed loss transiently. At a 0.24 s step the ALIP
        # command filter spreads this placement adjustment over about 50 ms.
        self.forward_relief_m_s = min(.40, max(0., -2. * self.delta_v_m_s))
        self.previous_velocity = velocity
        self.ground_acceleration = data.qfrc_constraint[0] / self.model.body_subtreemass[0]
        # Two lags keep the height rate continuous. Each is a convex step, so the output cannot
        # leave [0, MAX_REDUCTION_M]. For a full step the peak rate is MAX / (e * time constant).
        lowering = self.request_m > self.reduction_m
        blend = dt / (period_s * (LOWER_PERIODS if lowering else RAISE_PERIODS))
        self.lag_m += blend * (self.request_m - self.lag_m)
        self.reduction_m += blend * (self.lag_m - self.reduction_m)
        return self.reduction_m
