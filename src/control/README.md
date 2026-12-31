# Control Layer

[← Package](../README.md) · [Reference](../reference/README.md) · [Interfaces](../../docs/interfaces.md)

Controllers convert physical state and reference targets into motor targets, effort and
feedback corrections. Effort bounds combine `robot.py` declarations with loaded-model limits.

| File | Responsibility |
| :--- | :--- |
| [__init__.py](__init__.py) | Physical inputs and output corrections for Python feedback |
| [pd.py](pd.py) | `FeedforwardPD`: stance-specific PD, damping and feedforward effort |
| [speed.py](speed.py) | `HeadingSpeedFeedback`: heading PD and speed PI |
| [recovery.py](recovery.py) | Estimate lateral acceleration unexplained by contact and time capture placement |
| [traction.py](traction.py) | Apply bounded damping from measured foot contact velocities |
| [support_height.py](support_height.py) | Estimate backward speed loss and reduce scheduled COM height and forward demand |
| [straight.py](straight.py) | `StraightLineFeedback`: speed, lateral and heading feedback |
| [yaw.py](yaw.py) | Contact-aware hip-yaw allocation for native ALIP-FB |
| [stance_moment.py](stance_moment.py) | Load-weighted pelvis yaw moment through the proximal leg joints |
| [speed_envelope.py](speed_envelope.py) | `SpeedEnvelope`: bounded braking near the drive speed limits |

## Execution

References and feedback update at each physics step. The policy supplies a held residual between
control decisions. The scheduled speed policy scales the swing-side hip-yaw residual at each support exchange.
ALIP-FB distributes its steering correction using measured foot contact loads.
Scheduled Fourier-LIP can apply viscous damping to the two stance toe drives.
It opposes measured joint speed before the ordinary torque and speed envelopes.
The swing toes retain their PD targets. The default stance damping is zero.

## Stance yaw moment

`StanceYawMoment` applies a bounded pelvis yaw moment through the loaded leg hinges from the
heading error and yaw rate. `set_gains` changes its rate gain and bound while walking; the
speed schedule can set both at each support exchange. During active PDPI
recovery, the recovery gains stay in effect until the response ends.

An optional development-only `reserve` object in the `stance-moment-v1` configuration adds a
separate bounded request, even when the original request is at its limit. Without the object,
the command and diagnostics are unchanged. The controller uses measured heading `h` in rad,
Euler yaw rate `w` in rad/s and foot loads `N_i` in N.

- `q = h + preview_s * w`
- `M = -sign(q) * moment_nm * clip((abs(q) - start_rad) / (full_rad - start_rad), 0, 1)`
- `a_i = N_i / max(N_left + N_right, load_scale_n)`

| `allocation` | Increment in the eight proximal columns for foot `i` |
| :--- | :--- |
| `loaded` | `-J_omega_z^T * M * a_i` |
| `opposite` | The `loaded` expression with the two weights swapped |
| `lever` | `-J_position_xy^T * F_i` |
| `blend` | Average the two separately clipped commands from `loaded` and `lever` |

For `lever`, `r` is the foot-body origin minus the whole-system COM in world xy, and
`F_i = sign(M) * min(abs(M) * a_i / norm(r), force_ratio * N_i) * [-r_y, r_x] / norm(r)`.
The contribution is zero at zero radius. Both `lever` and `blend` require `force_ratio` in `(0, 1]`.

For `blend`, compute both alternatives at the full request from the same state. Apply
each to the same clipped base command, clip each to the same motor limits, then take
the midpoint of the two motor vectors. This can differ from averaging before clipping.
A motor clipped on either path counts once. The midpoint still acts in single support.

The original command is clipped first. The increment is then added and clipped to the same
motor caps. It is zero without foot load or while the stance moment is disabled by speed.
`last` adds `reserve_nm` (requested `M`, also in flight), `reserve_peak_nm` (largest clipped
motor increment) and `reserve_clips` (motors clipped by the increment only).

The mapping is quasi-static. The foot Jacobians, offsets and loads use the kinematics
and solver output retained after the last Euler step. Yaw and yaw rate use the current
pose and velocity. These diagnostics precede roll assistance and drive braking.
`force_ratio` bounds the request. The actual contact force can differ.

### Development shear feedback

The optional `shear`, `reserve` and `relief_fraction` modes are mutually exclusive. It reads the
retained Euler foot contact wrenches about whole-body COM. When heading and
yaw rate have the same sign, ramp on `abs(h + preview_s * w)` between
`start_rad` and `full_rad`. If the net yaw moment reinforces the error,
oppose the adverse horizontal force components tangential to each contact's
radius. Multiply by `fraction`, the ramp and the ratio of absolute net to
adverse moment capped at one. Limit each change to `force_ratio` times
normal load. Apply `-J_xy^T ΔF` to the proximal hinges and scale the sum
uniformly to fit remaining torque headroom. Speed braking still runs last.

The observer counts nonzero torque increments and reduced headroom scales
on accepted ticks. The peak is the maximum absolute joint increment in Nm
before speed braking. None of these measurements establishes the ground
force achieved on the next step.

### Development hip tracking adjustment

The optional `relief_fraction` in (0, 1] applies only to the two hip yaw
motors. When heading and yaw rate have the same sign, the ramp rises
linearly from zero to one as `abs(h + 0.10 w)` goes from 0.08 to 0.16 rad.
Otherwise the ramp is zero. Let `t` be the incoming torque and `y` the
load-weighted yaw contribution in Nm. Only where their signs oppose,
add `sign(y) min(abs(t), relief_fraction × ramp × abs(y))` to `t + y`
before clipping. This removes at most the opposing part of the tracker.
The original yaw contribution is unchanged. Speed braking still runs last.

The diagnostic
records the maximum absolute change in clipped hip torque in Nm and the
number of accepted ticks on which that change was nonzero. The original
`torque_limit_events` counter refers to the unadjusted sum.

## Diagonal response

The scheduled policy option `push_response: capture-xy` uses the existing
`capture-yaw` response with one acceleration threshold in m/s² for both
horizontal axes. It reads `speed_schedule.lateral_recovery.trigger_m_s2`.
Other modes retain the original 1 m/s² longitudinal trigger.

## Support damping

`support_damping` selects world X, Y or both with `x`, `y` or `xy`.
When omitted, no damping is added. On each selected axis the request
opposes measured contact velocity. It rises from zero at 0.05 m/s to
10% of the normal load at 0.35 m/s. The sum of force magnitudes per
axis is capped at 47 N. Map the requests through the point Jacobian
to the eight proximal hinges. Apply the change on the next tick,
after yaw and toe corrections and before speed braking. Joint clipping,
the closed leg mechanisms and the one-tick delay affect the response.

## Speed envelope

`SpeedEnvelope` is the last stage before a torque command reaches the simulator. Below 90%
of a drive's joint-speed limit the command passes unchanged. Above it the applied torque
moves linearly toward the opposing torque limit and reaches full braking at the speed
limit. Every learning and baseline task, the Fourier standing preparation and the
`simulate` commands send their torques through it. `speed_braking_steps` counts the physics
ticks with a changed command. The [simulator](../simulation/README.md#state-and-timing)
rejects a tick that still leaves a drive above its limit.

[Selected configurations](../../configs/README.md)
