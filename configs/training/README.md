# Speed Profiles

[← Configurations](../README.md) · [Run commands](../../docs/flat-ground.md) · [Results](../../data/README.md)

[Controller files](../controllers) contain the schedules used by the eight
published methods. [policy-schedule.json](policy-schedule.json) supplies
the common gait for training and the RL demo.

## Speed schedules

`speed_schedule` (version `speed-schedule-v1`) lists gait anchors by forward command. At each
support exchange the controller interpolates every field linearly at the applied command.
Commands outside the anchored range are rejected.

For scheduled ALIP, `height_transition_s` blends the measured standing COM height
above the initial left toe pitch joint into the scheduled height with a cubic curve.
The 0.48 s transition spans two nominal step periods at 2 m/s. Schedules saved without
this field apply the walking height immediately. Fourier uses its own preparation.

| Anchor field | Unit | Meaning |
| :--- | :--- | :--- |
| `speed_m_s` | m/s | Forward command of the anchor |
| `step_period_s` | s | Stance duration |
| `com_height_m` | m | COM height target |
| `foot_clearance_m` | m | Swing apex clearance |
| `swing_toe_differential_rad` | rad | Opposite bias of the two swing toe motor targets |
| `support_knee_offset_rad`, `landing_toe_offset_rad` | rad | Late-stance support-knee and incoming-toe offsets, blended in from `onset_phase` |
| `speed_feedforward_m_s` | m/s | Forward-command offset that calibrates the planner to this gait |
| `swing_yaw_scale` | – | PDPI, MPC and policy task: weight of the swing hip-yaw correction |
| `yaw_damping_nm_s_per_rad`, `yaw_limit_nm` | Nm s/rad, Nm | Stance yaw-moment rate gain and bound. Required for policies, optional as a pair for classical methods |
| `yaw_action_scale` | – | Policy task, optional: weight of the actor's hip-yaw correction |
| `step_reach_m` | m | Fourier-LIP: planar stance-to-landing reach |
| `min_step_width_m` | m | Optional Fourier-LIP minimum lateral placement in the support frame. Defaults to 0.1 m and preserves the recovery and reach caps. |
| `stance_toe_damping_nm_s_per_rad` | Nm s/rad | Optional damping opposite each supporting toe drive's measured rate. Zero keeps the passive support toes. |
| `touchdown_extension_s` | s | Optional maximum extra time for late contact in coordinated Fourier-LIP, from zero to 20% of the step period. |

`standing_start_limit_m_s` is the largest command applied from rest: 2.25 for the three ALIP
controllers and 2.5 for Fourier-LIP. After `settle_s` (6 s) the applied command moves toward
its target at `acceleration_m_s2` (0.1). The ALIP late-stance offsets are complete at 2.5 m/s,
so those controllers reach it by acceleration. Fourier-LIP applies its offsets above 2.5 m/s.

For a classical schedule with yaw gains, give both fields at every anchor.
The PDPI capture gains retain priority across support changes while recovery is
active. Recovery ends at the current scheduled gains. Without the pair, the classical
controller uses its fixed `whole_body_yaw` gains outside recovery.

The schedule is the only source of these anchor values. `walking_parameters` omits the period, height,
clearance and toe differential. The tracking files use `speed_gain` 1 and the PDPI/MPC feedback
files use `speed_feedforward_m_s` 0. For PDPI and MPC the scheduled feedforward and the feedback
action share the 0.8 m/s forward-correction range. The `stance-moment-v1` pelvis yaw moment is
active at every command (`above_speed_m_s` 0). ALIP-FB uses 200 Nm/rad, 60 Nm s/rad and a
70 Nm limit; the other three use 280 Nm/rad, 32 Nm s/rad and 45 Nm.

## Training and study inputs

| File | Purpose |
| :--- | :--- |
| [curriculum-schedule.json](curriculum-schedule.json) | Training stages, speed scenarios and decision budgets of the scheduled policy task |
| [validation-schedule.json](validation-schedule.json) | Frozen candidate-evaluation scenarios for that task |
| [robustness.json](robustness.json) | PPO and PPO-initialized six-action training |
| [independent.json](independent.json) | First independent six-action runs |
| [adaptation.json](adaptation.json), [adaptation-flat.json](adaptation-flat.json) | Three-stage independent runs and their weighted flat commands (m/s) |
| [retention.json](retention.json) | Joint fine-tuning of each learner's own actor |

The last four are block schedules for `train --training-schedule` on combined-v1. File paths inside
them are relative to `configs/`, except `parents`. See [which study used each](../../docs/training.md#multi-scene-schedules).

| Schedule field | Meaning |
| :--- | :--- |
| `blocks` | Ordered scenes, each block repeated `repeat` times. Off-policy transfers repeat only the mixed block, `transfer_repeats` times |
| `max_steps` | Cap for the block's flat episodes in 20 ms decisions. Courses use 1,750 and pushes the command's `--max-steps` |
| `force_n` | Magnitudes in N per world direction. The largest times 0.10 s bounds each impulse. |
| `graded`, `levels` | Course file, and the level trained in each of its two requested slots per family. Zero is the basic course |
| `push_episodes_per_level` | Scheduled push episodes before the force advances one level |
| `actor_action_cost` | Weight on mean squared normalized deterministic action in the actor loss |
| `retain_snapshots` | One-based episodes whose full training state is kept |
| `parents`, `protocol` | Repository-relative actor files and the reviewed commit |
| `episode_offset` | Advances the layout and reset seed sequence, in episodes |
| `draws` | Transitions per minibatch and stratum, with `hold` applied per speed |

## Optional controller fields

| Field | Unit | Meaning |
| :--- | :--- | :--- |
| `fourier_step_reach_m` | m | Bound on the horizontal stance-to-landing distance; the non-crossing lateral support component is preserved first. Without it the reference uses independent lateral and sagittal limits |
| `stance_hip_yaw_kp` | Nm/rad | Native support hip-yaw stiffness; defaults to 800 |
| `mpc_forward_reference` | – | `period-mean-v1` maps the forward command to impact speed for a symmetric periodic LIP step; omitted, the command is the impact-speed reference |

Gait files that only the tests read are kept in [tests/data/](../../tests/data/README.md).

## Lateral recovery

An optional `lateral_recovery` block enables multi-step capture placement. At each
physics tick the observer differences the whole-body COM velocity in world Y and
subtracts the previous lateral constraint force divided by total mass. A discrepancy
above `trigger_m_s2` (m/s²) enables capture for `steps` nominal step periods from
the last crossing. The detector uses neither the applied force nor its schedule.
The policy observation and action remain unchanged.

During recovery the planner uses a lateral impact velocity gain of 1/ω around the
nominal periodic orbit, with ω = √(g/h). ALIP limits the minimum separation with
`min_width_m` (m). Fourier limits lateral reach with `max_width_m` (m) before
projecting onto its planar reach bound. PDPI and the policy schedule use `yaw_damping_nm_s_per_rad`
(Nm s/rad) and `yaw_limit_nm` (Nm) for the stance moment. Motor effort and speed
limits still apply. Timeout or reset restores normal placement and gains.

At detection, compare the measured swing and stance foot positions in the world
frame. A push toward the stance side normally uses capture placement with the
recovery yaw gains for PDPI. A policy schedule with `stance_toe_gain_nm_s_per_m`
(Nm s/m) also applies the load-bounded toe correction and recovery yaw gains for
stance-side disturbances. This leaves swing width uncapped by the recovery mode.
For a disturbance toward the swing foot, the
available correction depends on whether that foot has passed the stance foot.

- When the swing foot leads, integrate the detected acceleration into a velocity
  change with a one-step exponential decay. Equal toe A and B efforts oppose the
  disturbance. The per-drive request uses `toe_gain_nm_s_per_m` (Nm s/m), bounded
  by `toe_lever_m` (m) times measured normal load and the motor torque limit.
- When it trails, the learned-policy schedule limits the current swing width
  with `first_max_width_m` (m) and uses the recovery yaw gains. The next swing
  has a full period available, so the width cap expires at transfer. Damping
  and the moment bound persist until recovery mode ends.

### Heading preview

The revised MPC, PDPI and policy schedules use `yaw_preview_s` (s) during
detected lateral disturbances. When yaw error grows, project its magnitude
at the current rate. Between `brake_start_rad` and `brake_full_rad` (rad),
linearly increase damping by up to `brake_damping_nm_s_per_rad` (Nm s/rad)
and interpolate the requested yaw moment bound toward `brake_limit_nm` (Nm).
The 0.10 s preview starts braking at 0.14 rad and reaches full weight at
0.20 rad. The added 38 Nm s/rad takes nominal damping from 32 to 70,
matching the high-speed damping. The moment bound never exceeds the existing
80 Nm recovery setting. The per-motor limits still apply. When yaw returns
toward zero or the recovery window ends, the normal gains resume.
MPC uses the observer only for yaw braking and retains its own placement solver.
