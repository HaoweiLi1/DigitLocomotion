# Reference Layer

[← Package](../README.md) · [Control](../control/README.md) · [Native ALIP](../native/alip/README.md)

Reference generators turn velocity commands, gait phase and physical state into motor targets
and rates. ALIP uses the native controller; Fourier uses periodic trajectories and a closure solver.
The Fourier closure is solved about the stance sole, so its residual tolerance holds at any
distance from the world origin.

Both reference classes keep the two latest target copies in `target_history` and clear
them on initialization. Set `history_size=None` for a full trace or pass a window size
in physics steps. Full traces grow by 2,000 samples per simulated second.

| File | Responsibility |
| :--- | :--- |
| [__init__.py](__init__.py) | Public comparison names |
| [planner.py](planner.py) | Python gait targets, support leg and step period |
| [alip.py](alip.py) | Native buffers, command frames, gait profiles and IK status |
| [fourier.py](fourier.py) | Fourier targets and coordinated reference variants |
| [balance.py](balance.py) | LIP foot placement and Cartesian IK for Fourier |
| [schedule.py](schedule.py) | `SpeedSchedule`: gait anchors interpolated across the forward-command range |
| [startup.py](startup.py) | Numerical standing preparation before scored Fourier walking |

## Fourier walking

Use `python -m src run --method fourier-lip` for the scheduled 1–3 m/s
controller. The low-level `fourier` command uses fixed coefficients and
reaches the right toe A speed limit at 0.328 s with its default settings.
The installation check uses `fourier --straight --vx .3` for that path.

## Gait and coordinates

The native ALIP bridge has 20 motor and 10 passive coordinates. The simulation layer maps those
to the arm-fixed Digit model. ALIP uses a time-based stance clock. Saved gait profiles determine
step period, clearance and target coordination.

The four non-RL controllers read a `speed_schedule`. It interpolates step period, COM height,
swing clearance, toe differential, late-stance landing offsets and forward feedforward at the
applied command. The values change at support exchanges. A standing start applies commands up
to the schedule's limit, and faster targets are reached at its acceleration.

[Configuration guide](../../configs/training/README.md) · [Eight-method commands](../../docs/flat-ground.md)

Coordinated Fourier-LIP can raise the minimum lateral landing separation without
changing the nominal step width. A positive touchdown extension also allows a
late transfer. The final quarter of swing latches incoming foot load at 20 N.
If no load occurred, the horizontal phase holds at its end while the vertical
target continues at its terminal velocity. The first load or the time limit
starts the next support phase. Unloading after initial contact does not delay
the transfer a second time. No course position or terrain height enters this rule.

## Reach saturation

`reach_saturation: "support-height-v1"` changes what a walking IK does when its position solve
stops on a knee bound. A support knee on its bound is held with zero rate and the swing-foot
rows are solved with the three swing joints, so the COM height becomes the reachable one.
Otherwise a swing knee on its bound moves the swing xy target toward the measured foot: six
bisections keep the largest checked fraction of the request, and the swing knee rate is zero
while the other joints fit the task rates in least squares. Failures that no knee bound
explains, and a measured foot xy that is itself infeasible at the requested swing height, still
raise `ControlInfeasible`. The native controller implements this for the uncoordinated ALIP
solve (`saturate_walking_ik`, `reach_saturation_steps`); [balance.py](balance.py) implements it
for coordinated Fourier-LIP. Converged solves take the original path.

The optional ALIP walking parameter `swing_toe_differential_rad` biases the two swing
toe motor position targets in opposite directions relative to their neutral values.
Positive values add to left A and right B. Left B and right A receive the opposite
offset. The value is in motor-output radians and defaults to zero. Stance toes retain
their passive reference. The flat-ground PDPI speed-limited profile combines this
bias with reduced swing clearance to soften loading at support exchange.
