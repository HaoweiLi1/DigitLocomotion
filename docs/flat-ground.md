# Flat-ground walking

[Project](../README.md) · [Installation](../install/README.md) · [Results](../data/README.md) · [Report fields](interfaces.md#episode-reports)

## Single episode

`python -m src run` starts ALIP-FB at 1 m/s with seed 42. Built-in methods
accept forward speeds from 1 to 3 m/s. Use `--seed` to change the initial velocity
perturbation and `--seconds` to set the duration including startup.

A scheduled gait first settles for 6 s. Above the standing-start limit, it
accelerates at 0.1 m/s². At 3 m/s the default 66 s leaves 52.5 s at full speed
for ALIP methods and 55 s for Fourier-LIP. For a 60 s hold, allow 73.5 s
and 71 s respectively.

## Commands

```bash
python -m src run --method td3 --speed 3 --seconds 73.5
python -m src run --method fourier-lip --speed 3 --seconds 71
python -m src run --method alip-pdpi --compare ppo sac --command-plan 6:3 36:1
```

The last command starts at 1 m/s, requests 3 m/s at 6 s and returns to 1 m/s
at 36 s. Each controller follows its own [speed schedule](../configs/training/README.md#speed-schedules).
All panels share the speed requests and seed. Fourier-LIP uses its own standing preparation.

## Reports and maintenance

See [episode fields](../README.md#inspect-the-output) for the distinction between
whole-run and full-command speed. The [controller files](../configs/controllers)
hold the published settings. `--preset demo` selects the training examples.
For mass, payload or friction changes, use [model variation](interfaces.md)
with `baseline` or `evaluate`.

## Core acceptance

A fixed-command case completes 60 scored seconds, keeps whole-hold and last-30-second mean
speed within ±0.05 m/s of command, and stays within 0.2 rad heading, 0.2 m lateral displacement
and 10° tilt. For the scheduled controllers and actors the hold is the full-command interval
reported as `full_command_seconds`; heading, lateral displacement and tilt cover the whole
episode including startup and acceleration. A sweep case completes its plan within the same
heading, lateral and tilt limits. Evaluation uses the selected method's saved reset,
preparation and startup settings.

Full regression requires 54/54 holds and 6/6 sweeps. Use the six
flat starts, nine commands from 1 to 3 m/s in 0.25 m/s
steps and one 66 s sweep per start with `--command-plan 6:3 36:1 --seconds 66`.

- **Startup** for scheduled ALIP rows, on the 2 m/s hold. With `z_ss` the mean base Z over
  `6 ≤ t < 66` s, require `max(0, z_ss - min(z)) ≤ 0.020 m` and `max(abs(y - y[0])) ≤ 0.080 m` in the
  first 2 s and the first 6 s. Fourier-LIP keeps its own preparation. The scorer reports startup
  separately from `passed`, so check both. An early end leaves startup unmeasured, which is no pass.
