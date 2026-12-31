# Digit in motion

https://github.com/user-attachments/assets/748e8629-3ad2-4e89-8386-6ff60c6ed4b7

[Project](../../README.md) · [Results](../../data/README.md) · [Build instructions](../../scripts/README.md#rebuild-the-presentation)

Each scene shows eight controllers on one task. The top row in blue shows
ALIP-FB, Fourier-LIP, ALIP-PDPI and ALIP-MPC. The bottom row in orange shows
PPO, DDPG, TD3 and SAC adding learned corrections to an ALIP gait.

The counter covers all trials for the task. Each scene shows one start.

| Film time | Trials counted | Passed |
| --- | --- | ---: |
| 0–8 s | Constant speeds | 432/432 |
| 8–12 s | Lateral pushes | 384/384 |
| 12–53 s | Intermediate courses (profiles A and B) | 192/192 |
| 53–61 s | Six additional surfaces, optimized gait | 89/96 |

## Watch the comparison

The cameras follow each robot at the same scale. The clock shows trial time
except during the push, where zero marks force onset.

| Film time | Frames at 50 fps | Task | Speed |
| --- | --- | --- | ---: |
| 0–4 s | 0–199 | Flat ground | 1 m/s |
| 4–8 s | 200–399 | Flat ground | 3 m/s |
| 8–12 s | 400–599 | 100 N lateral push for 0.10 s | 2 m/s |
| 12–17 s | 600–849 | Waves with 2 cm amplitude and 1 m wavelength | 1 m/s |
| 17–22 s | 850–1099 | Staggered blocks 2–4 cm high | 1 m/s |
| 22–27 s | 1100–1349 | 5° ramp and descent | 1 m/s |
| 27–32 s | 1350–1599 | Four 4 cm steps and a landing | 1 m/s |
| 32–37 s | 1600–1849 | Random uneven ground with 6 cm relief | 1 m/s |
| 37–53 s | 1850–2649 | Continuous rough ground, ramp and stairs | 1 m/s |
| 53–61 s | 2650–3049 | Optimized gaits on a different uneven surface | 1 m/s |

The final scene shows four of the [seven failed trials](../../data/README.md#seven-misses).
The heading label appears at the first violation. Fourier-LIP reaches a toe speed limit at 9.533 s of the trial.
Its view holds the terminal pose with a stop label as the other walks continue.

## Rendering checks

The MP4 uses one 50 Hz pose per frame. The GIF takes every second frame for
two seconds starting at film frames 45, 248, 430, 947 and 1470. Both play at 1×.
Check each cut against its task, camera scale and clock. The eight arrows point
towards world +Y on frames 475–479. Scoring uses the full 2 kHz simulation.

## Source data

[TD3 poses](poses/qualification.npz), [comparison poses](poses/comparison.npz)
and [course poses](poses/courses.npz) contain the 80 motion clips and the eight
speed sweeps. [motion.py](../../scripts/motion.py) groups them by controller.
Pelvis positions use world coordinates in metres.

- **Flat ground.** The clips begin at trial time 18 s for both 1 and 3 m/s with seed
  `2026120731`. The [speed plot](speed.png) uses the 432 fixed-speed walks in
  [flat-ground.jsonl](../../data/flat-ground.jsonl). Each error is the 60 s mean
  forward speed minus the command, in cm/s. The arrays named `sweep_x` store
  pelvis positions from separate variable-speed walks.
- **Push.** With seed `101`, the pulse starts at phase 0.7 on left support.
  Fourier-LIP reaches this phase at 10.26 s and the other controllers at 10.14 s.
  Both the film and [lateral displacement](push.png) align the actual force onset.
- **Terrain.** The [intermediate courses](terrain.png) use profile B. The film
  shows seed `301` from 6.4 s, with the first surface beginning at 7.1 m.
  The push and terrain replays matched the saved timing, motion peaks and outcomes.
- **Optimized gaits.** The final scene shows Digit crossing a 4 m stretch of uneven
  ground at 1 m/s. The [heading traces](heading.png) cover 6.4–14.4 s or until a stop.
  [ALIP-MPC](poses/mpc-gait-comparison.npz) pairs original and optimized gaits.
  The two TD3 files pair RL off and on for [rough A](poses/td3-rough-a.npz)
  and [rough B](poses/td3-rough-b.npz). Each pair stores its layout and reset
  seeds alongside the [motion samples](../../scripts/README.md#trace-a-heading-error).

[Gait tuning](gaits.png) · [Controller comparison](../../README.md#gait-tuning-and-rl-on-uneven-ground) · [Case tables](../../data/README.md)
