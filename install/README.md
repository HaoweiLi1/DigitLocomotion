# Installation

[← Project](../README.md) · [Run](../docs/flat-ground.md) · [Tests](../tests/README.md)

Build the Python environment and native extensions once, then run the selected methods from
the repository root.

## 1. Get the project

```bash
git clone https://github.com/HaoweiLi1/DigitLocomotion.git
cd DigitLocomotion
```

Use Linux x86_64 with Conda, a C++14 compiler, CMake ≥3.18, Make and `pkg-config`.

## 2. Create the Conda environment

```bash
PYTHONNOUSERSITE=1 conda env create -f install/environment.yml
conda activate digit_locomotion
```

The environment includes Python 3.10.12, MuJoCo 2.3.7, PyTorch 2.2.2 (CPU), Pinocchio 2.6.21,
NumPy 1.25.2 and the test/plotting tools. `PYTHONNOUSERSITE=1` is saved as an environment variable.

## 3. Build native extensions

```bash
cmake -S install -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O2 -g" \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DPython_EXECUTABLE="$CONDA_PREFIX/bin/python"
cmake --build build -j2
```

CMake places the Python extensions in `src/native/`. Rebuild after moving the
checkout: the closure library embeds the model resource path during compilation.

## 4. Run a method

Check startup on flat ground. The terminal should report `time_limit` after
six simulated seconds. No viewer or training is required.

```bash
python -m src run --seconds 6
```

[Compare methods](../README.md#quick-start) · [Try a planner](../README.md#write-a-gait-planner) · [Replay a terrain case](../scripts/README.md#replay-one-case)

The full installation check runs native and Python tests, short simulations and training checks.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m src check --output outputs/install-check-01
```

## Rendering and recording

Install `ffmpeg` for video encoding. MuJoCo rendering uses a working desktop OpenGL context or a
supported headless backend. [Command help](../src/commands/README.md) lists simulation
and replay entry points; [media](../docs/media/README.md) indexes existing recordings.
