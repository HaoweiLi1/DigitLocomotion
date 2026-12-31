"""Phase 2 case plan: the 100 N reference grid and compact common-disturbance blocks.

Each unit is one `python -m src push` invocation on one start, so a fall before onset or a
crash affects only that unit. A case key names every factor except the method, and paired
comparisons match keys. Forces are world-frame magnitudes in N, durations in 20 ms decisions,
speeds in m/s and phases in step fractions.
"""


CONTROLLERS = ("alip-fb", "fourier-lip", "alip-pdpi", "alip-mpc")
LEARNERS = ("ppo", "ddpg", "td3", "sac")
SEEDS = (201, 202, 203, 204)
NONLATERAL = ("forward", "backward", "forward-left", "forward-right", "backward-left",
              "backward-right")
# One support and phase per start, so every coverage block is balanced over both supports.
CELLS = {201: ("left", 0.2), 202: ("left", 0.7), 203: ("right", 0.2), 204: ("right", 0.7)}
METHODS = (*CONTROLLERS, "zero", *LEARNERS, *(a + "-child" for a in LEARNERS))


def unit(block, seed, stance, phases, directions, forces, speed=2.0, steps=5, second=None):
    """Return one invocation with its case keys."""
    spec = dict(block=block, seed=seed, stance=stance, phases=list(phases),
                directions=list(directions), forces=list(forces), speed=speed,
                duration_steps=steps, second_push=second)
    spec["name"] = (f"{block}-v{speed:g}-s{seed}-{stance}-p{'_'.join(map(str, phases))}"
                    f"-{'_'.join(directions)}-f{'_'.join(f'{f:g}' for f in forces)}-d{steps}"
                    + (f"-{second}" if second else ""))
    spec["keys"] = [case_key(spec, phase, direction, force) for direction in directions
                    for phase in phases for force in forces]
    return spec


def case_key(spec: dict, phase: float, direction: str, force: float) -> str:
    """Name one case by every factor except the method; zero forces share one direction."""
    direction = "none" if force == 0 else direction
    return (f"{spec['block']}|v{spec['speed']:g}|s{spec['seed']}|{spec['stance']}|p{phase:g}"
            f"|{direction}|f{force:g}|d{spec['duration_steps']}|{spec['second_push'] or 'single'}")


def plan() -> list[dict]:
    """Return the 82 cases per method: 48 reference and 34 coverage cases."""
    units = []
    for seed in SEEDS:
        for stance in ("left", "right"):
            # PLAN matched evaluation: two lateral pushes and one separate zero control.
            units.append(unit("main", seed, stance, (0.2, 0.7), ("left", "right"), (100.,)))
            units.append(unit("main", seed, stance, (0.2, 0.7), ("left",), (0.,)))
    for seed in (201, 204):
        stance, phase = CELLS[seed]
        # Controls are the identical main-grid zero cases on these starts.
        units.append(unit("direction", seed, stance, (phase,), NONLATERAL, (100.,)))
    for speed, first in ((1.0, ("left", "right")), (3.0, ("right", "left"))):
        for seed, direction in zip((202, 203), first):
            stance, phase = CELLS[seed]
            units.append(unit("speed", seed, stance, (phase,), (direction,), (0., 100.), speed))
    for seed, directions in ((201, ("left", "right")), (204, ("right", "left"))):
        stance, phase = CELLS[seed]
        for direction, force, steps in zip(directions, (125., 50.), (4, 10)):
            units.append(unit("duration", seed, stance, (phase,), (direction,), (0., force),
                              steps=steps))
    for seed, (same, opposite) in ((202, ("left", "right")), (203, ("right", "left"))):
        stance, phase = CELLS[seed]
        units.append(unit("pair", seed, stance, (phase,), (same,), (0., 100.), second="same"))
        units.append(unit("pair", seed, stance, (phase,), (opposite,), (100.,),
                          second="opposite"))
    keys = [key for spec in units for key in spec["keys"]]
    if len(keys) != 82 or len(set(keys)) != 82:
        raise ValueError("The case plan must hold 82 distinct keys")
    return units


def control_key(key: str) -> str:
    """Return the zero-force case that shares this case's start, timing and command."""
    block, speed, seed, stance, phase, _, force, steps, second = key.split("|")
    if block == "direction":
        block = "main"
    if block == "pair":
        second = "same"
    return "|".join((block, speed, seed, stance, phase, "none", "f0", steps, second))


def development() -> list[dict]:
    """Use every 100 N lateral and zero-control cell on 101 and 102."""
    return [unit("main", seed, stance, (.2, .7), directions, (force,))
            for seed in (101, 102) for stance in ("left", "right")
            for directions, force in [(("left", "right"), 100.), (("left",), 0.)]]
