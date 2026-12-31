"""Plan the next landing with Digit's built-in ALIP-MPC gait."""


def plan(step):
    """Return (forward, left) in metres from the stance foot."""
    return step.mpc()
