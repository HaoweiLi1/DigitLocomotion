"""Observation and action indices for direct policy feature connections."""


def yaw_connection(layout: str | None, symmetric: bool) -> dict[str, list[int]]:
    """Route stance-signed heading and yaw rate to the requested yaw action channels."""
    first = 64 if layout == "combined-v1" else 61
    return dict(observations=[first, first + 1], actions=[0] if symmetric else [0, 1])


def validate_combined_layout(config: dict, task: dict) -> None:
    """Reject saved six-action scheduled actors with inconsistent feature routing or sizes."""
    if task.get("action_layout") == "combined-v1" or config.get("input_dims") == 67:
        if (task.get("action_layout") != "combined-v1" or task["reward_version"] != "speed-yaw-v1"
                or config["input_dims"] != 67 or config["n_actions"] != 6
                or config.get("feature_skip") != yaw_connection("combined-v1", True)):
            raise ValueError("Incompatible combined policy layout")


def feature_skip_indices(
    config: dict[str, list[int]], input_dims: int, n_actions: int
) -> tuple[list[int], list[int]]:
    """Return unique, in-range observation and action indices without mutating config."""
    if set(config) != {"observations", "actions"}:
        raise ValueError("Feature skip requires observation and action indices")
    for name, size in (("observations", input_dims), ("actions", n_actions)):
        indices = config[name]
        if (not indices or len(set(indices)) != len(indices)
                or any(not isinstance(i, int) or not 0 <= i < size for i in indices)):
            raise ValueError("Feature skip indices must be unique and in range")
    return list(config["observations"]), list(config["actions"])
