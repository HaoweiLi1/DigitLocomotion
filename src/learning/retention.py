"""Stratified transition indices and same-state actor retention in normalized action units."""

from copy import deepcopy

import numpy as np
import torch


class Retention:
    """Keep a frozen parent and index one complete run by command and observed event."""

    def __init__(self, actor: torch.nn.Module, capacity: int, schedule: dict, batch: int):
        """Order the batch with ordinary walking first for the deterministic loss."""
        self.parent = deepcopy(actor).eval().requires_grad_(False)
        speeds = [s["desired_velocity"][0] for s in schedule["flat_schedule"][0]["scenarios"]]
        self.holds = {speed: i for i, speed in enumerate(speeds)}
        self.approach, self.recovery, self.terrain = range(len(speeds), len(speeds) + 3)
        draws = schedule["draws"]
        counts = [draws["hold"]] * len(speeds) + [
            draws[k] for k in ("approach", "recovery", "terrain")
        ]
        if sum(counts) != batch or min(counts) < 1 or len(self.holds) != len(speeds):
            raise ValueError("Invalid replay quotas or duplicate commands")
        self.normal = sum(counts[:-2])
        self.strata = np.repeat(np.arange(len(counts)), counts)
        self.indices = np.empty((len(counts), capacity), dtype=np.int32)
        self.sizes = np.zeros(len(counts), dtype=np.int64)
        self.sampled = np.zeros_like(self.sizes)

    def index(self, row: int, group: int) -> None:
        """Assign the appended replay row to exactly one stratum."""
        self.indices[group, self.sizes[group]] = row
        self.sizes[group] += 1

    def sample(self) -> np.ndarray:
        """Draw uniformly with replacement in each stratum and count actual draws."""
        rows = self.indices[self.strata, np.random.randint(self.sizes[self.strata])]
        self.sampled += np.bincount(self.strata)
        return rows

    def snapshot(self) -> dict:
        """Serialize only populated replay indices and cumulative draw counts."""
        return dict(indices=[torch.from_numpy(a[:n].copy())
                             for a, n in zip(self.indices, self.sizes)],
                    sampled=torch.from_numpy(self.sampled.copy()))

    def restore(self, saved: dict, count: int) -> None:
        """Recover the exact per-stratum index order from the completed boundary."""
        rows = saved["indices"]
        if len(rows) != len(self.sizes) or not np.array_equal(
            np.sort(torch.cat(rows).numpy()), np.arange(count)
        ):
            raise ValueError("Replay strata do not partition the saved transitions")
        for i, group in enumerate(rows):
            self.sizes[i] = len(group)
            self.indices[i, :len(group)] = group.numpy()
        self.sampled[:] = saved["sampled"].numpy()

    def cost(self, state: torch.Tensor, mean: torch.Tensor, metrics: dict) -> torch.Tensor:
        """Sum channel errors per normal state and report their mean squares."""
        delta = (mean - self.parent(state))[:self.normal]
        mse = delta.square().mean(dim=0)
        for i, value in enumerate(mse.detach().tolist()):
            metrics[f"parent_mse_{i}"] = value
        return mse.sum()
