"""Environment worker processes for parallel sample collection and validation."""

import multiprocessing

from src.learning.baselines import policy_env
from src.simulation.mujoco import MujocoSimulation, shared_flat_models


def _serve(connection):
    """Own one task environment; answer reset and step requests until told to close."""
    env = None
    while True:
        command, payload = connection.recv()
        if command == "close":
            return
        try:
            if command == "reset":
                if payload is not None:
                    env = policy_env(**payload)
                result = env.reset()
            else:
                state, reward, done = env.step(payload)
                result = state, reward, done, env.last_info
        except Exception as exc:
            # A worker has no caller frame; the parent re-raises its failure.
            connection.send((False, f"{type(exc).__name__}: {exc}"))
            return
        connection.send((True, result))


class EnvPool:
    """Step several task environments at once, one forked process per environment.

    Each worker builds its environment from a task dictionary, so episodes keep the seeds,
    controller settings and failure classification of serial runs. The flat-ground model is
    compiled once before forking and shared by every worker.
    """

    def __init__(self, size: int):
        if size < 1:
            raise ValueError("An environment pool needs at least one worker")
        context = multiprocessing.get_context("fork")
        self.connections, self.processes = [], []
        with shared_flat_models():
            MujocoSimulation()
            for _ in range(size):
                parent, child = context.Pipe()
                process = context.Process(target=_serve, args=(child,), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)

    def __len__(self):
        return len(self.connections)

    def _receive(self, index):
        ok, result = self.connections[index].recv()
        if not ok:
            raise RuntimeError(f"Environment worker {index} failed: {result}")
        return result

    def reset(self, tasks: dict) -> dict:
        """Reset workers by index; a task builds a new environment, None reuses the current one."""
        for index, task in tasks.items():
            self.connections[index].send(("reset", task))
        return {index: self._receive(index) for index in tasks}

    def step(self, actions: dict) -> dict:
        """Apply one action per listed worker; return (state, reward, done, info) by index."""
        for index, action in actions.items():
            self.connections[index].send(("step", action))
        return {index: self._receive(index) for index in actions}

    def close(self):
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, ConnectionResetError):
                # A worker exits immediately after returning its original error.
                pass
            finally:
                connection.close()
        for process in self.processes:
            process.join()
