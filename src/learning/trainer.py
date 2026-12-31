"""Train or evaluate one resolved task, tracking decisions, validation and restart state."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.learning.baselines import policy_env
from src.learning.checkpoint import save_training_checkpoint
from src.learning.curriculum import block_task, scheduled_task
from src.learning.evaluation import selection_key
from src.learning.perturbations import TrainingPulses
from src.learning.policies import ALGORITHMS
from src.learning.rollout import EpisodeMetrics
from src.learning.validation import validate_policy
from src.learning.workers import EnvPool


class Trainer:
    """Own one serial or parallel session and its output files."""

    def __init__(self, args, agent, env, algorithm, agent_config, task, schedule,
                 validation_scenarios, initialization, evaluate):
        """Keep the task shared by all episodes separate from the active environment."""
        self.args = args
        self.agent = agent
        self.env = env
        self.algorithm = algorithm
        self.agent_config = agent_config
        self.task = task
        self.schedule = schedule
        self.validation_scenarios = validation_scenarios
        self.initialization = initialization
        self.evaluate = evaluate
        self.blocks = isinstance(schedule, dict)
        self.independent = self.blocks and schedule.get("mode") in ("independent", "retention")
        self.retention = self.blocks and schedule.get("mode") == "retention"
        self.before = [x.detach().clone() for x in agent.actor.parameters()]
        self.records, self.total_decisions, self.updates = [], 0, 0
        self.validation_records, self.best = [], None
        self.next_validation = args.validation_every
        self.failure = self.viewer = self.validation_pool = self.validation_log = None
        self.pools = []
        self.stopped = False

    def checkpoint(self, path: Path, selection: dict | None = None) -> dict | None:
        """Write policy weights and optional selection state atomically."""
        args = self.args
        temp = path.with_suffix(".tmp")
        self.agent.save_checkpoint(temp)
        payload = None
        if selection is not None or args.validation_every or self.schedule or self.initialization:
            payload = torch.load(temp, weights_only=True)
            if args.validation_every or self.schedule or self.initialization:
                payload["training_protocol"] = dict(
                    validation_seeds=args.validation_seeds if args.validation_every else [],
                    selection_rule=args.selection_rule if args.validation_every else None,
                    training_schedule=self.schedule, validation_scenarios=self.validation_scenarios,
                    initialization=self.initialization,
                )
                if args.validation_max_steps is not None:
                    payload["training_protocol"]["validation_max_steps"] = args.validation_max_steps
            if selection is not None:
                payload["selection"] = selection
            torch.save(payload, temp)
        temp.replace(path)
        return payload

    def continuation(self) -> None:
        """Save training state at a completed serial episode boundary."""
        args = self.args
        settings = {
            key: getattr(args, key)
            for key in (
                "algorithm",
                "episodes",
                "total_steps",
                "seed",
                "warmup_steps",
                "critic_warmup_updates",
                "noise_sigma",
                "save_every",
                "validation_every",
                "validation_seeds",
                "validation_episodes",
                "selection_rule",
            )
        }
        if args.validation_max_steps is not None:
            settings["validation_max_steps"] = args.validation_max_steps
        save_training_checkpoint(
            args.output / "training_latest.pt",
            self.agent,
            self.env,
            dict(
                settings=settings,
                records=self.records,
                total_decisions=self.total_decisions,
                updates=self.updates,
                validation_records=self.validation_records,
                next_validation=self.next_validation,
                best=self.best,
                training_schedule=self.schedule,
                validation_scenarios=self.validation_scenarios,
                initialization=self.initialization,
            ),
        )
        if self.independent and len(self.records) in self.schedule.get("retain_snapshots", [8]):
            snapshot = args.output / f"training_{len(self.records):04d}.pt"
            snapshot.hardlink_to(args.output / "training_latest.pt")

    def validate(self, episode: int) -> None:
        """Evaluate the frozen actor and advance the validation interval."""
        args = self.args
        validation_task = self.task
        if args.validation_max_steps is not None:
            validation_task = {**self.task, "max_steps": args.validation_max_steps}
        validation = validate_policy(
            self.agent, validation_task, args.validation_seeds, args.validation_episodes,
            scenarios=self.validation_scenarios, pool=self.validation_pool,
        )
        selection = dict(
            selection_rule=args.selection_rule,
            episode=episode,
            control_step=self.total_decisions,
            validation_seeds=args.validation_seeds,
            aggregate=validation["aggregate"],
        )
        if args.validation_max_steps is not None:
            selection["validation_max_steps"] = args.validation_max_steps
        improved = self.best is None or (
            selection_key(validation["aggregate"], args.selection_rule)
            > selection_key(self.best["selection"]["aggregate"], args.selection_rule)
        )
        if improved:
            payload = self.checkpoint(args.output / "best.pt", selection)
            self.best = dict(selection=selection, checkpoint=payload)
        event = dict(**selection, selected=improved, episodes=validation["episodes"])
        self.validation_records.append(event)
        self.validation_log.write(json.dumps(event, allow_nan=False) + "\n")
        interval = args.validation_every
        self.next_validation = (self.total_decisions // interval + 1) * interval

    def report(self, status: str) -> None:
        """Publish current progress, including any interrupted episode."""
        args = self.args
        source = args.resume or args.checkpoint or args.finetune_from
        data = dict(
            status=status,
            completed=status == "complete",
            requested_episodes=None if args.total_steps else args.episodes,
            requested_control_steps=args.total_steps,
            episodes_completed=len(self.records),
            episodes=self.records,
            global_control_steps=self.total_decisions,
            learn_steps=self.agent.learn_steps,
            real_gradient_updates=self.updates,
            actor_parameters_changed=any(
                not torch.equal(a, b) for a, b in zip(self.before, self.agent.actor.parameters())
            ),
            elapsed_wall_seconds=time.monotonic() - self.start,
            reference=self.env.reference,
            algorithm=self.algorithm.upper(),
            mode="evaluation" if self.evaluate else "training",
            task_mode=self.env.task_mode,
            reward_version=self.env.reward_version,
            goal_success_rate=float(
                np.mean([r["termination_reason"] == "goal_reached" for r in self.records])
            )
            if self.records and self.env.task_mode == "goal"
            else None,
            full_duration_survival_rate=float(
                np.mean([r["termination_reason"] == "time_limit" for r in self.records])
            )
            if self.records and self.env.task_mode == "velocity"
            else None,
            checkpoint_origin=str(source) if source else (
                f"actor transfer from {self.initialization['source']['path']}"
                if self.initialization else "new policy"
            ),
            resumed_from=str(args.resume) if args.resume else None,
            continuation_checkpoint="training_latest.pt"
            if (args.output / "training_latest.pt").exists()
            else None,
            validation_events=len(self.validation_records),
            selection_rule=args.selection_rule if args.validation_every else None,
            best_validation=self.best["selection"] if self.best else None,
            policy_quality="not_evaluated",
            failure=self.failure,
            config_file="config.json",
        )
        temp = args.output / "report.tmp"
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(args.output / "report.json")

    def _parallel(self, episode_log, loss_log):
        """Collect parallel PPO rollouts in deterministic slot order."""
        args, agent, records = self.args, self.agent, self.records
        pool = EnvPool(args.parallel_envs)
        self.pools.append(pool)
        if args.validation_every:
            cases = len(args.validation_seeds) * len(self.validation_scenarios or [{}])
            self.validation_pool = EnvPool(min(args.parallel_envs, cases))
            self.pools.append(self.validation_pool)
        slots = [dict(task=None, buffer=[], steps=0) for _ in range(args.parallel_envs)]
        started = 0
        budget_end = False

        def begin(slot):
            """Assign the next episode; running episodes count at their planned length."""
            nonlocal started
            episode_task = {**self.task, "seed": self.task["seed"] + 1009 * started}
            if self.schedule:
                planned = records + [
                    dict(steps=other["task"]["max_steps"], scenario_task=other["task"])
                    for other in slots if other is not slot and other["task"] is not None
                ]
                episode_task = scheduled_task(
                    self.task, self.schedule, self.total_decisions / args.total_steps,
                    started, planned,
                    total_steps=args.total_steps,
                )
            slot.update(
                episode=started, task=episode_task, steps=0, losses=[],
                metrics=EpisodeMetrics(
                    episode_task["desired_velocity"], episode_task["action_limit"],
                    episode_task["max_steps"],
                ),
            )
            started += 1
            return episode_task

        def finish(slot):
            keys = set().union(*(x.keys() for x in slot["losses"]))
            row = dict(
                episode=slot["episode"],
                **(dict(scenario_task=slot["task"]) if self.schedule else {}),
                **slot["metrics"].finish(slot["info"]),
                loss_means={
                    k: float(np.mean([x[k] for x in slot["losses"] if k in x]))
                    for k in keys
                } if keys else None,
            )
            records.append(row)
            episode_log.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row, allow_nan=False), flush=True)
            slot["steps"] = 0

        first = pool.reset({i: begin(slot) for i, slot in enumerate(slots)})
        for i, slot in enumerate(slots):
            slot["state"] = first[i]
        while not budget_end:
            decisions = [agent.act(slot["state"]) for slot in slots]
            results = pool.step({i: d[0] for i, d in enumerate(decisions)})
            restart = {}
            completed = len(records)
            for i, slot in enumerate(slots):
                action, latent, log_prob, value = decisions[i]
                next_state, reward, done, info = results[i]
                budget_end = self.total_decisions + 1 >= args.total_steps
                if budget_end and not done:
                    # A budget cutoff bootstraps the current state without a failure penalty.
                    info = dict(info, termination_reason="training_budget",
                                terminated=False, truncated=True)
                    done = True
                slot["metrics"].add(action, reward, info)
                slot["buffer"].append((
                    slot["state"], latent, log_prob, value, reward,
                    agent.value(next_state), info["terminated"], done,
                ))
                slot.update(state=next_state, info=info, steps=slot["steps"] + 1)
                self.total_decisions += 1
                if done:
                    finish(slot)
                    if not budget_end:
                        restart[i] = begin(slot)
                if budget_end:
                    break
            if budget_end:
                # Episodes still running end as budget truncations in the record.
                for slot in slots:
                    if slot["steps"]:
                        slot["info"] = dict(
                            slot["info"], termination_reason="training_budget",
                            terminated=False, truncated=True,
                        )
                        finish(slot)
            for i, state in pool.reset({} if budget_end else restart).items():
                slots[i]["state"] = state
            if sum(len(slot["buffer"]) for slot in slots) >= agent.rollout_steps or budget_end:
                previous_updates = agent.learn_steps
                for slot in slots:
                    # Each environment's samples form one segment that ends by bootstrap.
                    for n, item in enumerate(slot["buffer"], 1):
                        agent.remember(*item[:7], item[7] or n == len(slot["buffer"]))
                    slot["buffer"] = []
                loss = agent.learn()
                self.updates += agent.learn_steps - previous_updates
                if loss:
                    for slot in slots:
                        slot["losses"].append(loss)
                    loss_log.write(json.dumps(
                        dict(control_step=self.total_decisions, episode=len(records), **loss),
                        allow_nan=False,
                    ) + "\n")
            if args.validation_every and (
                self.total_decisions >= self.next_validation or budget_end
            ):
                self.validate(len(records))
            if len(records) // args.save_every > completed // args.save_every or budget_end:
                self.checkpoint(args.output / "checkpoint.pt")
                self.checkpoint(args.output / f"checkpoint_{len(records):04d}.pt")
            if len(records) > completed:
                self.report("running")
        return slots[0]["state"]

    def _serial(self, episode_log, loss_log):
        """Advance one episode at a time, preserving update and checkpoint order."""
        args, agent, records = self.args, self.agent, self.records
        task, schedule, algorithm = self.task, self.schedule, self.algorithm
        if self.retention:
            sampler = agent.memory.retention
            collection = len(schedule["blocks"][0]["scenes"])
        for episode in range(len(records), args.total_steps or args.episodes):
            episode_task = task
            label, pushes = {}, []
            if self.blocks:
                episode_task, label, pushes = block_task(task, schedule, records)
            elif schedule:
                episode_task = scheduled_task(task, schedule,
                                              self.total_decisions / args.total_steps, episode,
                                              records, total_steps=args.total_steps)
            if schedule:
                self.env = policy_env(**episode_task)
            if self.retention:
                self.env.retention_training = True
                sizes, sampled = sampler.sizes.copy(), sampler.sampled.copy()
                group = (sampler.holds[episode_task["desired_velocity"][0]]
                         if label["scene"] == "flat" else sampler.approach)
            state, done = self.env.reset(), False
            if self.retention and episode == 0:
                observation = torch.as_tensor(state, dtype=torch.float32)
                with torch.no_grad():
                    torch.testing.assert_close(agent.actor(observation),
                                               sampler.parent(observation), rtol=0, atol=0)
            steps = TrainingPulses(self.env, pushes) if pushes else self.env
            metrics = EpisodeMetrics(
                self.env.desired_velocity, self.env.action_limit, self.env.max_steps
            )
            episode_losses = []
            if self.independent:
                squared_actions = np.zeros(self.env.action_dim)
            while not done:
                if args.zero_action:
                    action = np.clip(
                        np.random.normal(0, args.zero_noise_sigma, self.env.action_dim),
                        -self.env.action_limit,
                        self.env.action_limit,
                    )
                elif algorithm == "ppo":
                    action, latent, log_prob, value = agent.act(
                        state, deterministic=self.evaluate and not args.stochastic_policy
                    )
                elif (not self.evaluate and self.total_decisions < args.warmup_steps
                      and self.initialization is None and not self.independent):
                    action = np.random.uniform(
                        -0.25 * self.env.action_limit, 0.25 * self.env.action_limit,
                        self.env.action_dim,
                    )
                else:
                    agent.noise.sigma = args.noise_sigma * max(
                        0.5, 1.0 - self.total_decisions / 50000.0
                    )
                    action = agent.choose_action(state, episode, self.evaluate)
                next_state, reward, done = steps.step(action)
                if self.independent:
                    squared_actions += np.square(action)
                    if "actor_action_cost" in schedule and "first_posture" not in label:
                        peaks = (self.env.decision_peak_yaw, self.env.decision_peak_lateral,
                                 self.env.decision_peak_tilt)
                        for axis, value, limit in zip(("heading", "lateral", "tilt"), peaks,
                                                      (.2, .2, math.radians(10))):
                            if value > limit:
                                label["first_posture"] = dict(
                                    axis=axis, peak=value, decision_end_s=self.env.physics.d.time
                                )
                                break
                info = self.env.last_info
                budget_end = bool(args.total_steps and self.total_decisions + 1 >= args.total_steps)
                if budget_end and not done:
                    # A budget cutoff bootstraps the current state without a failure penalty.
                    info = dict(
                        info,
                        termination_reason="training_budget",
                        terminated=False,
                        truncated=True,
                    )
                    done = True
                metrics.add(action, reward, info)
                if not self.evaluate:
                    loss = None
                    previous_updates = agent.learn_steps
                    if algorithm == "ppo":
                        agent.remember(
                            state,
                            latent,
                            log_prob,
                            value,
                            reward,
                            agent.value(next_state),
                            info["terminated"],
                            done,
                        )
                        if (
                            len(agent.rollout) >= agent.rollout_steps
                            or budget_end
                            or (done and not args.total_steps and episode == args.episodes - 1)
                        ):
                            loss = agent.learn()
                    else:
                        agent.remember(state, action, reward, next_state, info["terminated"])
                        if self.retention:
                            if group == sampler.approach:
                                if self.env.course_contacts:
                                    group = sampler.terrain
                                elif pushes and any(e.impulse_world_ns.any()
                                                    for e in steps.events):
                                    group = sampler.recovery
                            sampler.index(agent.memory.count - 1, group)
                        ready = (episode >= collection if self.retention
                                 else self.total_decisions >= args.warmup_steps)
                        if ready:
                            loss = agent.learn(
                                update_actor=agent.learn_steps >= args.critic_warmup_updates
                            )
                    self.updates += agent.learn_steps - previous_updates
                    if loss:
                        episode_losses.append(loss)
                        loss_log.write(
                            json.dumps(
                                dict(control_step=self.total_decisions, episode=episode, **loss),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                self.total_decisions += 1
                state = next_state
                if self.viewer:
                    self.viewer.sync()
            if self.blocks:
                label["heading_margin_rad"] = .2 - self.env.max_physics_heading_rad
                label["pulses"] = steps.report() if pushes else []
                label["contacts"] = list(self.env.course_contacts.values())
                label["exit_s"] = self.env.course_exit_s
                if self.independent:
                    label["action_rms"] = np.sqrt(squared_actions / self.env.steps).tolist()
                    if algorithm != "sac":
                        label["exploration_sigma"] = agent.noise.sigma
            if self.retention:
                label.update(collected=(sampler.sizes - sizes).tolist(),
                             sampled=(sampler.sampled - sampled).tolist(),
                             clear_since_s=self.env.clear_since_s,
                             critic_updates=len(episode_losses),
                             actor_updates=sum(x["actor_updated"] for x in episode_losses))
            keys = set().union(*(x.keys() for x in episode_losses))
            row = dict(
                episode=episode,
                **(dict(scenario_task=episode_task) if schedule else {}),
                **label,
                **metrics.finish(info),
                loss_means={
                    k: float(np.mean([x[k] for x in episode_losses if k in x])) for k in keys
                }
                if keys
                else None,
            )
            records.append(row)
            episode_log.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row, allow_nan=False), flush=True)
            finished = budget_end or (not args.total_steps and episode == args.episodes - 1)
            self.stopped = bool(
                not self.evaluate
                and not finished
                and args.stop_after_episodes
                and len(records) >= args.stop_after_episodes
            )
            if (
                not self.evaluate
                and args.validation_every
                and (self.total_decisions >= self.next_validation or finished)
            ):
                self.validate(episode)
            if not self.evaluate and (
                (episode + 1) % args.save_every == 0 or finished or self.stopped
            ):
                self.checkpoint(args.output / "checkpoint.pt")
                self.checkpoint(args.output / f"checkpoint_{episode + 1:04d}.pt")
                if self.env.last_info["terminated"] or self.env.last_info["truncated"]:
                    self.continuation()
            if self.retention and len(records) == collection and not sampler.sizes.all():
                self.report("insufficient_exposure")
                return None
            self.report("running")
            if budget_end or self.stopped:
                break
        return state

    def run(self, resume_context: dict | None = None) -> int:
        """Execute the requested budget, verify the final policy and close resources."""
        args, agent = self.args, self.agent
        if resume_context:
            self.records = resume_context["records"]
            self.total_decisions = resume_context["total_decisions"]
            self.updates = resume_context["updates"]
            self.validation_records = resume_context["validation_records"]
            self.next_validation = resume_context["next_validation"]
            self.best = resume_context["best"]
            if self.best:
                torch.save(self.best["checkpoint"], args.output / "best.pt")
        self.start = time.monotonic()
        try:
            if args.initialize_from or args.finetune_from or (self.blocks and not resume_context):
                self.checkpoint(args.output / "initial_policy.pt")
            if args.gui:
                import mujoco.viewer

                self.viewer = mujoco.viewer.launch_passive(self.env.physics.m, self.env.physics.d)
                self.viewer.opt.geomgroup[5] = 1
            self.report("running")
            with (
                (args.output / "episodes.jsonl").open("x", buffering=1) as episode_log,
                (args.output / "losses.jsonl").open("x", buffering=1) as loss_log,
                (args.output / "validation.jsonl").open("x", buffering=1) as self.validation_log,
            ):
                for previous in self.records:
                    episode_log.write(json.dumps(previous, allow_nan=False) + "\n")
                for previous in self.validation_records:
                    self.validation_log.write(json.dumps(previous, allow_nan=False) + "\n")
                if args.parallel_envs:
                    state = self._parallel(episode_log, loss_log)
                else:
                    state = self._serial(episode_log, loss_log)
                    if state is None:
                        return 0
            if not self.evaluate:
                extras = {} if self.algorithm == "ppo" else dict(noise_sigma=args.noise_sigma)
                restored = ALGORITHMS[self.algorithm](
                    **self.agent_config, device="cpu", **extras
                )
                restored.load_checkpoint(args.output / "checkpoint.pt")
                np.testing.assert_array_equal(
                    agent.choose_action(state, 0, True), restored.choose_action(state, 0, True)
                )
            self.report("stopped" if self.stopped else "complete")
        except BaseException as exc:
            self.failure = f"{type(exc).__name__}: {exc}"
            self.report("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
            raise
        finally:
            for pool in self.pools:
                pool.close()
            if self.viewer:
                self.viewer.close()
            np.savetxt(args.output / "scores.txt", [r["score"] for r in self.records])
        return 0
