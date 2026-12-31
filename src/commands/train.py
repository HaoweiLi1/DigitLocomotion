"""Train residual DDPG, TD3, PPO or SAC and evaluate checkpoints under saved task settings."""

import argparse
import datetime
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

from src.experiments import command_plan, variation_fields
from src.learning.baselines import policy_env
from src.learning.checkpoint import (
    TRAINING_FORMAT,
    initialize_independent_actor,
    initialize_speed_actor,
    initialize_terrain_actor,
    restore_training_checkpoint,
)
from src.learning.curriculum import (
    resolve_blocks,
    scenario_task,
    validate_schedule,
)
from src.learning.env import REWARD_VERSIONS
from src.learning.evaluation import (
    DEFAULT_SELECTION_RULE,
    LEGACY_SELECTION_RULE,
    SELECTION_RULES,
)
from src.learning.features import validate_combined_layout, yaw_connection
from src.learning.policies import ALGORITHMS
from src.learning.retention import Retention
from src.learning.trainer import Trainer
from src.paths import CONFIGS, DATA, MODELS, ROOT, checkpoint_path
from src.provenance import capture_provenance, file_identity
from src.simulation.terrain import read_terrain


def resolve_task(args, previous):
    """Unspecified evaluation options inherit the checkpoint, including duration/noise."""
    defaults = dict(
        reference="alip",
        task_mode="velocity",
        reward_version="instant-v1",
        goal=0.3,
        max_steps=3000,
        action_repeat=40,
        action_limit=0.02,
        desired_velocity=[0.05, 0.0],
        initial_velocity_noise=0.02,
    )
    if previous:
        # Older checkpoints used instantaneous rewards and did not save controller JSON.
        previous = {"reward_version": "instant-v1", **previous}
        if "control_config" not in previous:
            previous["control_config"] = json.loads((CONFIGS / "walking_pd.json").read_text())
    task = {**defaults, **previous}
    overrides = {}
    for key in defaults:
        value = getattr(args, key, None)
        if value is not None:
            if (
                previous
                and key
                in ("reference", "task_mode", "reward_version", "action_limit", "action_repeat")
                and value != task[key]
            ):
                raise ValueError(
                    f"Checkpoint task mismatch: {key}; train a new policy for a changed task"
                )
            if value != task[key]:
                overrides[key] = value
            task[key] = value
    task["seed"] = args.seed
    if getattr(args, "action_layout", None):
        if previous and previous.get("action_layout") != args.action_layout:
            raise ValueError("Checkpoint action layout differs from the requested layout")
        task["action_layout"] = args.action_layout
    if getattr(args, "terrain_config", None):
        task["terrain_config"] = read_terrain(args.terrain_config)
        overrides["terrain_config"] = task["terrain_config"]
    if args.pd_config:
        if previous and not getattr(args, "finetune_from", None):
            raise ValueError("Evaluation uses the checkpoint controller configuration")
        task["control_config"] = json.loads(args.pd_config.read_text())
        if previous:
            overrides["control_config"] = task["control_config"]
    policy_control = getattr(args, "policy_control_config", None)
    if policy_control is not None:
        if not previous or args.pd_config:
            raise ValueError("Frozen controller override requires a checkpoint and no --pd-config")
        task["control_config"] = json.loads(policy_control.read_text())
        overrides["control_config"] = task["control_config"]
    return task, overrides


def _argument_parser(evaluate: bool) -> argparse.ArgumentParser:
    """Build the shared training and evaluation CLI with mode-specific defaults."""
    parser = argparse.ArgumentParser(prog="python -m src " + ("evaluate" if evaluate else "train"),
                                     description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--episodes", type=int, default=5 if evaluate else 500)
    budget.add_argument(
        "--total-steps", type=int, help="Exact training budget in control decisions"
    )
    parser.add_argument(
        "--max-steps", type=int, help="Control decisions; fresh runs default to 3000 (60 s)"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--parallel-envs", type=int, default=0,
        help="PPO training: step this many environment processes side by side",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--initialize-from", type=Path,
        help="Initialize from a compatible actor of the same algorithm",
    )
    parser.add_argument(
        "--resume", type=Path, help="Continue an episode-boundary training snapshot"
    )
    parser.add_argument(
        "--finetune-from", type=Path,
        help="New PPO stage retaining actor, critic, exploration and optimizer; fresh samples/RNG",
    )
    parser.add_argument(
        "--stop-after-episodes",
        type=int,
        help="Stop at this global completed-episode count without changing the planned budget",
    )
    parser.add_argument(
        "--validation-every",
        type=int,
        default=0,
        help="Validate at episode boundaries after this many control decisions; 0 disables",
    )
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[101, 103])
    parser.add_argument("--validation-episodes", type=int, default=1)
    parser.add_argument(
        "--validation-max-steps", type=int,
        help="Frozen validation horizon in decisions; defaults to the training episode horizon",
    )
    parser.add_argument("--selection-rule", choices=SELECTION_RULES, default=DEFAULT_SELECTION_RULE)
    parser.add_argument("--reference", choices=["alip", "fourier"])
    parser.add_argument(
        "--task",
        dest="task_mode",
        choices=["goal", "velocity"],
        help="Fresh runs default to continuous velocity tracking",
    )
    parser.add_argument("--reward-version",
                        choices=REWARD_VERSIONS)
    parser.add_argument("--terrain-config", type=Path, help="Seeded collision terrain JSON")
    parser.add_argument("--training-schedule", type=Path,
                        help="Budget-based scenario curriculum JSON")
    parser.add_argument("--validation-scenarios", type=Path, help="Fixed validation scenario list")
    parser.add_argument("--goal", type=float)
    parser.add_argument("--desired-velocity", type=float, nargs=2, metavar=("VX", "VY"))
    parser.add_argument("--action-repeat", type=int)
    parser.add_argument("--action-limit", type=float)
    parser.add_argument("--action-layout", choices=["hip-knee-v1", "combined-v1"],
                        help="Scheduled hip and knee offsets alone or combined with yaw and speed")
    parser.add_argument("--initial-velocity-noise", type=float)
    if not evaluate:
        parser.add_argument("--pd-config", "--control-config", type=Path)
    if evaluate:
        parser.set_defaults(pd_config=None)
        parser.add_argument("--policy-control-config", "--control-config", type=Path,
                            help="Explicit frozen-evaluation controller override; weights unchanged")
        parser.add_argument("--command-plan", nargs="+", metavar="TIME:SPEED",
                            help="Retarget a scheduled forward command at simulation times (s, m/s)")
        parser.add_argument("--model-variation", nargs="+", metavar="KEY=VALUE",
                            help="Simulated mass_scale, payload_kg or ground friction")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--beta", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument(
        "--critic-warmup-updates",
        type=int,
        default=0,
        help="Off-policy initial critic updates with actor and any target actor fixed",
    )
    parser.add_argument(
        "--noise-sigma", type=float, default=0.003, help="DDPG/TD3 exploration in saved task action units"
    )
    parser.add_argument(
        "--actor-logit-penalty",
        type=float,
        default=0.001,
        help="Off-policy actor penalty on pre-tanh values beyond +/-2; 0 disables",
    )
    parser.add_argument("--sac-temperature", type=float, default=0.01,
                        help="Fixed SAC entropy weight per control decision")
    parser.add_argument("--sac-initial-std", type=float, default=0.03,
                        help="Initial SAC pre-tanh Gaussian standard deviation")
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument(
        "--target-noise",
        type=float,
        default=0.2,
        help="TD3 smoothing std as a fraction of action limit",
    )
    parser.add_argument(
        "--noise-clip",
        type=float,
        default=0.5,
        help="TD3 smoothing bound as a fraction of action limit",
    )
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--ppo-update-version", choices=("ppo-v1", "ppo-robust-v2"),
                        default="ppo-v1")
    parser.add_argument("--ppo-action-transform", choices=("tanh", "clip", "bounded-mean-v1"),
                        help="Gaussian action transform; saved with PPO weights")
    parser.add_argument(
        "--ppo-value-updates",
        choices=("joint", "independent"),
        help="Independent value updates continue after the PPO policy reaches its KL limit",
    )
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.01)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument(
        "--initial-std",
        type=float,
        default=0.15,
        help="PPO latent Gaussian std; an explicit fine-tuning value resets only its moments",
    )
    parser.add_argument(
        "--initial-action-std", type=float, nargs="+",
        help="Fresh PPO training: one latent Gaussian std per action, replacing --initial-std",
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument(
        "--zero-action",
        action="store_true",
        help="Evaluate the saved reference without a learned residual",
    )
    parser.add_argument(
        "--zero-noise-sigma",
        type=float,
        default=0.0,
        help="Add diagnostic exploration to --zero-action (radians)",
    )
    parser.add_argument("--gui", action="store_true")
    parser.add_argument(
        "--stochastic-policy", action="store_true", help="Evaluate PPO with frozen sampled actions"
    )
    return parser


def _resolve_schedule(parser, args, supplied, evaluate):
    """Validate launch options and recover the original schedule on resume."""
    if args.finetune_from and (evaluate or args.resume or args.checkpoint or args.initialize_from):
        parser.error("PPO fine-tuning starts a new stage; choose only one checkpoint input")
    if args.finetune_from:
        allowed = {
            "--finetune-from", "--output", "--algorithm", "--seed", "--total-steps", "--episodes",
            "--max-steps", "--desired-velocity", "--initial-velocity-noise", "--training-schedule",
            "--validation-scenarios", "--validation-every", "--validation-seeds",
            "--validation-episodes", "--validation-max-steps", "--selection-rule", "--save-every",
            "--stop-after-episodes", "--alpha", "--beta", "--gui",
            "--gae-lambda", "--ppo-action-transform",
            "--reward-version",
            "--pd-config", "--control-config", "--initial-std", "--parallel-envs",
        }
        if {x for x in supplied if x.startswith("--")} - allowed:
            parser.error("PPO fine-tuning inherits the task; unsupported algorithm/task override")
        if not 0 <= args.gae_lambda <= 1:
            parser.error("PPO GAE lambda must be in [0, 1]")
    if args.initialize_from and (evaluate or args.resume or args.checkpoint):
        parser.error("Actor initialization starts fresh training; it is not evaluation or resume")
    schedule = json.loads(args.training_schedule.read_text()) if args.training_schedule else []
    validation_scenarios = (
        json.loads(args.validation_scenarios.read_text()) if args.validation_scenarios else None
    )
    resume_context = None
    if args.resume:
        allowed = {"--resume", "--output", "--gui", "--stop-after-episodes"}
        extra = {x for x in supplied if x.startswith("--")} - allowed
        if evaluate or extra:
            parser.error(
                "Resume inherits the saved budget/settings; only output, GUI and stop may change"
            )
        snapshot = torch.load(args.resume, map_location="cpu", weights_only=True)
        training_state = snapshot.get("training_state", {})
        if training_state.get("format") != TRAINING_FORMAT:
            parser.error("Checkpoint has no episode-boundary training state")
        resume_context = training_state["context"]
        args.selection_rule = resume_context["settings"].get(
            "selection_rule", LEGACY_SELECTION_RULE
        )
        for key, value in resume_context["settings"].items():
            setattr(args, key, value)
        schedule = resume_context.get("training_schedule", [])
        validation_scenarios = resume_context.get("validation_scenarios")
        finished = (
            resume_context["total_decisions"] >= args.total_steps
            if args.total_steps
            else len(resume_context["records"]) >= args.episodes
        )
        if finished:
            parser.error("The saved training budget is already complete")
    if args.selection_rule not in SELECTION_RULES:
        parser.error(f"Unknown saved selection rule: {args.selection_rule}")
    blocks = isinstance(schedule, dict)
    independent = blocks and schedule.get("mode") in ("independent", "retention")
    if blocks:
        if evaluate or args.total_steps or args.gui or args.parallel_envs:
            parser.error("Episode blocks require serial headless training without --total-steps")
        if independent:
            if (args.algorithm not in ("ddpg", "td3", "sac") or args.initialize_from
                    or args.finetune_from or "transfer_repeats" in schedule):
                parser.error("Independent blocks require a fresh off-policy learner or its resume")
        try:
            args.episodes = resolve_blocks(schedule, args.algorithm, bool(resume_context))
        except ValueError as exc:
            parser.error(str(exc))
    elif schedule:
        validate_schedule(schedule)
        if evaluate or not args.total_steps:
            parser.error("A curriculum requires fresh training with a control-decision budget")
        if args.gui:
            parser.error("Curriculum training is headless; evaluate saved policies with --gui")
    if validation_scenarios and not args.validation_every:
        parser.error("Validation scenarios require periodic validation")
    if args.validation_max_steps is not None and (
        args.validation_max_steps <= 0 or not args.validation_every or evaluate
    ):
        parser.error("A positive validation horizon requires periodic training validation")
    if args.validation_every < 0 or args.validation_episodes < 1:
        parser.error("Validation interval must be nonnegative and episode count positive")
    if args.validation_every and (
        evaluate
        or args.seed in args.validation_seeds
        or min(args.validation_seeds) < 0
        or len(set(args.validation_seeds)) != len(args.validation_seeds)
    ):
        parser.error("Training validation requires unique nonnegative seeds separate from training")
    if args.stop_after_episodes is not None and (
        evaluate
        or args.stop_after_episodes <= len(resume_context["records"] if resume_context else [])
    ):
        parser.error("Stop count must exceed completed training episodes")
    if min(args.episodes, args.batch_size, args.save_every) <= 0:
        parser.error("Positive episode, batch and checkpoint counts required")
    if args.total_steps is not None and (evaluate or args.total_steps <= 0):
        parser.error("Total steps must be positive and are supported only for training")
    if args.output.exists():
        parser.error("Output directory exists; use a new path")
    if evaluate and not args.checkpoint and not args.zero_action:
        parser.error("Evaluation requires a checkpoint or --zero-action")
    if not evaluate and (args.checkpoint or args.zero_action or args.zero_noise_sigma):
        parser.error("Train a fresh policy; checkpoint and zero-action options are for evaluation")
    if args.zero_noise_sigma and not args.zero_action:
        parser.error("Diagnostic zero-noise requires --zero-action")
    if args.stochastic_policy and (not evaluate or args.zero_action):
        parser.error("Stochastic policy evaluation requires a PPO checkpoint")
    if (
        not 0 < args.gamma < 1
        or not 0 < args.tau <= 1
        or args.beta <= 0
        or (args.alpha is not None and args.alpha <= 0)
    ):
        parser.error("Invalid learning rates, discount or target update rate")
    if (
        min(
            args.warmup_steps,
            args.critic_warmup_updates,
            args.noise_sigma,
            args.zero_noise_sigma,
            args.actor_logit_penalty,
        )
        < 0
    ):
        parser.error("Warmup, exploration and regularization must be nonnegative")
    return schedule, validation_scenarios, resume_context


def _agent_config(args, task, env, algorithm, schedule, independent, retention):
    """Build a fresh algorithm configuration from the resolved task."""
    agent_config = dict(
        alpha=args.alpha or (3e-4 if algorithm == "ppo" else 1e-4),
        beta=args.beta,
        gamma=args.gamma,
        input_dims=env.observation_dim,
        fc_dims=[128, 64],
        n_actions=env.action_dim,
        batch_size=args.batch_size,
        action_limit=env.action_limit,
    )
    if env.speed_task and not env.hip_knee:
        agent_config["feature_skip"] = yaw_connection(
            task.get("action_layout"), env.symmetric_speed
        )
    if algorithm == "ppo":
        agent_config.update(
            rollout_steps=args.rollout_steps,
            epochs=args.epochs,
            gae_lambda=args.gae_lambda,
            clip_ratio=args.clip_ratio,
            target_kl=args.target_kl,
            entropy_coef=args.entropy_coef,
            initial_std=args.initial_action_std or args.initial_std,
            value_updates=args.ppo_value_updates or (
                "independent" if args.ppo_update_version == "ppo-robust-v2" else "joint"
            ),
            update_version=args.ppo_update_version,
            action_transform=args.ppo_action_transform or "tanh",
        )
    else:
        agent_config.update(
            tau=args.tau, max_size=50000, actor_logit_penalty=args.actor_logit_penalty
        )
        if algorithm == "sac":
            agent_config.update(temperature=args.sac_temperature,
                                initial_std=args.sac_initial_std)
        if algorithm == "td3":
            agent_config.update(
                policy_delay=args.policy_delay,
                target_noise=args.target_noise,
                noise_clip=args.noise_clip,
            )
        if independent:
            agent_config.update(actor_backbone="tanh-mlp", action_transform="tanh")
            if "actor_action_cost" in schedule:
                agent_config["actor_action_cost"] = schedule["actor_action_cost"]
        if retention:
            block = schedule["blocks"][0]
            cap = sum(task["max_steps"] if s == "push" else block["max_steps"]
                      for s in block["scenes"])
            agent_config["max_size"] = cap * block["repeat"]
        if args.initialize_from:
            initial = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
            source_config = initial.get("config", {})
            if (
                initial.get("format") == ALGORITHMS[algorithm].checkpoint_format
                and source_config.get("actor_backbone") == "tanh-mlp"
                and source_config.get("task", {}).get("reward_version") == "speed-yaw-v1"
            ):
                transform = source_config.get("action_transform", "tanh")
                agent_config.update(
                    actor_backbone="tanh-mlp",
                    action_transform=transform,
                    feature_skip=(agent_config["feature_skip"] if env.combined
                                  else source_config.get("feature_skip")),
                )
    return agent_config


def _initialize_agent(args, algorithm, agent, task, env, schedule, supplied,
                      independent, retention, resume_context):
    """Load or initialize policy parameters before restoring optimizer state."""
    initialization = resume_context.get("initialization") if resume_context else None
    if retention:
        parent = checkpoint_path(schedule["parents"][algorithm])
        identity = file_identity(parent)
        if resume_context:
            prior = initialization["source"]
            if checkpoint_path(prior["path"]) != parent:
                raise ValueError("Parent changed after the saved block")
        kind = initialize_speed_actor(parent, agent, task, retain=True)
        initialization = dict(kind=kind, source=identity)
        sampler = Retention(agent.actor, agent.memory.capacity, schedule, agent.batch_size)
        agent.memory.retention = sampler
    elif independent and not resume_context:
        initialize_independent_actor(agent)
    if args.initialize_from:
        initialize = initialize_speed_actor if env.speed_task else initialize_terrain_actor
        transfer_contract = initialize(args.initialize_from, agent, task)
        initialization = dict(
            kind=transfer_contract, source=file_identity(args.initialize_from)
        )
    if args.checkpoint:
        agent.load_checkpoint(args.checkpoint)
    if args.finetune_from:
        agent.load_checkpoint(args.finetune_from)
        rate_overrides = {}
        for index, key in enumerate(("alpha", "beta")):
            if "--" + key in supplied:
                rate_overrides[key] = getattr(args, key)
                agent.config[key] = getattr(args, key)
                agent.optimizer.param_groups[index]["lr"] = getattr(args, key)
        sampling_overrides = {}
        if "--initial-std" in supplied:
            if not np.isfinite(args.initial_std) or args.initial_std <= 0:
                raise ValueError("Positive finite PPO initial standard deviation required")
            previous_std = agent.actor.log_std.detach().exp().cpu().tolist()
            with torch.no_grad():
                agent.actor.log_std.fill_(np.log(args.initial_std))
            agent.optimizer.state.pop(agent.actor.log_std, None)
            agent.config["initial_std"] = args.initial_std
            sampling_overrides["standard_deviation"] = dict(
                previous=previous_std, new=args.initial_std, optimizer_moments_reset=True
            )
        if args.ppo_action_transform:
            agent.actor.action_transform = args.ppo_action_transform
            if args.ppo_action_transform == "tanh":
                agent.config.pop("action_transform", None)
            else:
                agent.config["action_transform"] = args.ppo_action_transform
            sampling_overrides["action_transform"] = args.ppo_action_transform
        if "--gae-lambda" in supplied:
            agent.gae_lambda = agent.config["gae_lambda"] = args.gae_lambda
            sampling_overrides["gae_lambda"] = args.gae_lambda
        initialization = dict(
            kind="ppo-actor-critic-optimizer-new-stage",
            source=file_identity(args.finetune_from),
            inherited_learn_steps=agent.learn_steps,
            learning_rate_overrides=rate_overrides,
            sampling_overrides=sampling_overrides,
        )
    return initialization


def _write_settings(run: Trainer, overrides: dict, previous_task: dict, resume_context):
    """Record requested settings, the effective controller and input identities."""
    args, agent, env = run.args, run.agent, run.env
    algorithm, task, evaluate = run.algorithm, run.task, run.evaluate
    schedule, initialization = run.schedule, run.initialization
    source = args.resume or args.checkpoint or args.finetune_from
    args.output.mkdir(parents=True)
    config = dict(
        algorithm=algorithm.upper(),
        agent=agent.config,
        task=task,
        control_dt=env.control_dt,
        discount_time_constant_seconds=-env.control_dt / math.log(agent.gamma),
        max_episode_seconds=env.max_steps * env.control_dt,
        warmup_steps=args.warmup_steps if algorithm != "ppo" else 0,
        critic_warmup_updates=args.critic_warmup_updates,
        exploration_sigma_initial=args.noise_sigma if algorithm in ("ddpg", "td3") else None,
        exploration_sigma_min=args.noise_sigma * 0.5 if algorithm in ("ddpg", "td3") else None,
        started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        seed=args.seed,
        evaluation=evaluate,
        zero_action=args.zero_action,
        zero_noise_sigma=args.zero_noise_sigma,
        checkpoint_input=str(args.checkpoint) if args.checkpoint else None,
        evaluation_overrides=overrides,
        resume_supported=not evaluate and not args.parallel_envs,
        parallel_envs=args.parallel_envs,
        resume_input=str(args.resume) if args.resume else None,
        stop_after_episodes=args.stop_after_episodes,
        validation_every=args.validation_every,
        validation_seeds=args.validation_seeds if args.validation_every else [],
        validation_episodes=args.validation_episodes if args.validation_every else 0,
        selection_rule=args.selection_rule if args.validation_every else None,
        detailed_loss_log_start_step=resume_context["total_decisions"] if resume_context else 0,
        total_steps=args.total_steps,
        stochastic_policy=args.stochastic_policy,
        training_schedule=schedule,
        validation_scenarios=run.validation_scenarios,
        initialization=initialization,
        warmup_sampling=(None if evaluate or algorithm == "ppo" else
                         ("initialized-stochastic-policy" if algorithm == "sac" else
                          "initialized-policy-plus-noise") if initialization or run.independent
                         else "uniform"),
    )
    if args.validation_max_steps is not None:
        config["validation_max_steps"] = args.validation_max_steps
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if getattr(args, "policy_control_config", None):
        controller_source = str(args.policy_control_config)
    elif source and not args.pd_config:
        controller_source = ("checkpoint" if previous_task.get("control_config")
                             else "configs/walking_pd.json")
    else:
        controller_source = str(args.pd_config or "configs/walking_pd.json")
    effective = dict(
        **env.effective_configuration(),
        algorithm=algorithm.upper(),
        agent=agent.config,
        critic_warmup_updates=args.critic_warmup_updates,
        sources=dict(
            controller=controller_source,
            task="checkpoint with explicit overrides" if source else "CLI/defaults",
            overrides=overrides,
        ),
    )
    (args.output / "effective_config.json").write_text(json.dumps(effective, indent=2) + "\n")
    inputs = [
        *env.physics.terrain.input_files(args.terrain_config),
        *([args.training_schedule] if args.training_schedule else []),
        *([args.pd_config] if args.pd_config else []),
        *([source] if source else []),
        *([args.initialize_from] if args.initialize_from else []),
        *([checkpoint_path(schedule["parents"][algorithm])]
          if run.retention else []),
        *([args.policy_control_config] if getattr(args, "policy_control_config", None) else []),
        *sorted((MODELS / "digit").glob("*.xml")),
        *sorted((DATA / "initial_states").glob("*.txt")),
        *sorted((ROOT / "src/native").glob("*.so")),
    ]
    (args.output / "provenance.json").write_text(
        json.dumps(capture_provenance(inputs), indent=2) + "\n"
    )


def main(evaluate: bool = False, argv: list[str] | None = None) -> int:
    """Resolve one run and execute its saved task and budget."""
    parser = _argument_parser(evaluate)
    args = parser.parse_args(argv)
    supplied = {x.split("=")[0] for x in (argv if argv is not None else sys.argv[1:])}
    schedule, validation_scenarios, resume_context = _resolve_schedule(
        parser, args, supplied, evaluate
    )
    blocks = isinstance(schedule, dict)
    independent = blocks and schedule.get("mode") in ("independent", "retention")
    retention = blocks and schedule.get("mode") == "retention"
    if retention:
        args.save_every = len(schedule["blocks"][0]["scenes"])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    source = args.resume or args.checkpoint or args.finetune_from
    saved = torch.load(source, map_location="cpu", weights_only=True) if source else None
    algorithm = args.algorithm or "ddpg"
    if saved:
        matches = [
            name for name, cls in ALGORITHMS.items() if saved.get("format") == cls.checkpoint_format
        ]
        if not matches:
            parser.error("Unsupported checkpoint; historical four-state weights are incompatible")
        algorithm = matches[0]
        if args.algorithm and args.algorithm != algorithm:
            parser.error("Selected algorithm differs from checkpoint")
    if args.parallel_envs and (
        args.parallel_envs < 2 or evaluate or algorithm != "ppo" or not args.total_steps
        or args.gui or args.stop_after_episodes
        or any("max_episode_steps" in stage for stage in schedule)
    ):
        parser.error(
            "Parallel environments support headless PPO training with a decision budget "
            "and uncapped curriculum stages"
        )
    if args.initial_action_std and (evaluate or source or algorithm != "ppo"):
        parser.error("Per-action standard deviations require fresh PPO training")
    if args.finetune_from and algorithm != "ppo":
        parser.error("Full-model fine-tuning currently supports PPO only")
    if args.ppo_action_transform and (evaluate or args.resume or algorithm != "ppo"):
        parser.error("Action transform requires fresh PPO training or explicit fine-tuning")
    if args.critic_warmup_updates and (evaluate or algorithm == "ppo"):
        parser.error("Critic warmup is supported only for off-policy training")
    if args.ppo_value_updates and (evaluate or algorithm != "ppo"):
        parser.error("PPO value update mode is supported only for fresh PPO training")
    if args.stochastic_policy and algorithm != "ppo":
        parser.error("Stochastic policy evaluation requires a PPO checkpoint")
    agent_config = dict(saved["config"]) if saved else {}
    previous_task = agent_config.pop("task", {})
    try:
        task, overrides = resolve_task(args, previous_task)
        if getattr(args, "command_plan", None):
            task["command_plan"] = overrides["command_plan"] = command_plan(args.command_plan)
        if getattr(args, "model_variation", None):
            variation = variation_fields(args.model_variation)
            task["model_variation"] = overrides["model_variation"] = variation
        env = policy_env(**task)
    except ValueError as exc:
        parser.error(str(exc))
    if args.initialize_from and algorithm != "ppo" and not env.speed_task:
        parser.error("DDPG/TD3/SAC actor initialization requires a speed task")
    if args.validation_every and env.task_mode != "velocity":
        parser.error("Automatic checkpoint selection currently supports velocity tasks")
    if blocks and not env.combined:
        parser.error("Robustness blocks require combined-v1")
    stages = schedule["flat_schedule"] if blocks else schedule
    for scenario in (validation_scenarios or []) + [
        scenario for stage in stages for scenario in stage["scenarios"]
    ]:
        # Reject incompatible configurations before the run creates outputs or starts learning.
        candidate = policy_env(**scenario_task(task, scenario))
        if (candidate.observation_dim != env.observation_dim
                or candidate.action_dim != env.action_dim):
            parser.error("Scenario changed the policy contract")
    # Save the actual controller inputs so later JSON edits cannot change evaluation.
    # A speed schedule stays as given: its environment derives the gait from the command.
    if "speed_schedule" not in task.get("control_config", {}):
        task["control_config"] = env.control_config
    if env.path_feedback is not None:
        task["path_feedback"] = env.path_feedback
    if env.reference == "fourier":
        task["fourier_config"] = env.config
    if not saved:
        agent_config = _agent_config(args, task, env, algorithm, schedule, independent, retention)
    validate_combined_layout(agent_config, task)
    if agent_config["n_actions"] != env.action_dim:
        parser.error("Checkpoint action contract differs from the selected layout")
    if agent_config["input_dims"] != env.observation_dim:
        parser.error("Checkpoint observation contract differs from the selected reward version")
    cls = ALGORITHMS[algorithm]
    extras = {} if algorithm == "ppo" else dict(noise_sigma=args.noise_sigma)
    agent = cls(**agent_config, device="cpu", **extras)
    initialization = _initialize_agent(
        args, algorithm, agent, task, env, schedule, supplied, independent, retention,
        resume_context,
    )
    if args.finetune_from:
        agent_config = {key: value for key, value in agent.config.items() if key != "task"}
    agent.config["task"] = task
    if args.resume:
        resume_context = restore_training_checkpoint(args.resume, agent, env)
    trainer = Trainer(args, agent, env, algorithm, agent_config, task, schedule,
                      validation_scenarios, initialization, evaluate)
    _write_settings(trainer, overrides, previous_task, resume_context)
    return trainer.run(resume_context)


if __name__ == "__main__":
    raise SystemExit(main())
