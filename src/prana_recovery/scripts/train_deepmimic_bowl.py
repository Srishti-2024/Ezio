#!/usr/bin/env python3
"""Train PPO with a recorded bowl-teacher reference plus real escape reward."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from prana_recovery.bowl_env import BowlConfig
from prana_recovery.deepmimic_bowl_env import DeepMimicBowlEnv
from prana_recovery.training_viewer import TrainingMosaicCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path, help=".npz made by record_bowl_teacher.py")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs/prana_deepmimic_bowl"))
    parser.add_argument("--bowl-depth", type=float, default=2.5)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=7.0)
    parser.add_argument("--max-episode-steps", type=int, default=400)
    parser.add_argument("--history-frames", type=int, default=4)
    parser.add_argument("--minimum-reference-horizon", type=int, default=40)
    parser.add_argument("--fixed-reference-start", action="store_true", help="Always start at teacher frame zero; default samples reference phases")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-envs", type=int, default=4)
    parser.add_argument("--render-every", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=100_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from prana_recovery.policy import RoverTerrainExtractor
    except ImportError as error:
        raise SystemExit("Install src/prana_recovery/requirements-training.txt first.") from error
    if not args.reference.is_file():
        raise SystemExit(f"Reference does not exist: {args.reference}")
    if min(args.timesteps, args.num_envs, args.max_episode_steps, args.history_frames, args.minimum_reference_horizon, args.checkpoint_every, args.bowl_depth, args.bowl_radius, args.surface_friction, args.max_wheel_speed) < 1:
        raise SystemExit("Timesteps, environment counts, bowl parameters, history, and horizons must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)

    def make_env(worker_seed: int):
        return lambda: DeepMimicBowlEnv(
            args.reference,
            bowl_config=BowlConfig(depth_m=args.bowl_depth, rim_radius_m=args.bowl_radius, surface_friction=args.surface_friction, spawn_radius_m=0.0),
            max_wheel_linear_speed_m_s=args.max_wheel_speed,
            max_episode_steps=args.max_episode_steps,
            history_frames=args.history_frames,
            minimum_reference_horizon_steps=args.minimum_reference_horizon,
            random_reference_start=not args.fixed_reference_start,
            seed=worker_seed,
        )

    environment = SubprocVecEnv([make_env(args.seed + worker) for worker in range(args.num_envs)])
    callbacks = [CheckpointCallback(save_freq=max(1, args.checkpoint_every // args.num_envs), save_path=str(args.output / "checkpoints"), name_prefix="ppo_prana_deepmimic_bowl")]
    if args.render:
        callbacks.append(TrainingMosaicCallback(every_steps=args.render_every, worker_count=min(args.render_envs, args.num_envs)))
    try:
        model = PPO(
            "MultiInputPolicy", environment, verbose=1, seed=args.seed, device=args.device,
            tensorboard_log=str(args.output / "tensorboard"), n_steps=1024, batch_size=256,
            learning_rate=1e-4, n_epochs=5, target_kl=0.04, ent_coef=0.002,
            policy_kwargs={"features_extractor_class": RoverTerrainExtractor, "log_std_init": -0.7},
        )
        model.learn(total_timesteps=args.timesteps, progress_bar=True, callback=callbacks)
        model.save(args.output / "ppo_prana_deepmimic_bowl")
    except KeyboardInterrupt:
        model.save(args.output / "ppo_prana_deepmimic_bowl_interrupted")
        print("Interrupted: saved ppo_prana_deepmimic_bowl_interrupted.")
    finally:
        environment.close()


if __name__ == "__main__":
    main()
