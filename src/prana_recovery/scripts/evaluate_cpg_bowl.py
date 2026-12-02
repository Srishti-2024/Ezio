#!/usr/bin/env python3
"""Evaluate a CPG-bowl PPO policy with optional MuJoCo free-camera viewing."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from prana_recovery.bowl_env import BowlConfig
from prana_recovery.cpg_bowl_env import CPGBowlRecoveryEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--bowl-depth", type=float, default=3.0)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=7.0)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--history-frames", type=int, default=4)
    parser.add_argument("--mujoco-viewer", action="store_true")
    parser.add_argument("--position", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from stable_baselines3 import PPO
    except ImportError as error:
        raise SystemExit("Install src/prana_recovery/requirements-training.txt first.") from error
    environment = CPGBowlRecoveryEnv(
        bowl_config=BowlConfig(depth_m=args.bowl_depth, rim_radius_m=args.bowl_radius, surface_friction=args.surface_friction, spawn_radius_m=0.0),
        max_wheel_linear_speed_m_s=args.max_wheel_speed, max_episode_steps=args.max_episode_steps,
        history_frames=args.history_frames, seed=args.seed,
    )
    policy = PPO.load(args.model, device="cpu")
    viewer_module = None
    if args.mujoco_viewer:
        import mujoco.viewer
        viewer_module = mujoco.viewer
    successes = 0
    try:
        for episode in range(args.episodes):
            observation, _ = environment.reset(seed=args.seed + episode)
            episode_return = 0.0
            step = 0
            context = viewer_module.launch_passive(environment.model, environment.data) if viewer_module else nullcontext(None)
            with context as viewer:
                while True:
                    started_at = time.monotonic()
                    action, _ = policy.predict(observation, deterministic=True)
                    observation, reward, terminated, truncated, info = environment.step(action)
                    episode_return += reward
                    step += 1
                    if args.position:
                        print(
                            f"live ep={episode:03d} step={step:03d} radius={info['bowl_radius_m']:.3f}m "
                            f"freq={info['cpg_frequency_hz']:.2f}Hz phases={np.round(info['cpg_phases_rad'], 2).tolist()} "
                            f"motor={np.round(info['cpg_motor_action'], 2).tolist()}"
                        )
                    if viewer is not None:
                        if not viewer.is_running():
                            raise SystemExit("MuJoCo viewer was closed; stopping evaluation.")
                        viewer.sync()
                        time.sleep(max(0.0, environment.control_dt_s - (time.monotonic() - started_at)))
                    if terminated or truncated:
                        break
            successes += int(info["success"])
            print(f"episode={episode:03d} steps={step} success={info['success']} tipped={info['tipped']} radius={info['bowl_radius_m']:.3f}m return={episode_return:.2f}")
    finally:
        environment.close()
    print(f"success_rate={successes / args.episodes:.1%}")


if __name__ == "__main__":
    main()
