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
from evaluate_prana_recovery import Mp4Recorder
from prana_recovery.bowl_env import BowlConfig
from prana_recovery.cpg_bowl_env import CPGBowlRecoveryEnv
from prana_recovery.training_viewer import EvaluationFrameViewer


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
    parser.add_argument("--render", action="store_true", help="Show the Matplotlib evaluation camera view")
    parser.add_argument("--mujoco-viewer", action="store_true", help="Open MuJoCo's native interactive free-camera viewer")
    parser.add_argument("--render-every", type=int, default=1, help="Update the Matplotlib view every N control steps")
    parser.add_argument("--record-videos", action="store_true", help="Save the rendered evaluation frames as MP4 files")
    parser.add_argument("--alternate-view", action="store_true", help="Add an opposite, higher overhead camera view")
    parser.add_argument("--position", action="store_true", help="Print CPG phase and generated motor commands every step")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from stable_baselines3 import PPO
    except ImportError as error:
        raise SystemExit("Install src/prana_recovery/requirements-training.txt first.") from error
    if args.episodes < 1 or args.render_every < 1 or args.max_episode_steps < 1 or args.history_frames < 1:
        raise SystemExit("Episode count, render interval, history frames, and maximum steps must be positive.")
    if args.render and args.mujoco_viewer:
        raise SystemExit("Choose either --render or --mujoco-viewer, not both.")
    environment = CPGBowlRecoveryEnv(
        bowl_config=BowlConfig(depth_m=args.bowl_depth, rim_radius_m=args.bowl_radius, surface_friction=args.surface_friction, spawn_radius_m=0.0),
        max_wheel_linear_speed_m_s=args.max_wheel_speed, max_episode_steps=args.max_episode_steps,
        history_frames=args.history_frames, seed=args.seed,
    )
    policy = PPO.load(args.model, device="cpu")
    expected_state = (59 * args.history_frames,)
    expected_terrain = (2 * args.history_frames, 32, 32)
    if policy.observation_space.spaces["state"].shape != expected_state or policy.observation_space.spaces["terrain"].shape != expected_terrain:
        raise SystemExit("Checkpoint observation shape does not match this CPG bowl configuration/history length.")
    frame_viewer = EvaluationFrameViewer(alternate_view=args.alternate_view) if args.render else None
    viewer_module = None
    if args.mujoco_viewer:
        import mujoco.viewer
        viewer_module = mujoco.viewer
    video_directory = args.model.with_suffix("").parent / "cpg_bowl_evaluation_videos"
    model_stem = args.model.with_suffix("").name
    successes = 0
    returns: list[float] = []
    try:
        for episode in range(args.episodes):
            observation, _ = environment.reset(seed=args.seed + episode)
            primary_recorder = Mp4Recorder(video_directory / f"{model_stem}_episode_{episode:03d}_primary.mp4", fps=20.0) if args.record_videos else None
            alternate_recorder = Mp4Recorder(video_directory / f"{model_stem}_episode_{episode:03d}_opposite_overhead.mp4", fps=20.0) if args.record_videos and args.alternate_view else None
            episode_return = 0.0
            step = 0
            context = viewer_module.launch_passive(environment.model, environment.data) if viewer_module else nullcontext(None)
            try:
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
                        if frame_viewer is not None or primary_recorder is not None:
                            primary = environment.render()
                            alternate = environment.render_camera(distance=4.2, azimuth=315.0, elevation=-62.0) if args.alternate_view else None
                            if primary_recorder is not None:
                                primary_recorder.write(primary)
                            if alternate_recorder is not None:
                                assert alternate is not None
                                alternate_recorder.write(alternate)
                            if frame_viewer is not None and step % args.render_every == 0:
                                frame_viewer.update(primary, alternate_frame=alternate, episode=episode, step=step)
                        if viewer is not None:
                            if not viewer.is_running():
                                raise SystemExit("MuJoCo viewer was closed; stopping evaluation.")
                            viewer.sync()
                            time.sleep(max(0.0, environment.control_dt_s - (time.monotonic() - started_at)))
                        if terminated or truncated:
                            break
            finally:
                if primary_recorder is not None:
                    primary_recorder.close()
                if alternate_recorder is not None:
                    alternate_recorder.close()
            successes += int(info["success"])
            returns.append(episode_return)
            print(f"episode={episode:03d} steps={step} success={info['success']} tipped={info['tipped']} radius={info['bowl_radius_m']:.3f}m return={episode_return:.2f}")
    finally:
        if frame_viewer is not None:
            frame_viewer.close()
        environment.close()
    print(f"success_rate={successes / args.episodes:.1%} mean_return={sum(returns) / len(returns):.2f}")


if __name__ == "__main__":
    main()
