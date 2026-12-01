#!/usr/bin/env python3
"""Record the original bowl phase teacher as a DeepMimic reference ``.npz``."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from prana_recovery.bowl_env import BowlConfig, BowlRecoveryEnv
from prana_recovery.teacher_reference import BowlPhaseTeacher, BowlReference, TeacherConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/bowl_teacher/reference.npz"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--bowl-depth", type=float, default=2.5)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=7.0)
    parser.add_argument("--launch-speed", type=float, default=4.5)
    parser.add_argument("--launch-radius", type=float, default=0.65)
    parser.add_argument("--turn-speed", type=float, default=5.5)
    parser.add_argument("--turn-yaw-rate", type=float, default=-3.0)
    parser.add_argument("--tangent-alignment-deg", type=float, default=20.0)
    parser.add_argument("--turn-timeout", type=float, default=4.0)
    parser.add_argument("--ride-speed", type=float, default=6.0)
    parser.add_argument("--ride-seconds", type=float, default=1.5)
    parser.add_argument("--spiral-yaw-rate", type=float, default=0.40)
    parser.add_argument("--spiral-ramp-seconds", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.steps, args.bowl_depth, args.bowl_radius, args.surface_friction, args.max_wheel_speed) <= 0:
        raise SystemExit("Steps, bowl dimensions, friction, and wheel speed must be positive.")
    bowl = BowlConfig(depth_m=args.bowl_depth, rim_radius_m=args.bowl_radius, surface_friction=args.surface_friction, spawn_radius_m=0.0)
    environment = BowlRecoveryEnv(bowl_config=bowl, max_wheel_linear_speed_m_s=args.max_wheel_speed, max_episode_steps=args.steps, seed=args.seed)
    teacher_config = TeacherConfig(
        launch_speed_m_s=args.launch_speed, launch_radius_m=args.launch_radius,
        turn_speed_m_s=args.turn_speed, turn_yaw_rate_rad_s=args.turn_yaw_rate,
        tangent_alignment_deg=args.tangent_alignment_deg, turn_timeout_s=args.turn_timeout,
        ride_speed_m_s=args.ride_speed, ride_seconds=args.ride_seconds,
        spiral_yaw_rate_rad_s=args.spiral_yaw_rate, spiral_ramp_seconds=args.spiral_ramp_seconds,
    )
    try:
        environment.reset(seed=args.seed)
        teacher = BowlPhaseTeacher(teacher_config, environment.control_dt_s, args.max_wheel_speed)
        qpos = [environment.data.qpos.copy()]
        qvel = [environment.data.qvel.copy()]
        act = [environment.data.act.copy()]
        ctrl = [environment.data.ctrl.copy()]
        actions: list[np.ndarray] = []
        phases: list[int] = []
        terminal_info = None
        for step in range(args.steps):
            action = teacher.action(environment, step * environment.control_dt_s)
            phases.append(teacher.phase_index)
            actions.append(action)
            _, _, terminated, truncated, terminal_info = environment.step(action)
            qpos.append(environment.data.qpos.copy())
            qvel.append(environment.data.qvel.copy())
            act.append(environment.data.act.copy())
            ctrl.append(environment.data.ctrl.copy())
            if terminated or truncated:
                break
        reference = BowlReference(
            qpos=np.asarray(qpos), qvel=np.asarray(qvel), act=np.asarray(act), ctrl=np.asarray(ctrl),
            actions=np.asarray(actions), phase_indices=np.asarray(phases, dtype=np.int16),
            bowl_depth_m=args.bowl_depth, bowl_radius_m=args.bowl_radius,
            surface_friction=args.surface_friction, max_wheel_speed_m_s=args.max_wheel_speed,
            control_dt_s=environment.control_dt_s,
        )
        reference.save(args.output)
        assert terminal_info is not None
        print(
            f"saved {reference.action_count} reference actions to {args.output}; "
            f"success={terminal_info['success']} tipped={terminal_info['tipped']} "
            f"final_radius={terminal_info['bowl_radius_m']:.3f}m"
        )
    finally:
        environment.close()


if __name__ == "__main__":
    main()
