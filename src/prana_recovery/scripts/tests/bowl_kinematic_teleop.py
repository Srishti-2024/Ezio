#!/usr/bin/env python3
"""Keyboard 4WIS teleop in the exact bowl-training MuJoCo environment.

This does not use PPO actions.  It converts body twist commands to four wheel
steering angles and wheel speeds using the same kinematics as the normal
Prana MuJoCo teleop script, while loading ``BowlRecoveryEnv`` itself so its
bowl shape, friction, rover XML, and wheel-speed limit match training.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

RECOVERY_SCRIPTS = Path(__file__).resolve().parents[1]
SOURCE_ROOT = RECOVERY_SCRIPTS.parents[1]
DRIVE_SCRIPTS = SOURCE_ROOT / "prana_mujoco_drive" / "scripts"
sys.path.insert(0, str(RECOVERY_SCRIPTS))
sys.path.insert(0, str(DRIVE_SCRIPTS))
from prana_mujoco_teleop import KeyboardTeleop, body_twist_to_wheels
from prana_recovery.bowl_env import BowlConfig, BowlRecoveryEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # Keep these defaults in lockstep with train_bowl_recovery.py.  Pass the
    # same flags that were used for a particular run when reproducing it.
    parser.add_argument("--bowl-depth", type=float, default=1.4)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=6.5)
    parser.add_argument("--spawn-radius", type=float, default=0.25, help="Maximum reset jitter from the bowl centre in metres")
    parser.add_argument("--linear-speed", type=float, default=2.0, help="Keyboard forward/crab speed in m/s")
    parser.add_argument("--yaw-speed", type=float, default=1.5, help="Keyboard yaw rate in rad/s")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.bowl_depth, args.bowl_radius, args.surface_friction, args.max_wheel_speed, args.linear_speed, args.yaw_speed) <= 0.0 or args.spawn_radius < 0.0:
        raise SystemExit("Bowl dimensions, friction, speed limits, and command speeds must be positive.")

    environment = BowlRecoveryEnv(
        bowl_config=BowlConfig(
            depth_m=args.bowl_depth,
            rim_radius_m=args.bowl_radius,
            surface_friction=args.surface_friction,
            spawn_radius_m=args.spawn_radius,
        ),
        max_wheel_linear_speed_m_s=args.max_wheel_speed,
        seed=args.seed,
    )
    keyboard = KeyboardTeleop(args.linear_speed, args.yaw_speed)
    try:
        environment.reset(seed=args.seed)
        print(
            "Bowl kinematic teleop: i/, forward/back, j/l rotate, J/L crab left/right, "
            "u/o/m/. diagonals, k stop, q quit."
        )
        print(
            f"training-equivalent world: depth={args.bowl_depth:.2f} radius={args.bowl_radius:.2f} "
            f"friction={args.surface_friction:.2f} max_wheel_speed={args.max_wheel_speed:.2f} m/s "
            f"spawn_radius={args.spawn_radius:.2f} m"
        )
        keyboard.start()
        with mujoco.viewer.launch_passive(environment.model, environment.data) as viewer:
            viewer.cam.lookat[:] = environment.data.body("prana_mark2_v2").xpos
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -32.0
            control_step = 0
            while viewer.is_running() and not keyboard.should_quit:
                started_at = time.monotonic()
                twist = keyboard.twist()
                steering, wheel_velocity = body_twist_to_wheels(
                    *twist,
                    max_wheel_linear_speed_m_s=args.max_wheel_speed,
                )
                for actuator_id, target in zip(environment._steering_ids, steering, strict=True):
                    environment.data.ctrl[actuator_id] = target
                for actuator_id, target in zip(environment._drive_ids, wheel_velocity, strict=True):
                    environment.data.ctrl[actuator_id] = target
                for _ in range(environment._substeps):
                    mujoco.mj_step(environment.model, environment.data)
                control_step += 1
                if control_step % 20 == 0:
                    position = environment.data.body("prana_mark2_v2").xpos
                    roll, pitch = environment._roll_pitch()
                    print(
                        f"\r radius={environment._escape_distance():.2f}m height={environment.bowl.height_at(*position[:2]):.2f}m "
                        f"speed={environment._planar_speed_m_s():.2f}m/s "
                        f"roll/pitch={np.degrees(roll):+.1f}/{np.degrees(pitch):+.1f}deg    ",
                        end="",
                        flush=True,
                    )
                viewer.sync()
                time.sleep(max(0.0, environment.control_dt_s - (time.monotonic() - started_at)))
    finally:
        keyboard.close()
        environment.close()
        print()


if __name__ == "__main__":
    main()
