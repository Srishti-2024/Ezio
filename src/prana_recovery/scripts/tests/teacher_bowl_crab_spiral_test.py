#!/usr/bin/env python3
"""Deliberate 4WIS crab-launch teacher for the deep parabolic bowl.

Unlike the original teacher's straight uphill launch, this controller uses the
four independently steered wheels to move tangentially in the bowl's world
frame while keeping the chassis yaw rate at zero.  It first moves only a
short distance from the flat centre, builds tangential support there, then
adds an outward component gradually.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parents[1] / "prana_mujoco_drive" / "scripts"))
from prana_mujoco_teleop import body_twist_to_wheels
from prana_recovery.bowl_env import BowlConfig, BowlRecoveryEnv


def smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bowl-depth", type=float, default=3.0)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=7.0)
    parser.add_argument("--entry-radius", type=float, default=0.12, help="Short radial distance before starting tangential crab motion")
    parser.add_argument("--entry-speed", type=float, default=0.8)
    parser.add_argument("--tangent-speed", type=float, default=3.5)
    parser.add_argument("--ride-seconds", type=float, default=2.0)
    parser.add_argument("--outward-speed", type=float, default=1.2)
    parser.add_argument("--spiral-ramp-seconds", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-viewer", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive = (args.bowl_depth, args.bowl_radius, args.surface_friction, args.max_wheel_speed, args.entry_radius, args.entry_speed, args.tangent_speed, args.ride_seconds, args.outward_speed, args.spiral_ramp_seconds)
    if min(positive) <= 0.0 or args.steps < 1:
        raise SystemExit("All dimensions, speeds, and durations must be positive.")
    if args.entry_radius >= args.bowl_radius:
        raise SystemExit("--entry-radius must be inside the bowl.")

    environment = BowlRecoveryEnv(
        bowl_config=BowlConfig(depth_m=args.bowl_depth, rim_radius_m=args.bowl_radius, surface_friction=args.surface_friction, spawn_radius_m=0.0),
        max_wheel_linear_speed_m_s=args.max_wheel_speed,
        seed=args.seed,
    )
    viewer = None
    try:
        environment.reset(seed=args.seed)
        phase = "ENTRY"
        phase_started_s = 0.0
        print(
            f"crab-spiral teacher: depth={args.bowl_depth:.2f}m radius={args.bowl_radius:.2f}m "
            f"entry={args.entry_speed:.2f}m/s to {args.entry_radius:.2f}m; "
            f"tangent={args.tangent_speed:.2f}m/s for {args.ride_seconds:.2f}s; outward={args.outward_speed:.2f}m/s"
        )
        if not args.no_viewer:
            viewer = mujoco.viewer.launch_passive(environment.model, environment.data)
            viewer.cam.lookat[:] = environment.data.body("prana_mark2_v2").xpos
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -32.0

        for step in range(1, args.steps + 1):
            if viewer is not None and not viewer.is_running():
                break
            started_at = time.monotonic()
            elapsed_s = (step - 1) * environment.control_dt_s
            body = environment.data.body("prana_mark2_v2")
            position = body.xpos.copy()
            radius = float(np.linalg.norm(position[:2]))
            rotation = body.xmat.reshape(3, 3)
            radial = position[:2] / radius if radius > 0.03 else rotation[:2, 0]
            tangent = np.array([-radial[1], radial[0]])

            if phase == "ENTRY":
                desired_world_velocity = np.array([args.entry_speed * radial[0], args.entry_speed * radial[1], 0.0])
                if radius >= args.entry_radius:
                    phase = "RIDE"
                    phase_started_s = elapsed_s
                    print(f"phase RIDE at t={elapsed_s:.2f}s radius={radius:.3f}m")
            elif phase == "RIDE":
                desired_world_velocity = np.array([args.tangent_speed * tangent[0], args.tangent_speed * tangent[1], 0.0])
                if elapsed_s - phase_started_s >= args.ride_seconds:
                    phase = "SPIRAL"
                    phase_started_s = elapsed_s
                    print(f"phase SPIRAL at t={elapsed_s:.2f}s radius={radius:.3f}m")
            else:
                ramp = smoothstep((elapsed_s - phase_started_s) / args.spiral_ramp_seconds)
                desired_world_velocity = np.array([
                    args.tangent_speed * tangent[0] + ramp * args.outward_speed * radial[0],
                    args.tangent_speed * tangent[1] + ramp * args.outward_speed * radial[1],
                    0.0,
                ])

            desired_body_velocity = rotation.T @ desired_world_velocity
            steering, wheel_velocity = body_twist_to_wheels(
                desired_body_velocity[0], desired_body_velocity[1], 0.0,
                max_wheel_linear_speed_m_s=args.max_wheel_speed,
            )
            for actuator_id, target in zip(environment._steering_ids, steering, strict=True):
                environment.data.ctrl[actuator_id] = target
            for actuator_id, target in zip(environment._drive_ids, wheel_velocity, strict=True):
                environment.data.ctrl[actuator_id] = target
            for _ in range(environment._substeps):
                mujoco.mj_step(environment.model, environment.data)

            if step == 1 or step % 10 == 0:
                roll, pitch = environment._roll_pitch()
                print(
                    f"step={step:03d} t={step * environment.control_dt_s:5.2f}s phase={phase:6s} "
                    f"radius={environment._escape_distance():.3f}m height={environment.bowl.height_at(*position[:2]):.3f}m "
                    f"speed={environment._planar_speed_m_s():.2f}m/s roll/pitch={math.degrees(roll):+.1f}/{math.degrees(pitch):+.1f}deg"
                )
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0.0, environment.control_dt_s - (time.monotonic() - started_at)))
    finally:
        if viewer is not None:
            viewer.close()
        environment.close()


if __name__ == "__main__":
    main()
