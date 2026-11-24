#!/usr/bin/env python3
"""Test fixed-90-degree crab-wheel pendulum pumping in the exact bowl world.

All four wheels are steered to +90 degrees once and remain there. The rover
therefore moves only sideways relative to its chassis. At each side-to-side
turning point the common wheel velocity reverses, so it is driven downhill
after a peak and uphill after passing through the bowl floor.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

RECOVERY_SCRIPTS = Path(__file__).resolve().parents[1]
SOURCE_ROOT = RECOVERY_SCRIPTS.parents[1]
sys.path.insert(0, str(RECOVERY_SCRIPTS))
sys.path.insert(0, str(SOURCE_ROOT / "prana_mujoco_drive" / "scripts"))
from prana_recovery.bowl_env import BowlConfig, BowlRecoveryEnv
from prana_recovery.env import WHEEL_RADIUS_M


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bowl-depth", type=float, default=2.0)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=7.0)
    parser.add_argument("--positive-side-speed", type=float, default=5.0, help="Sideways speed with +90-degree wheels, in m/s")
    parser.add_argument("--negative-side-speed", type=float, default=3.0, help="Sideways speed after reversing at the opposite peak, in m/s")
    parser.add_argument("--turning-speed", type=float, default=0.08, help="Sideways-velocity hysteresis for reversing, in m/s")
    parser.add_argument("--steps", type=int, default=800, help="Headless control-step limit")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-viewer", action="store_true", help="Run headless instead of opening MuJoCo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.bowl_depth, args.bowl_radius, args.surface_friction, args.max_wheel_speed, args.positive_side_speed, args.negative_side_speed, args.turning_speed) <= 0.0 or args.steps < 1:
        raise SystemExit("Bowl dimensions, speeds, wheel cap, and steps must be positive.")
    if max(args.positive_side_speed, args.negative_side_speed) > args.max_wheel_speed:
        raise SystemExit("Sideways speed cannot exceed --max-wheel-speed.")

    environment = BowlRecoveryEnv(
        bowl_config=BowlConfig(
            depth_m=args.bowl_depth,
            rim_radius_m=args.bowl_radius,
            surface_friction=args.surface_friction,
            spawn_radius_m=0.0,
        ),
        max_wheel_linear_speed_m_s=args.max_wheel_speed,
        seed=args.seed,
    )
    viewer = None
    try:
        environment.reset(seed=args.seed)
        body = environment.data.body("prana_mark2_v2")
        previous_xy = body.xpos[:2].copy()
        # Keep this world direction fixed for the entire experiment. It is
        # the initial *left* side of the rover; the fixed +90-degree wheel
        # targets then make the rover sweep back and forth along this line.
        sweep_axis_world = body.xmat.reshape(3, 3)[:2, 1].copy()
        drive_positive = True
        steering = np.full(4, np.pi / 2.0, dtype=np.float64)
        print(
            f"fixed-crab pump test: steering=+90deg positive_speed={args.positive_side_speed:.2f}m/s "
            f"negative_speed={args.negative_side_speed:.2f}m/s turning_hysteresis={args.turning_speed:.2f}m/s depth={args.bowl_depth:.2f}m "
            f"radius={args.bowl_radius:.2f}m friction={args.surface_friction:.2f} wheel_cap={args.max_wheel_speed:.2f}m/s"
        )
        if not args.no_viewer:
            viewer = mujoco.viewer.launch_passive(environment.model, environment.data)
            viewer.cam.lookat[:] = body.xpos
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -32.0

        step = 0
        while viewer is None or viewer.is_running():
            if viewer is None and step >= args.steps:
                break
            step += 1
            started_at = time.monotonic()
            position = body.xpos.copy()
            measured_velocity_xy = (position[:2] - previous_xy) / environment.control_dt_s
            sideways_velocity = float(np.dot(measured_velocity_xy, sweep_axis_world))
            previous_xy = position[:2].copy()

            # Keep applying force in the current sweep direction. Once the
            # rover has genuinely reversed after a peak, flip the drive sign
            # too. Steering never changes after the fixed +90-degree target.
            if drive_positive and sideways_velocity < -args.turning_speed:
                drive_positive = False
            elif not drive_positive and sideways_velocity > args.turning_speed:
                drive_positive = True
            commanded_speed = args.positive_side_speed if drive_positive else -args.negative_side_speed
            wheel_velocity = np.full(4, commanded_speed / WHEEL_RADIUS_M, dtype=np.float64)
            for actuator_id, target in zip(environment._steering_ids, steering, strict=True):
                environment.data.ctrl[actuator_id] = target
            for actuator_id, target in zip(environment._drive_ids, wheel_velocity, strict=True):
                environment.data.ctrl[actuator_id] = target
            for _ in range(environment._substeps):
                mujoco.mj_step(environment.model, environment.data)

            if step == 1 or step % 10 == 0:
                roll, pitch = environment._roll_pitch()
                print(
                    f"step={step:03d} t={step * environment.control_dt_s:5.2f}s "
                    f"phase={'+SIDE' if drive_positive else '-SIDE'} sideways_v={sideways_velocity:+.2f}m/s "
                    f"radius={environment._escape_distance():.3f}m height={environment.bowl.height_at(*position[:2]):.3f}m "
                    f"roll/pitch={np.degrees(roll):+.1f}/{np.degrees(pitch):+.1f}deg"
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
