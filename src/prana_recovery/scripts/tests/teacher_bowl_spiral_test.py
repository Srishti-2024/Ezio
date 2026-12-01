#!/usr/bin/env python3
"""Phase-based 4WIS teacher experiment for a bowl wall-ride and spiral escape.

This is deliberately a controller test, not an RL policy. It runs the exact
``BowlRecoveryEnv`` physics used by training and sequences five physical
phases: launch straight up the wall, turn toward the tangent, drive with zero
yaw to build speed, then introduce a small opposite yaw to spiral out.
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

RECOVERY_SCRIPTS = Path(__file__).resolve().parents[1]
SOURCE_ROOT = RECOVERY_SCRIPTS.parents[1]
sys.path.insert(0, str(RECOVERY_SCRIPTS))
sys.path.insert(0, str(SOURCE_ROOT / "prana_mujoco_drive" / "scripts"))
from prana_mujoco_teleop import body_twist_to_wheels
from prana_recovery.bowl_env import BowlConfig, BowlRecoveryEnv


def smoothstep(fraction: float) -> float:
    fraction = float(np.clip(fraction, 0.0, 1.0))
    return fraction * fraction * (3.0 - 2.0 * fraction)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bowl-depth", type=float, default=2.5)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=7.0)
    parser.add_argument("--launch-speed", type=float, default=4.5)
    parser.add_argument("--launch-radius", type=float, default=0.65)
    parser.add_argument("--turn-speed", type=float, default=5.5)
    parser.add_argument("--turn-yaw-rate", type=float, default=-3.0, help="Wall-ride turn sign chooses clockwise/counter-clockwise direction")
    parser.add_argument("--tangent-alignment-deg", type=float, default=20.0, help="Enter zero-yaw ride once heading is this close to tangent")
    parser.add_argument("--turn-timeout", type=float, default=4.0, help="Force the ride phase after this many turn seconds")
    parser.add_argument("--ride-speed", type=float, default=6.0)
    parser.add_argument("--ride-seconds", type=float, default=1.5, help="Zero-yaw forward-drive duration before spiral")
    parser.add_argument("--spiral-yaw-rate", type=float, default=0.40, help="Magnitude of the final yaw rate, opposite to turn sign")
    parser.add_argument("--spiral-ramp-seconds", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=800, help="Headless control-step limit; viewer mode runs until closed")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-viewer", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive = (
        args.bowl_depth, args.bowl_radius, args.surface_friction,
        args.max_wheel_speed, args.launch_speed, args.launch_radius,
        args.turn_speed,
        abs(args.turn_yaw_rate), args.tangent_alignment_deg, args.turn_timeout,
        args.ride_speed, args.ride_seconds, args.spiral_yaw_rate,
        args.spiral_ramp_seconds,
    )
    if min(positive) <= 0.0 or args.steps < 1:
        raise SystemExit("All dimensions, speeds, gains, durations, and step counts must be positive.")
    if args.launch_radius >= args.bowl_radius:
        raise SystemExit("--launch-radius must be inside the bowl rim.")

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
        turn_sign = math.copysign(1.0, args.turn_yaw_rate)
        tangent_tolerance = math.cos(math.radians(args.tangent_alignment_deg))
        phase = "LAUNCH"
        phase_start_s = 0.0
        print(
            f"teacher spiral test: depth={args.bowl_depth:.2f}m radius={args.bowl_radius:.2f}m "
            f"friction={args.surface_friction:.2f} wheel_cap={args.max_wheel_speed:.2f}m/s\n"
            f"launch={args.launch_speed:.2f}m/s to r={args.launch_radius:.2f}m; "
            f"turn={args.turn_speed:.2f}m/s, wz={args.turn_yaw_rate:+.2f}rad/s; "
            f"zero-yaw ride={args.ride_speed:.2f}m/s for {args.ride_seconds:.2f}s; "
            f"spiral wz={-turn_sign * args.spiral_yaw_rate:+.2f}rad/s"
        )
        if not args.no_viewer:
            viewer = mujoco.viewer.launch_passive(environment.model, environment.data)
            viewer.cam.lookat[:] = environment.data.body("prana_mark2_v2").xpos
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -32.0

        step = 0
        while viewer is None or viewer.is_running():
            if viewer is None and step >= args.steps:
                break
            step += 1
            started_at = time.monotonic()
            elapsed_s = (step - 1) * environment.control_dt_s
            body = environment.data.body("prana_mark2_v2")
            position = body.xpos.copy()
            radius = float(np.linalg.norm(position[:2]))
            rotation = body.xmat.reshape(3, 3)
            heading_world = rotation[:2, 0]
            radial_world = position[:2] / radius if radius > 0.03 else heading_world
            if phase == "LAUNCH":
                # Reset occurs at the bowl floor, so the initial body-forward
                # direction defines a radial line. Keep all wheels in the
                # straightforward forward configuration until some height has
                # been gained; do not rotate and crab simultaneously.
                desired_body_velocity = np.array([args.launch_speed, 0.0, 0.0])
                yaw_rate = 0.0
                if radius >= args.launch_radius:
                    phase = "TURN"
                    phase_start_s = elapsed_s
                    print(f"phase TURN at t={elapsed_s:.2f}s radius={radius:.3f}m")
            elif phase == "TURN":
                desired_body_velocity = np.array([args.turn_speed, 0.0, 0.0])
                yaw_rate = args.turn_yaw_rate
                tangent_world = turn_sign * np.array([-radial_world[1], radial_world[0]])
                tangent_alignment = float(np.dot(heading_world, tangent_world))
                if tangent_alignment >= tangent_tolerance or elapsed_s - phase_start_s >= args.turn_timeout:
                    phase = "RIDE"
                    phase_start_s = elapsed_s
                    reason = "tangent aligned" if tangent_alignment >= tangent_tolerance else "turn timeout"
                    print(f"phase RIDE ({reason}) at t={elapsed_s:.2f}s radius={radius:.3f}m")
            elif phase == "RIDE":
                desired_body_velocity = np.array([args.ride_speed, 0.0, 0.0])
                yaw_rate = 0.0
                if elapsed_s - phase_start_s >= args.ride_seconds:
                    phase = "SPIRAL"
                    phase_start_s = elapsed_s
                    print(f"phase SPIRAL at t={elapsed_s:.2f}s radius={radius:.3f}m")
            else:  # SPIRAL
                desired_body_velocity = np.array([args.ride_speed, 0.0, 0.0])
                ramp = smoothstep((elapsed_s - phase_start_s) / args.spiral_ramp_seconds)
                yaw_rate = -turn_sign * args.spiral_yaw_rate * ramp

            steering, wheel_velocity = body_twist_to_wheels(
                desired_body_velocity[0], desired_body_velocity[1], yaw_rate,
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
                    f"speed={environment._planar_speed_m_s():.2f}m/s wz={yaw_rate:+.2f}rad/s "
                    f"roll/pitch={math.degrees(roll):+.1f}/{math.degrees(pitch):+.1f}deg"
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
