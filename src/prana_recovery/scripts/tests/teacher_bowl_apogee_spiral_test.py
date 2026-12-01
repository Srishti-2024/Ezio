#!/usr/bin/env python3
"""Apogee-triggered teacher experiment for a wall-ride and spiral escape.

Unlike ``teacher_bowl_spiral_test.py``, this controller leaves straight launch
only after the rover has genuinely reached a local vertical apex. It then
performs a short turn, drives with zero yaw until it has sustained the
analytically required wall-support speed, and finally ramps a small opposite
yaw to attempt an outward spiral.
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
    parser.add_argument("--launch-speed", type=float, default=5.0)
    parser.add_argument("--min-launch-seconds", type=float, default=0.30)
    parser.add_argument("--apogee-upward-speed", type=float, default=0.10, help="Must first exceed this upward z velocity in m/s")
    parser.add_argument("--apogee-vertical-speed", type=float, default=0.05, help="Switch after vz falls below this value in m/s")
    parser.add_argument("--apogee-downward-accel", type=float, default=0.20, help="Minimum downward z acceleration magnitude in m/s^2")
    parser.add_argument("--turn-speed", type=float, default=5.5)
    parser.add_argument("--turn-yaw-rate", type=float, default=-3.0)
    parser.add_argument("--turn-steps", type=int, default=4, help="Very short fixed-turn duration at 20 Hz")
    parser.add_argument("--ride-speed", type=float, default=6.0)
    parser.add_argument("--support-speed-scale", type=float, default=1.0, help="Multiplier on analytic wall-support speed")
    parser.add_argument("--speed-hold-steps", type=int, default=10, help="Required consecutive above-target control steps")
    parser.add_argument("--spiral-yaw-rate", type=float, default=0.40)
    parser.add_argument("--spiral-ramp-seconds", type=float, default=2.0)
    parser.add_argument(
        "--immediate-turn",
        action="store_true",
        help="Skip straight launch/apogee detection and begin directly in the short TURN phase",
    )
    parser.add_argument("--steps", type=int, default=800, help="Headless control-step limit; viewer mode runs until closed")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-viewer", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive = (
        args.bowl_depth, args.bowl_radius, args.surface_friction,
        args.max_wheel_speed, args.launch_speed, args.min_launch_seconds,
        args.apogee_upward_speed, args.apogee_vertical_speed,
        args.apogee_downward_accel, args.turn_speed, abs(args.turn_yaw_rate),
        args.turn_steps, args.ride_speed, args.support_speed_scale,
        args.speed_hold_steps, args.spiral_yaw_rate, args.spiral_ramp_seconds,
    )
    if min(positive) <= 0.0 or args.steps < 1:
        raise SystemExit("All dimensions, speeds, gains, durations, and step counts must be positive.")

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
        gravity = abs(float(environment.model.opt.gravity[2]))
        # For h(r)=D(2s^2-s^4), steepest slope occurs at r=R/sqrt(3).
        critical_radius = args.bowl_radius / math.sqrt(3.0)
        critical_slope = environment.bowl.slope_at_radius(critical_radius)
        critical_angle = math.atan(critical_slope)
        support_speed = args.support_speed_scale * math.sqrt(
            gravity * critical_radius * math.tan(critical_angle)
        )
        turn_sign = math.copysign(1.0, args.turn_yaw_rate)
        phase = "TURN" if args.immediate_turn else "LAUNCH"
        phase_start_step = 0
        rising_seen = False
        speed_hold_count = 0
        previous_vertical_speed = float(environment.data.qvel[environment._free_joint_dofadr + 2])
        print(
            f"apogee teacher test: depth={args.bowl_depth:.2f}m radius={args.bowl_radius:.2f}m "
            f"friction={args.surface_friction:.2f} wheel_cap={args.max_wheel_speed:.2f}m/s\n"
            f"critical wall: r={critical_radius:.3f}m slope={math.degrees(critical_angle):.1f}deg "
            f"support_speed={support_speed:.2f}m/s (scale={args.support_speed_scale:.2f})\n"
            f"launch={args.launch_speed:.2f}m/s; turn={args.turn_speed:.2f}m/s, wz={args.turn_yaw_rate:+.2f} for {args.turn_steps} steps; "
            f"ride={args.ride_speed:.2f}m/s until support speed holds {args.speed_hold_steps} steps; "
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
            vertical_speed = float(environment.data.qvel[environment._free_joint_dofadr + 2])
            vertical_acceleration = (vertical_speed - previous_vertical_speed) / environment.control_dt_s
            previous_vertical_speed = vertical_speed

            if phase == "LAUNCH":
                desired_body_velocity = np.array([args.launch_speed, 0.0, 0.0])
                yaw_rate = 0.0
                rising_seen = rising_seen or vertical_speed >= args.apogee_upward_speed
                is_apogee = (
                    elapsed_s >= args.min_launch_seconds
                    and rising_seen
                    and vertical_speed <= args.apogee_vertical_speed
                    and vertical_acceleration <= -args.apogee_downward_accel
                )
                if is_apogee:
                    phase = "TURN"
                    phase_start_step = step
                    print(
                        f"phase TURN at t={elapsed_s:.2f}s: vz={vertical_speed:+.2f}m/s "
                        f"az={vertical_acceleration:+.2f}m/s^2 radius={environment._escape_distance():.3f}m"
                    )
            elif phase == "TURN":
                desired_body_velocity = np.array([args.turn_speed, 0.0, 0.0])
                yaw_rate = args.turn_yaw_rate
                if step - phase_start_step >= args.turn_steps:
                    phase = "RIDE"
                    phase_start_step = step
                    print(f"phase RIDE at t={elapsed_s:.2f}s radius={environment._escape_distance():.3f}m")
            elif phase == "RIDE":
                desired_body_velocity = np.array([args.ride_speed, 0.0, 0.0])
                yaw_rate = 0.0
                if environment._planar_speed_m_s() >= support_speed:
                    speed_hold_count += 1
                else:
                    speed_hold_count = 0
                if speed_hold_count >= args.speed_hold_steps:
                    phase = "SPIRAL"
                    phase_start_step = step
                    print(
                        f"phase SPIRAL at t={elapsed_s:.2f}s speed={environment._planar_speed_m_s():.2f}m/s "
                        f"after {speed_hold_count} above-target steps"
                    )
            else:  # SPIRAL
                desired_body_velocity = np.array([args.ride_speed, 0.0, 0.0])
                ramp = smoothstep((step - phase_start_step) * environment.control_dt_s / args.spiral_ramp_seconds)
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
                position = environment.data.body("prana_mark2_v2").xpos
                roll, pitch = environment._roll_pitch()
                print(
                    f"step={step:03d} t={step * environment.control_dt_s:5.2f}s phase={phase:6s} "
                    f"radius={environment._escape_distance():.3f}m height={environment.bowl.height_at(*position[:2]):.3f}m "
                    f"speed={environment._planar_speed_m_s():.2f}/{support_speed:.2f}m/s "
                    f"vz={vertical_speed:+.2f}m/s az={vertical_acceleration:+.2f}m/s^2 "
                    f"hold={speed_hold_count}/{args.speed_hold_steps} wz={yaw_rate:+.2f}rad/s "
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
