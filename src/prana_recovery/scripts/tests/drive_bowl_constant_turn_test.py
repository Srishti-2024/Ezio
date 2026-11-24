#!/usr/bin/env python3
"""Test a 4WIS wall-ride, then unwind the turn to attempt an outward spiral.

The rover and bowl come directly from ``BowlRecoveryEnv``. This is therefore
the same MuJoCo XML, lowered centre of mass, friction, steering gains, and
wheel-speed limit as bowl PPO training. It is deliberately *not* an RL
episode: it first applies a fast constant turn, then smoothly reduces yaw to
zero, then applies a small opposite turn to test a controlled outward spiral.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bowl-depth", type=float, default=2.0)
    parser.add_argument("--bowl-radius", type=float, default=2.5)
    parser.add_argument("--surface-friction", type=float, default=1.0)
    parser.add_argument("--max-wheel-speed", type=float, default=7.0)
    parser.add_argument("--forward-speed", type=float, default=5.0, help="Desired forward body velocity in m/s")
    parser.add_argument(
        "--yaw-rate",
        type=float,
        default=-0.8,
        help="Desired body yaw rate in rad/s; negative is a right turn (default: -0.8)",
    )
    parser.add_argument(
        "--transition-radius",
        type=float,
        help="Latch the yaw-unwind sequence after this radius is first reached; default: 45%% of bowl radius",
    )
    parser.add_argument("--orbit-hold-seconds", type=float, default=0.0, help="Continue the initial orbit after latching (default: 0.0)")
    parser.add_argument("--unwind-seconds", type=float, default=2.0, help="Smoothly reduce initial yaw to zero over this duration")
    parser.add_argument(
        "--climb-yaw-rate",
        type=float,
        help="Small final yaw rate after unwinding; default is 0.4 rad/s opposite to --yaw-rate",
    )
    parser.add_argument("--reverse-ramp-seconds", type=float, default=3.0, help="Smoothly ramp from zero to climb yaw")
    parser.add_argument("--steps", type=int, default=800, help="Headless control-step limit")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-viewer", action="store_true", help="Run headless instead of opening MuJoCo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.bowl_depth, args.bowl_radius, args.surface_friction, args.max_wheel_speed, args.forward_speed, args.unwind_seconds, args.reverse_ramp_seconds) <= 0.0 or args.orbit_hold_seconds < 0.0 or args.steps < 1:
        raise SystemExit("Bowl dimensions, forward speed, wheel speed, and steps must be positive.")
    transition_radius = args.transition_radius if args.transition_radius is not None else 0.45 * args.bowl_radius
    if not 0.0 < transition_radius < args.bowl_radius:
        raise SystemExit("--transition-radius must be positive and inside the bowl rim.")
    climb_yaw_rate = args.climb_yaw_rate
    if climb_yaw_rate is None:
        climb_yaw_rate = -math.copysign(0.4, args.yaw_rate)
    if args.yaw_rate * climb_yaw_rate >= 0.0:
        raise SystemExit("--climb-yaw-rate must have the opposite sign to --yaw-rate.")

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
        print(
            f"turn-unwind bowl test: vx={args.forward_speed:.2f}m/s orbit_wz={args.yaw_rate:+.2f}rad/s "
            f"depth={args.bowl_depth:.2f}m radius={args.bowl_radius:.2f}m friction={args.surface_friction:.2f} "
            f"wheel_cap={args.max_wheel_speed:.2f}m/s"
        )
        print(
            f"transition_radius={transition_radius:.2f}m hold={args.orbit_hold_seconds:.1f}s "
            f"unwind={args.unwind_seconds:.1f}s climb_wz={climb_yaw_rate:+.2f}rad/s "
            f"reverse_ramp={args.reverse_ramp_seconds:.1f}s"
        )
        if not args.no_viewer:
            viewer = mujoco.viewer.launch_passive(environment.model, environment.data)
            viewer.cam.lookat[:] = environment.data.body("prana_mark2_v2").xpos
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -32.0

        step = 0
        transition_start_time: float | None = None
        phase = "ORBIT"
        while viewer is None or viewer.is_running():
            if viewer is None and step >= args.steps:
                break
            step += 1
            started_at = time.monotonic()
            elapsed_s = (step - 1) * environment.control_dt_s
            radius = environment._escape_distance()
            if transition_start_time is None and radius >= transition_radius:
                transition_start_time = elapsed_s
                print(f"transition latched at t={elapsed_s:.2f}s radius={radius:.3f}m")
            if transition_start_time is None:
                yaw_rate = args.yaw_rate
                phase = "ORBIT"
            else:
                transition_elapsed_s = elapsed_s - transition_start_time
                if transition_elapsed_s < args.orbit_hold_seconds:
                    yaw_rate = args.yaw_rate
                    phase = "HOLD"
                elif transition_elapsed_s < args.orbit_hold_seconds + args.unwind_seconds:
                    fraction = (transition_elapsed_s - args.orbit_hold_seconds) / args.unwind_seconds
                    smooth_fraction = fraction * fraction * (3.0 - 2.0 * fraction)
                    yaw_rate = (1.0 - smooth_fraction) * args.yaw_rate
                    phase = "UNWIND"
                else:
                    fraction = min(
                        (transition_elapsed_s - args.orbit_hold_seconds - args.unwind_seconds) / args.reverse_ramp_seconds,
                        1.0,
                    )
                    smooth_fraction = fraction * fraction * (3.0 - 2.0 * fraction)
                    yaw_rate = smooth_fraction * climb_yaw_rate
                    phase = "CLIMB"
            steering, wheel_velocity = body_twist_to_wheels(
                args.forward_speed,
                0.0,
                yaw_rate,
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
                    f"step={step:03d} t={step * environment.control_dt_s:5.2f}s "
                    f"phase={phase:6s} wz={yaw_rate:+.2f}rad/s radius={environment._escape_distance():.3f}m "
                    f"height={environment.bowl.height_at(*position[:2]):.3f}m "
                    f"speed={environment._planar_speed_m_s():.2f}m/s "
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
