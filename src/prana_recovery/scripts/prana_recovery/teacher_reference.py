"""Reference recording and tracking utilities for the bowl teacher branch.

The controller deliberately mirrors ``tests/teacher_bowl_spiral_test.py``.
It is not an optimal teacher; it is a reproducible reference motion that PPO
can track while still receiving the real bowl-escape objective.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from prana_mujoco_teleop import WHEEL_RADIUS_M, body_twist_to_wheels


@dataclass(frozen=True)
class TeacherConfig:
    """Parameters shared with the original phase-based teacher test."""

    launch_speed_m_s: float = 4.5
    launch_radius_m: float = 0.65
    turn_speed_m_s: float = 5.5
    turn_yaw_rate_rad_s: float = -3.0
    tangent_alignment_deg: float = 20.0
    turn_timeout_s: float = 4.0
    ride_speed_m_s: float = 6.0
    ride_seconds: float = 1.5
    spiral_yaw_rate_rad_s: float = 0.40
    spiral_ramp_seconds: float = 2.0


def smoothstep(fraction: float) -> float:
    fraction = float(np.clip(fraction, 0.0, 1.0))
    return fraction * fraction * (3.0 - 2.0 * fraction)


class BowlPhaseTeacher:
    """Exact LAUNCH -> TURN -> RIDE -> SPIRAL state machine from the test."""

    def __init__(self, config: TeacherConfig, control_dt_s: float, max_wheel_speed_m_s: float) -> None:
        self.config = config
        self.control_dt_s = control_dt_s
        self.max_wheel_speed_m_s = max_wheel_speed_m_s
        self.turn_sign = math.copysign(1.0, config.turn_yaw_rate_rad_s)
        self.tangent_tolerance = math.cos(math.radians(config.tangent_alignment_deg))
        self.phase = "LAUNCH"
        self.phase_start_s = 0.0

    @property
    def phase_index(self) -> int:
        return ("LAUNCH", "TURN", "RIDE", "SPIRAL").index(self.phase)

    def action(self, environment, elapsed_s: float) -> np.ndarray:
        """Return the normalised 8-D direct actuator action for this instant."""
        body = environment.data.body("prana_mark2_v2")
        position = body.xpos.copy()
        radius = float(np.linalg.norm(position[:2]))
        rotation = body.xmat.reshape(3, 3)
        heading_world = rotation[:2, 0]
        radial_world = position[:2] / radius if radius > 0.03 else heading_world

        if self.phase == "LAUNCH":
            desired_body_velocity = np.array([self.config.launch_speed_m_s, 0.0, 0.0])
            yaw_rate = 0.0
            if radius >= self.config.launch_radius_m:
                self.phase = "TURN"
                self.phase_start_s = elapsed_s
        elif self.phase == "TURN":
            desired_body_velocity = np.array([self.config.turn_speed_m_s, 0.0, 0.0])
            yaw_rate = self.config.turn_yaw_rate_rad_s
            tangent_world = self.turn_sign * np.array([-radial_world[1], radial_world[0]])
            tangent_alignment = float(np.dot(heading_world, tangent_world))
            if (
                tangent_alignment >= self.tangent_tolerance
                or elapsed_s - self.phase_start_s >= self.config.turn_timeout_s
            ):
                self.phase = "RIDE"
                self.phase_start_s = elapsed_s
        elif self.phase == "RIDE":
            desired_body_velocity = np.array([self.config.ride_speed_m_s, 0.0, 0.0])
            yaw_rate = 0.0
            if elapsed_s - self.phase_start_s >= self.config.ride_seconds:
                self.phase = "SPIRAL"
                self.phase_start_s = elapsed_s
        else:
            desired_body_velocity = np.array([self.config.ride_speed_m_s, 0.0, 0.0])
            ramp = smoothstep((elapsed_s - self.phase_start_s) / self.config.spiral_ramp_seconds)
            yaw_rate = -self.turn_sign * self.config.spiral_yaw_rate_rad_s * ramp

        steering, wheel_angular_velocity = body_twist_to_wheels(
            desired_body_velocity[0], desired_body_velocity[1], yaw_rate,
            max_wheel_linear_speed_m_s=self.max_wheel_speed_m_s,
        )
        drive = wheel_angular_velocity * WHEEL_RADIUS_M / self.max_wheel_speed_m_s
        steer = steering / (math.pi / 2.0)
        return np.clip(np.concatenate((drive, steer)), -1.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class BowlReference:
    """A serialised teacher rollout with state ``t`` and action ``t -> t+1``."""

    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    actions: np.ndarray
    phase_indices: np.ndarray
    bowl_depth_m: float
    bowl_radius_m: float
    surface_friction: float
    max_wheel_speed_m_s: float
    control_dt_s: float

    @property
    def action_count(self) -> int:
        return int(self.actions.shape[0])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            qpos=self.qpos,
            qvel=self.qvel,
            act=self.act,
            ctrl=self.ctrl,
            actions=self.actions,
            phase_indices=self.phase_indices,
            bowl_depth_m=np.float64(self.bowl_depth_m),
            bowl_radius_m=np.float64(self.bowl_radius_m),
            surface_friction=np.float64(self.surface_friction),
            max_wheel_speed_m_s=np.float64(self.max_wheel_speed_m_s),
            control_dt_s=np.float64(self.control_dt_s),
        )

    @classmethod
    def load(cls, path: Path) -> "BowlReference":
        with np.load(path, allow_pickle=False) as archive:
            required = {"qpos", "qvel", "act", "ctrl", "actions", "phase_indices", "bowl_depth_m", "bowl_radius_m", "surface_friction", "max_wheel_speed_m_s", "control_dt_s"}
            missing = required - set(archive.files)
            if missing:
                raise ValueError(f"Reference is missing keys: {sorted(missing)}")
            reference = cls(**{name: archive[name].copy() for name in required})
        if reference.qpos.shape[0] != reference.action_count + 1:
            raise ValueError("Reference qpos must contain one more frame than actions.")
        if reference.qvel.shape[0] != reference.qpos.shape[0] or reference.phase_indices.shape[0] != reference.action_count:
            raise ValueError("Reference state/action frame counts are inconsistent.")
        if reference.actions.ndim != 2 or reference.actions.shape[1] != 8:
            raise ValueError("Reference actions must have shape (steps, 8).")
        return reference
