"""Reference-motion PPO environment for the bowl teacher branch.

This is intentionally separate from ``BowlRecoveryEnv``.  A policy receives a
short description of the teacher's next desired state and phase, earns an
imitation reward for physically tracking it, and still earns the real bowl
escape reward from the parent environment.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from .bowl_env import BowlRecoveryEnv
from .teacher_reference import BowlReference


REFERENCE_FEATURE_SIZE = 25


class DeepMimicBowlEnv(BowlRecoveryEnv):
    """Bowl environment with reference-state resets and tracking reward."""

    def __init__(
        self,
        reference_path: Path | str,
        *,
        random_reference_start: bool = True,
        minimum_reference_horizon_steps: int = 40,
        **kwargs,
    ) -> None:
        self.reference = BowlReference.load(Path(reference_path))
        self.random_reference_start = random_reference_start
        self.minimum_reference_horizon_steps = minimum_reference_horizon_steps
        if minimum_reference_horizon_steps < 2:
            raise ValueError("minimum_reference_horizon_steps must be at least two.")
        self._reference_index = 0
        super().__init__(**kwargs)
        if self.reference.action_count <= minimum_reference_horizon_steps:
            raise ValueError("Reference is shorter than the requested minimum horizon.")
        frame_state_size = self.PROPRIOCEPTIVE_STATE_SIZE + self.ACTION_SIZE + 7 + REFERENCE_FEATURE_SIZE
        self.observation_space = spaces.Dict(
            {
                "terrain": self.observation_space.spaces["terrain"],
                "state": spaces.Box(
                    low=-100.0, high=100.0,
                    shape=(frame_state_size * self.history_frames,), dtype=np.float32,
                ),
            }
        )

    def _validate_reference(self) -> None:
        if self.reference.qpos.shape[1] != self.model.nq or self.reference.qvel.shape[1] != self.model.nv:
            raise ValueError("Reference rover state dimensions do not match the currently compiled MuJoCo model.")
        if self.reference.ctrl.shape[1] != self.model.nu or self.reference.act.shape[1] != self.model.na:
            raise ValueError("Reference actuator dimensions do not match the currently compiled MuJoCo model.")
        values = (
            ("bowl depth", self.reference.bowl_depth_m, self.bowl_config.depth_m),
            ("bowl radius", self.reference.bowl_radius_m, self.bowl_config.rim_radius_m),
            ("surface friction", self.reference.surface_friction, self.bowl_config.surface_friction),
            ("wheel speed", self.reference.max_wheel_speed_m_s, self.max_wheel_linear_speed_m_s),
            ("control timestep", self.reference.control_dt_s, self.control_dt_s),
        )
        mismatches = [f"{name}: reference={expected:g}, environment={actual:g}" for name, expected, actual in values if not math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=1e-8)]
        if mismatches:
            raise ValueError("Reference and environment parameters must match: " + "; ".join(mismatches))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        # Build/settle the regular bowl first, then replace it with a valid
        # recorded teacher state. This retains the normal renderer, sensors,
        # terrain XML, contact setup, and exact rover model.
        super().reset(seed=seed, options=options)
        self._validate_reference()
        largest_start = self.reference.action_count - self.minimum_reference_horizon_steps
        self._reference_index = int(self._rng.integers(0, largest_start + 1)) if self.random_reference_start else 0
        self._restore_state(
            self.reference.qpos[self._reference_index],
            self.reference.qvel[self._reference_index],
            self.reference.act[self._reference_index],
            self.reference.ctrl[self._reference_index],
            0.0,
        )
        self._step_count = 0
        self._episode_start_xy = self._body_xy()
        self._previous_escape_distance_m = self._escape_distance()
        self._best_escape_distance_m = self._previous_escape_distance_m
        self._initial_body_contacts = self._body_contact_count()
        self._previous_body_contacts = self._initial_body_contacts
        self._last_action.fill(0.0)
        self._mobility_positions.clear()
        self._mobility_positions.append(self._body_xy())
        self._mobility_speeds.clear()
        self._reset_observation_history()
        return self._stacked_observation(), self._info()

    def _reference_pose_rpy(self, index: int) -> np.ndarray:
        quaternion = self.reference.qpos[index, self._free_joint_qposadr + 3 : self._free_joint_qposadr + 7]
        matrix = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(matrix, quaternion)
        rotation = matrix.reshape(3, 3)
        return np.array(
            [
                math.atan2(rotation[2, 1], rotation[2, 2]),
                math.atan2(-rotation[2, 0], math.hypot(rotation[2, 1], rotation[2, 2])),
                math.atan2(rotation[1, 0], rotation[0, 0]),
            ],
            dtype=np.float32,
        )

    def _reference_features(self) -> np.ndarray:
        # The reference one control tick ahead is the desired next state. This
        # makes the phase command causal: action_t tries to produce state_t+1.
        target_index = min(self._reference_index + 1, self.reference.action_count)
        reference_position = self.reference.qpos[target_index, self._free_joint_qposadr : self._free_joint_qposadr + 3]
        reference_linear = self.reference.qvel[target_index, self._free_joint_dofadr : self._free_joint_dofadr + 3]
        reference_angular = self.reference.qvel[target_index, self._free_joint_dofadr + 3 : self._free_joint_dofadr + 6]
        reference_steering = np.array(
            [self.reference.qpos[target_index, self.model.joint(name).qposadr[0]] for name in ("bracker_lf_joint", "bracket_rf_joint", "bracket_lb_joint", "bracket_rb_joint")],
            dtype=np.float32,
        )
        action_index = min(self._reference_index, self.reference.action_count - 1)
        return np.concatenate(
            (
                np.array([self.reference.phase_indices[action_index] / 3.0], dtype=np.float32),
                reference_position.astype(np.float32),
                self._reference_pose_rpy(target_index),
                reference_linear.astype(np.float32),
                reference_angular.astype(np.float32),
                reference_steering,
                self.reference.actions[action_index].astype(np.float32),
            )
        )

    def _sensor_frame(self):
        terrain, state = super()._sensor_frame()
        return terrain, np.concatenate((state, self._reference_features())).astype(np.float32)

    def _tracking_reward(self, reference_index: int, action: np.ndarray) -> tuple[float, dict[str, float]]:
        reference_position = self.reference.qpos[reference_index, self._free_joint_qposadr : self._free_joint_qposadr + 3]
        position_error = float(np.linalg.norm(self.data.body("prana_mark2_v2").xpos - reference_position))
        current_rpy = np.array((*self._roll_pitch(), self._yaw()))
        reference_rpy = self._reference_pose_rpy(reference_index)
        orientation_error = float(np.linalg.norm(np.array([self._wrapped_angle(current_rpy[i] - reference_rpy[i]) for i in range(3)])))
        velocity_error = float(np.linalg.norm(
            self.data.qvel[self._free_joint_dofadr : self._free_joint_dofadr + 6]
            - self.reference.qvel[reference_index, self._free_joint_dofadr : self._free_joint_dofadr + 6]
        ))
        steering = np.array([self.data.qpos[self.model.joint(name).qposadr[0]] for name in ("bracker_lf_joint", "bracket_rf_joint", "bracket_lb_joint", "bracket_rb_joint")])
        reference_steering = np.array([self.reference.qpos[reference_index, self.model.joint(name).qposadr[0]] for name in ("bracker_lf_joint", "bracket_rf_joint", "bracket_lb_joint", "bracket_rb_joint")])
        steering_error = float(np.linalg.norm(steering - reference_steering))
        action_error = float(np.linalg.norm(action - self.reference.actions[reference_index - 1]) / math.sqrt(self.ACTION_SIZE))
        terms = {
            "position": math.exp(-((position_error / 0.35) ** 2)),
            "orientation": math.exp(-((orientation_error / 0.65) ** 2)),
            "velocity": math.exp(-((velocity_error / 3.0) ** 2)),
            "steering": math.exp(-((steering_error / 0.75) ** 2)),
            "action": math.exp(-((action_error / 0.75) ** 2)),
        }
        imitation = 0.30 * terms["position"] + 0.20 * terms["orientation"] + 0.20 * terms["velocity"] + 0.15 * terms["steering"] + 0.15 * terms["action"]
        terms["imitation"] = imitation
        return imitation, terms

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self._reference_index >= self.reference.action_count:
            raise RuntimeError("Reference was exhausted; reset the environment before stepping again.")
        old_index = self._reference_index
        self._reference_index += 1
        _, task_reward, terminated, truncated, info = super().step(action)
        imitation_reward, tracking = self._tracking_reward(self._reference_index, action)
        reference_complete = self._reference_index >= self.reference.action_count
        truncated = truncated or (reference_complete and not terminated)
        reward = task_reward + 2.0 * imitation_reward
        info.update(
            reference_step=old_index,
            reference_phase=int(self.reference.phase_indices[old_index]),
            reference_complete=reference_complete,
            imitation_reward=imitation_reward,
            **{f"tracking_{name}": value for name, value in tracking.items() if name != "imitation"},
        )
        # ``super().step`` sampled the next observation before metadata was
        # updated. Rebuild it once so its reference target is truly one tick
        # beyond the policy's newly reached state.
        self._terrain_history.pop()
        self._state_history.pop()
        observation = self._observation()
        return observation, float(reward), terminated, truncated, info

    def _info(self, **kwargs) -> dict:
        info = super()._info(**kwargs)
        if self.reference.action_count:
            index = min(self._reference_index, self.reference.action_count - 1)
            info.update(reference_step=index, reference_phase=int(self.reference.phase_indices[index]))
        return info
