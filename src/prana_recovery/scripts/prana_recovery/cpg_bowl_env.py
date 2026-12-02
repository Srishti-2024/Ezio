"""CPG-guided PPO action interface for the Prana bowl experiment.

PPO does not command the eight motors directly.  It modulates a coupled,
four-oscillator central pattern generator (frequency, amplitudes, biases, and
two phase offsets); the CPG produces the direct wheel drive/steering targets.
"""

from __future__ import annotations

import math

import numpy as np
from gymnasium import spaces

from .bowl_env import BowlRecoveryEnv


class CoupledWheelCPG:
    """Four phase oscillators with learnable front/back and left/right offsets."""

    WHEEL_COUNT = 4  # FL, FR, LB, RB
    COUPLING_GAIN = 8.0
    MIN_FREQUENCY_HZ = 0.15
    MAX_FREQUENCY_HZ = 2.5

    def __init__(self, control_dt_s: float) -> None:
        self.control_dt_s = control_dt_s
        self.phases = np.zeros(self.WHEEL_COUNT, dtype=np.float64)

    def reset(self, global_phase_rad: float) -> None:
        self.phases[:] = global_phase_rad

    @staticmethod
    def decode(policy_action: np.ndarray) -> dict[str, float]:
        """Map normalized PPO outputs to bounded interpretable CPG controls."""
        action = np.clip(np.asarray(policy_action, dtype=np.float64), -1.0, 1.0)
        return {
            "frequency_hz": 0.15 + 0.5 * (action[0] + 1.0) * (2.5 - 0.15),
            "drive_bias": float(action[1]),
            "drive_amplitude": float(0.5 * (action[2] + 1.0)),
            "steer_bias": float(action[3]),
            "steer_amplitude": float(0.5 * (action[4] + 1.0)),
            "left_right_phase": float(math.pi * action[5]),
            "front_back_phase": float(math.pi * action[6]),
            "turn_bias": float(action[7]),
        }

    def advance(self, parameters: dict[str, float]) -> None:
        desired = np.array(
            [
                0.0,
                parameters["left_right_phase"],
                parameters["front_back_phase"],
                parameters["front_back_phase"] + parameters["left_right_phase"],
            ],
            dtype=np.float64,
        )
        phase_delta = self.phases[None, :] - self.phases[:, None]
        desired_delta = desired[None, :] - desired[:, None]
        coupling = np.sin(phase_delta - desired_delta).sum(axis=1)
        phase_rate = 2.0 * math.pi * parameters["frequency_hz"] + self.COUPLING_GAIN * coupling
        self.phases = np.mod(self.phases + self.control_dt_s * phase_rate, 2.0 * math.pi)

    def motor_action(self, parameters: dict[str, float]) -> np.ndarray:
        wave = np.sin(self.phases)
        quadrature_wave = np.cos(self.phases)
        # Front wheels turn one way and rear wheels the opposite way for a
        # four-wheel-steer turn. The oscillator still owns the rhythmic part.
        front_rear_sign = np.array([1.0, 1.0, -1.0, -1.0])
        drive = parameters["drive_bias"] + parameters["drive_amplitude"] * wave
        steer = (
            parameters["steer_bias"]
            + parameters["steer_amplitude"] * quadrature_wave
            + parameters["turn_bias"] * front_rear_sign
        )
        return np.clip(np.concatenate((drive, steer)), -1.0, 1.0).astype(np.float32)


class CPGBowlRecoveryEnv(BowlRecoveryEnv):
    """Bowl recovery with CPG parameters as PPO's eight-dimensional action."""

    CPG_STATE_SIZE = 16  # sin/cos phase for four wheels + last CPG parameters.

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._cpg = CoupledWheelCPG(self.control_dt_s)
        self._last_cpg_action = np.zeros(self.ACTION_SIZE, dtype=np.float32)
        frame_state_size = self.PROPRIOCEPTIVE_STATE_SIZE + self.ACTION_SIZE + 7 + self.CPG_STATE_SIZE
        self.observation_space = spaces.Dict(
            {
                "terrain": self.observation_space.spaces["terrain"],
                "state": spaces.Box(
                    low=-100.0,
                    high=100.0,
                    shape=(frame_state_size * self.history_frames,),
                    dtype=np.float32,
                ),
            }
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        # Set CPG fields before parent reset, since it creates initial
        # observation-history frames through this class's _sensor_frame().
        self._cpg.reset(float(self._rng.uniform(0.0, 2.0 * math.pi)))
        self._last_cpg_action.fill(0.0)
        observation, info = super().reset(seed=seed, options=options)
        self._cpg.reset(float(self._rng.uniform(0.0, 2.0 * math.pi)))
        self._last_cpg_action.fill(0.0)
        self._reset_observation_history()
        return self._stacked_observation(), self._info()

    def _sensor_frame(self):
        terrain, state = super()._sensor_frame()
        cpg_state = np.concatenate(
            (
                np.sin(self._cpg.phases),
                np.cos(self._cpg.phases),
                self._last_cpg_action,
            )
        ).astype(np.float32)
        return terrain, np.concatenate((state, cpg_state)).astype(np.float32)

    def step(self, action: np.ndarray):
        cpg_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        parameters = self._cpg.decode(cpg_action)
        self._cpg.advance(parameters)
        motor_action = self._cpg.motor_action(parameters)
        observation, reward, terminated, truncated, info = super().step(motor_action)
        self._last_cpg_action = cpg_action
        # The parent observation contains the CPG parameters from the prior
        # tick. Replace its newest frame with the just-applied parameters.
        self._terrain_history.pop()
        self._state_history.pop()
        observation = self._observation()
        info.update(
            cpg_frequency_hz=parameters["frequency_hz"],
            cpg_phases_rad=self._cpg.phases.astype(np.float32).copy(),
            cpg_motor_action=motor_action.copy(),
        )
        return observation, reward, terminated, truncated, info
