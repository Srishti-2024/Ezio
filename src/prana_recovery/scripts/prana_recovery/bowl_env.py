"""Smooth-bowl curriculum environment for discovering rover escape behaviours."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .env import DESCRIPTION_SCRIPTS, WHEEL_RADIUS_M, PranaRecoveryEnv, actuator_ids, rover_sim
from .scenarios import RecoveryScenario
from .terrain import TerrainConfig

DEFAULT_BOWL_MAX_WHEEL_SPEED_M_S = 7.0
SUPPORT_WINDOW_STEPS = 6  # 0.30 seconds at the 20 Hz control rate.
MIN_SUPPORT_SLOPE_RAD = math.radians(30.0)
SUPPORT_RATIO_CAP = 2.0
SUPPORT_RECORD_INCREMENT = 0.05
SUPPORT_REWARD_SCALE = 8.0


@dataclass(frozen=True)
class BowlConfig:
    """Geometry of the smooth parabolic bowl used by this environment."""

    half_extent_m: float = 8.0
    resolution: int = 257
    rim_radius_m: float = 2.5
    depth_m: float = 1.4
    surface_friction: float = 1.0
    spawn_radius_m: float = 0.25
    escape_margin_m: float = 0.30


class ParabolicBowl:
    """A C1-smooth bowl: steep middle wall, flat terrain beyond the rim."""

    def __init__(self, config: BowlConfig, seed: int) -> None:
        if not 0.0 < config.rim_radius_m < config.half_extent_m:
            raise ValueError("bowl rim radius must be inside the terrain extent.")
        if config.depth_m <= 0.0 or config.spawn_radius_m < 0.0 or config.surface_friction <= 0.0:
            raise ValueError("bowl depth/friction must be positive and spawn radius cannot be negative.")
        self.config = config
        self.seed = int(seed)
        coords = np.linspace(-config.half_extent_m, config.half_extent_m, config.resolution)
        x, y = np.meshgrid(coords, coords, indexing="xy")
        radius_ratio = np.minimum(np.sqrt(x * x + y * y) / config.rim_radius_m, 1.0)
        # ``2s² - s⁴`` is parabolic near the centre and has zero derivative
        # at s=1. The old clipped s² bowl had a sudden slope change from a
        # ~50° wall to flat ground, creating an artificial sharp lip.
        self.heights_m = config.depth_m * (2.0 * radius_ratio**2 - radius_ratio**4)

    def height_at(self, x_m: float, y_m: float) -> float:
        radius_ratio = min(math.hypot(x_m, y_m) / self.config.rim_radius_m, 1.0)
        return float(self.config.depth_m * (2.0 * radius_ratio**2 - radius_ratio**4))

    def slope_at_radius(self, radius_m: float) -> float:
        if radius_m >= self.config.rim_radius_m:
            return 0.0
        s = radius_m / self.config.rim_radius_m
        return 4.0 * self.config.depth_m / self.config.rim_radius_m * s * (1.0 - s * s)

    def write_hfield(self, path: Path) -> None:
        normalized = self.heights_m / self.config.depth_m
        with path.open("wb") as output:
            np.asarray(normalized.shape, dtype=np.int32).tofile(output)
            normalized.astype(np.float32).tofile(output)


class BowlRecoveryEnv(PranaRecoveryEnv):
    """Same sensors/actions as ditch recovery, with a bowl-centred objective.

    It deliberately has no mobility precheck: every episode starts in the bowl
    and is a valid curriculum example, even if the rover could immediately
    drive away.  Passive settling is retained so PPO never starts mid-drop.
    """

    def __init__(self, bowl_config: BowlConfig | None = None, **kwargs) -> None:
        self.bowl_config = bowl_config or BowlConfig()
        terrain_config = TerrainConfig(
            half_extent_m=self.bowl_config.half_extent_m,
            resolution=self.bowl_config.resolution,
            height_range_m=self.bowl_config.depth_m,
        )
        kwargs.setdefault("max_wheel_linear_speed_m_s", DEFAULT_BOWL_MAX_WHEEL_SPEED_M_S)
        super().__init__(terrain_config=terrain_config, **kwargs)
        self._bowl: ParabolicBowl | None = None
        self._bowl_center_xy = np.zeros(2, dtype=np.float64)
        self._best_escape_distance_m = 0.0
        self._wheel_support_history: deque[float] = deque(maxlen=SUPPORT_WINDOW_STEPS)
        self._best_support_ratio = 1.0
        self._support_calibration = 1.0
        self._rover_mass_kg = 1.0
        self._terrain_geom_id = -1
        # Radius is privileged curriculum information, not a sensor intended
        # for the physical rover. It makes the episode-high-water reward
        # observable to the policy during this bowl-discovery stage.
        # Bowl-only extras: current/best radius, four normalized tyre loads,
        # and the episode-best sustained support ratio.
        frame_state_size = self.PROPRIOCEPTIVE_STATE_SIZE + self.ACTION_SIZE + 7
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

    @property
    def bowl(self) -> ParabolicBowl:
        if self._bowl is None:
            raise RuntimeError("Call reset() before accessing bowl geometry.")
        return self._bowl

    def _build_bowl_model(self, bowl_seed: int) -> None:
        self._bowl = ParabolicBowl(self.bowl_config, bowl_seed)
        # Parent placement and terrain-camera support only need height_at().
        self._terrain = self._bowl  # type: ignore[assignment]
        workspace = Path(self._temporary_directory.name)
        hfield_path = workspace / f"bowl_{bowl_seed}.bin"
        self._bowl.write_hfield(hfield_path)
        rover_dir = DESCRIPTION_SCRIPTS.parent / "prana_mark2_v2"
        compiled_path = rover_sim.prepare_rover_xml(rover_dir)
        scene_path = workspace / f"bowl_scene_{bowl_seed}.xml"
        extent = self.bowl_config.half_extent_m
        depth = self.bowl_config.depth_m
        scene_path.write_text(
            f'''<mujoco model="prana_bowl_recovery">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <hfield name="bowl_terrain" file="{hfield_path}" size="{extent} {extent} {depth} 0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 8" dir="0 0 -1" directional="true"/>
    <geom name="bowl_terrain_geom" type="hfield" hfield="bowl_terrain" friction="{self.bowl_config.surface_friction} 0.01 0.001" rgba="0.25 0.20 0.14 1"/>
  </worldbody>
  <include file="{compiled_path}"/>
</mujoco>''',
            encoding="utf-8",
        )
        self._model = mujoco.MjModel.from_xml_path(str(scene_path))
        self._terrain_geom_id = self._model.geom("bowl_terrain_geom").id
        # The bowl has no dynamic bodies besides the rover, so this is its
        # complete physical mass and avoids a magic mass constant in rewards.
        self._rover_mass_kg = float(np.sum(self._model.body_mass))
        # MuJoCo combines material properties from both colliding geoms. The
        # compiled rover wheels otherwise retain their old 1.8 value, which
        # would defeat lowering only the terrain friction above.
        for wheel in ("fl", "fr", "lb", "rb"):
            wheel_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, f"wheel_{wheel}")
            first_geom = self._model.body_geomadr[wheel_body_id]
            geom_count = self._model.body_geomnum[wheel_body_id]
            for wheel_geom_id in range(first_geom, first_geom + geom_count):
                self._model.geom_friction[wheel_geom_id, 0] = self.bowl_config.surface_friction
        self._data = mujoco.MjData(self._model)
        self._steering_ids, self._drive_ids = actuator_ids(self._model)
        free_joint = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "prana_mark2_v2_freejoint")
        self._free_joint_qposadr = self._model.jnt_qposadr[free_joint]
        self._free_joint_dofadr = self._model.jnt_dofadr[free_joint]
        self._substeps = max(1, round(self.control_dt_s / self._model.opt.timestep))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self._model is None or seed is not None:
            self._build_bowl_model(int(self._rng.integers(0, np.iinfo(np.int32).max)))

        # No stuckness probe: sample a centre start and only retry if passive
        # physics cannot settle it safely.
        settled = False
        for attempt in range(self.spawn_attempts * 2):
            radius = self.bowl_config.spawn_radius_m * math.sqrt(float(self._rng.random()))
            angle = float(self._rng.uniform(-math.pi, math.pi))
            spawn_xy = (radius * math.cos(angle), radius * math.sin(angle))
            yaw = float(self._rng.uniform(-math.pi, math.pi))
            self._scenario = RecoveryScenario(
                terrain_seed=self.bowl.seed,
                spawn_xy_m=spawn_xy,
                spawn_yaw_rad=yaw,
                difficulty=self.bowl.slope_at_radius(radius),
            )
            if self._place_and_settle():
                settled = True
                break
        if not settled:
            raise RuntimeError("Could not settle rover in smooth bowl; inspect bowl geometry or rover physics.")

        self._step_count = 0
        self._fallback_mobile_start = False
        self._reset_terrain_attempts = attempt + 1
        self._episode_start_xy = self._body_xy()
        self._previous_escape_distance_m = self._escape_distance()
        self._best_escape_distance_m = self._previous_escape_distance_m
        initial_slope = math.atan(self.bowl.slope_at_radius(self._best_escape_distance_m))
        expected_initial_load = self._rover_mass_kg * abs(self.model.opt.gravity[2]) * math.cos(initial_slope)
        initial_wheel_load = float(self._wheel_terrain_normal_forces().sum())
        # Contact solver, suspension preload, and the approximate rover inertia
        # can make the settled load differ modestly from mg*cos(slope). Calibrate
        # to the actual settled state so a reset itself cannot earn a bonus.
        self._support_calibration = initial_wheel_load / max(expected_initial_load, 1e-6)
        self._wheel_support_history.clear()
        self._wheel_support_history.extend([1.0] * SUPPORT_WINDOW_STEPS)
        self._best_support_ratio = 1.0
        self._initial_body_contacts = self._body_contact_count()
        self._previous_body_contacts = self._initial_body_contacts
        self._last_action.fill(0.0)
        self._mobility_positions.clear()
        self._mobility_positions.append(self._episode_start_xy.copy())
        self._mobility_speeds.clear()
        self._reset_observation_history()
        return self._stacked_observation(), self._info()

    def _escape_distance(self) -> float:
        """Bowl progress is radial distance from the bowl centre, not spawn."""
        return float(np.linalg.norm(self._body_xy() - self._bowl_center_xy))

    def _has_sustained_mobility(self) -> bool:
        return (
            self._escape_distance() >= self.bowl_config.rim_radius_m + self.bowl_config.escape_margin_m
            and super()._has_sustained_mobility()
        )

    def _bowl_surface_normal(self, x_m: float, y_m: float) -> np.ndarray:
        """Return the upward local terrain normal for ``z = bowl.height(x, y)``."""
        radius = math.hypot(x_m, y_m)
        if radius < 1e-8 or radius >= self.bowl_config.rim_radius_m:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
        slope = self.bowl.slope_at_radius(radius)
        radial = np.array([x_m / radius, y_m / radius, 0.0], dtype=np.float64)
        normal = np.array([-slope * radial[0], -slope * radial[1], 1.0], dtype=np.float64)
        return normal / np.linalg.norm(normal)

    def _is_bowl_tipped(self) -> bool:
        """Detect rollover relative to the sloped bowl, not the world frame.

        A rover correctly following a 50-degree bowl wall has a large world
        pitch/roll even while its chassis is upright with respect to the
        surface. World-frame Euler-angle limits therefore falsely ended steep
        bowl episodes during launch and reference recording.
        """
        position = self.data.body("prana_mark2_v2").xpos
        body_up = self._body_rotation()[:, 2]
        normal = self._bowl_surface_normal(float(position[0]), float(position[1]))
        alignment = float(np.clip(np.dot(body_up, normal), -1.0, 1.0))
        return math.acos(alignment) > 0.85

    def _sensor_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Add current/best bowl radius to the base camera/proprioception frame."""
        terrain, state = super()._sensor_frame()
        wheel_loads = self._wheel_terrain_normal_forces()
        per_wheel_static_load = self._rover_mass_kg * abs(self.model.opt.gravity[2]) / 4.0
        bowl_privileged = np.concatenate(
            (
                np.array([self._escape_distance(), self._best_escape_distance_m], dtype=np.float32),
                (wheel_loads / max(per_wheel_static_load, 1e-6)).astype(np.float32),
                np.array([self._best_support_ratio], dtype=np.float32),
            )
        )
        return terrain, np.concatenate((state, bowl_privileged)).astype(np.float32)

    def _wheel_terrain_normal_forces(self) -> np.ndarray:
        """Return non-negative normal loads for FL, FR, LB, RB tyre contacts."""
        wheel_body_to_index = {
            self.model.body(f"wheel_{wheel}").id: wheel_index
            for wheel_index, wheel in enumerate(("fl", "fr", "lb", "rb"))
        }
        loads = np.zeros(4, dtype=np.float64)
        contact_force = np.zeros(6, dtype=np.float64)
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            if contact.geom1 == self._terrain_geom_id:
                other_geom = contact.geom2
            elif contact.geom2 == self._terrain_geom_id:
                other_geom = contact.geom1
            else:
                continue
            wheel_index = wheel_body_to_index.get(int(self.model.geom_bodyid[other_geom]))
            if wheel_index is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, contact_index, contact_force)
            loads[wheel_index] += max(0.0, float(contact_force[0]))
        return loads

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._apply_direct_action(action)
        for _ in range(self._substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        distance = self._escape_distance()
        new_best_progress_m = max(0.0, distance - self._best_escape_distance_m)
        self._best_escape_distance_m = max(self._best_escape_distance_m, distance)
        self._previous_escape_distance_m = distance
        self._mobility_positions.append(self._body_xy())
        planar_speed_m_s = self._planar_speed_m_s()
        self._mobility_speeds.append(planar_speed_m_s)
        tipped = self._is_bowl_tipped()
        body_contacts = self._body_contact_count()
        success = not tipped and body_contacts == 0 and self._has_sustained_mobility()
        terminated = success or tipped
        truncated = self._step_count >= self.max_episode_steps

        # High-risk discovery objective: reaching a new episode-best radius is
        # rewarded even if the rover tips on that same step. Do not reward
        # unrestricted speed: that previously produced sideways loops near the
        # floor rather than an escape manoeuvre.
        action_change = float(np.square(action - self._last_action).mean())
        wheel_loads = self._wheel_terrain_normal_forces()
        slope_rad = math.atan(self.bowl.slope_at_radius(distance))
        expected_static_load = (
            self._support_calibration
            * self._rover_mass_kg
            * abs(self.model.opt.gravity[2])
            * math.cos(slope_rad)
        )
        instantaneous_support_ratio = float(wheel_loads.sum() / max(expected_static_load, 1e-6))
        has_stable_wheel_support = (
            slope_rad >= MIN_SUPPORT_SLOPE_RAD
            and int(np.count_nonzero(wheel_loads > 1.0)) >= 3
            and body_contacts == 0
            and not tipped
        )
        self._wheel_support_history.append(
            min(instantaneous_support_ratio, SUPPORT_RATIO_CAP) if has_stable_wheel_support else 0.0
        )
        filtered_support_ratio = float(np.mean(self._wheel_support_history))
        support_reward = 0.0
        if (
            has_stable_wheel_support
            and len(self._wheel_support_history) == SUPPORT_WINDOW_STEPS
            and filtered_support_ratio >= self._best_support_ratio + SUPPORT_RECORD_INCREMENT
        ):
            support_gain = filtered_support_ratio - self._best_support_ratio
            self._best_support_ratio = filtered_support_ratio
            support_reward = SUPPORT_REWARD_SCALE * support_gain
        reward = (
            20.0 * new_best_progress_m
            + support_reward
            - 0.005
            - 0.001 * action_change
            - 0.01 * body_contacts
        )
        if success:
            reward += 40.0
        if tipped:
            reward -= 1.0
        self._previous_body_contacts = body_contacts
        self._last_action = action.astype(np.float32)
        return self._observation(), float(reward), terminated, truncated, self._info(success=success, tipped=tipped)

    def _info(self, *, success: bool = False, tipped: bool = False, skipped: bool = False) -> dict:
        info = super()._info(success=success, tipped=tipped, skipped=skipped)
        info.update(
            bowl_radius_m=self._escape_distance(),
            bowl_best_radius_m=self._best_escape_distance_m,
            bowl_support_ratio=self._best_support_ratio,
            bowl_rim_radius_m=self.bowl_config.rim_radius_m,
            bowl_depth_m=self.bowl_config.depth_m,
        )
        return info
