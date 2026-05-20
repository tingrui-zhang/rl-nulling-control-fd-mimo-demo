"""Synthetic FD mMIMO nulling-control environment.

This environment is intentionally synthetic. It does not use measured
self-interference channels, S-parameter matrices, or lab-owned datasets.

The purpose is to demonstrate:
  1. DL/UL steering-angle state representation,
  2. feasible nulling-angle mapping,
  3. MDB-referenced reward design,
  4. continuous-action RL interaction for SAC.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class EnvConfig:
    steering_min_deg: float = -40.0
    steering_max_deg: float = 40.0
    null_min_deg: float = -90.0
    null_max_deg: float = 90.0
    exclusion_radius_deg: float = 15.0
    max_steps: int = 5
    reward_scale: float = 0.15
    seed: int = 7


def _normalize(x: float, low: float, high: float) -> float:
    return 2.0 * (x - low) / (high - low) - 1.0


def _clip(x: float, low: float, high: float) -> float:
    return float(np.minimum(np.maximum(x, low), high))


def feasible_null_from_raw(
    raw_action: float,
    steering_angle_deg: float,
    null_min_deg: float = -90.0,
    null_max_deg: float = 90.0,
    exclusion_radius_deg: float = 15.0,
) -> float:
    """Map raw action in [-1, 1] to feasible nulling angle.

    The forbidden region around the desired steering angle is:
        [steering_angle - r, steering_angle + r]

    The feasible set is:
        [null_min, steering-r] union [steering+r, null_max]

    This function uses a monotone hole-skipping mapping, stitching the two
    feasible intervals into one continuous coordinate.
    """
    z = _clip(raw_action, -1.0, 1.0)
    left_hi = max(null_min_deg, steering_angle_deg - exclusion_radius_deg)
    right_lo = min(null_max_deg, steering_angle_deg + exclusion_radius_deg)

    left_len = max(0.0, left_hi - null_min_deg)
    right_len = max(0.0, null_max_deg - right_lo)
    total_len = left_len + right_len

    if total_len <= 1e-12:
        # Extremely unlikely for the default configuration.
        return _clip(steering_angle_deg + exclusion_radius_deg, null_min_deg, null_max_deg)

    # Convert z in [-1,1] to distance along stitched feasible domain.
    u = 0.5 * (z + 1.0) * total_len

    if u <= left_len:
        return null_min_deg + u
    return right_lo + (u - left_len)


def synthetic_mdb_si_db(theta_d: float, theta_u: float) -> float:
    """Synthetic MDB baseline SI level in dB.

    More positive values mean worse SI. Typical range: about [-70, -55] dB.
    This is a smooth stand-in for measured beam-level mutual coupling.
    """
    td = np.deg2rad(theta_d)
    tu = np.deg2rad(theta_u)

    # Spatially non-uniform baseline surface.
    si = -63.0
    si += 5.0 * np.sin(1.6 * td + 0.7) * np.cos(1.2 * tu - 0.4)
    si += 3.0 * np.exp(-((theta_d - 24.0) ** 2 + (theta_u + 8.0) ** 2) / 260.0)
    si += 2.5 * np.exp(-((theta_d + 18.0) ** 2 + (theta_u - 22.0) ** 2) / 360.0)
    return float(si)


def synthetic_lcmv_si_db(theta_d: float, theta_u: float, null_d: float, null_u: float) -> float:
    """Synthetic residual SI after nulling-control beamforming.

    Lower/more negative values mean better SI suppression.
    """
    baseline = synthetic_mdb_si_db(theta_d, theta_u)

    # Hidden "good" nulling directions vary smoothly with steering geometry.
    opt_d = 55.0 * np.sin(np.deg2rad(0.85 * theta_u + 10.0)) - 0.25 * theta_d
    opt_u = 50.0 * np.cos(np.deg2rad(0.75 * theta_d - 20.0)) - 0.20 * theta_u

    err = ((null_d - opt_d) ** 2 + (null_u - opt_u) ** 2) / (2.0 * 22.0**2)
    nulling_gain = 22.0 * np.exp(-err)

    # Additional smooth coupling term makes the landscape non-uniform.
    interaction_gain = 4.0 * (1.0 + np.cos(np.deg2rad(theta_d - theta_u))) / 2.0
    residual_si = baseline - nulling_gain - interaction_gain
    return float(residual_si)


class NullingControlEnv:
    """A minimal continuous-action nulling-control environment."""

    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.theta_d = 0.0
        self.theta_u = 0.0
        self.null_d = 0.0
        self.null_u = 0.0
        self.step_count = 0
        self.best_si = np.inf

    @property
    def state_dim(self) -> int:
        return 5

    @property
    def action_dim(self) -> int:
        return 2

    def reset(self) -> np.ndarray:
        c = self.cfg
        self.theta_d = float(self.rng.uniform(c.steering_min_deg, c.steering_max_deg))
        self.theta_u = float(self.rng.uniform(c.steering_min_deg, c.steering_max_deg))

        self.null_d = feasible_null_from_raw(
            0.0, self.theta_d, c.null_min_deg, c.null_max_deg, c.exclusion_radius_deg
        )
        self.null_u = feasible_null_from_raw(
            0.0, self.theta_u, c.null_min_deg, c.null_max_deg, c.exclusion_radius_deg
        )

        self.step_count = 0
        self.best_si = np.inf
        return self._state()

    def _state(self) -> np.ndarray:
        c = self.cfg
        return np.array(
            [
                _normalize(self.theta_d, c.steering_min_deg, c.steering_max_deg),
                _normalize(self.theta_u, c.steering_min_deg, c.steering_max_deg),
                _normalize(self.null_d, c.null_min_deg, c.null_max_deg),
                _normalize(self.null_u, c.null_min_deg, c.null_max_deg),
                self.step_count / max(1, c.max_steps),
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        c = self.cfg
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        action = np.clip(action, -1.0, 1.0)

        self.null_d = feasible_null_from_raw(
            float(action[0]), self.theta_d, c.null_min_deg, c.null_max_deg, c.exclusion_radius_deg
        )
        self.null_u = feasible_null_from_raw(
            float(action[1]), self.theta_u, c.null_min_deg, c.null_max_deg, c.exclusion_radius_deg
        )

        mdb_si = synthetic_mdb_si_db(self.theta_d, self.theta_u)
        lcmv_si = synthetic_lcmv_si_db(self.theta_d, self.theta_u, self.null_d, self.null_u)
        self.best_si = min(self.best_si, lcmv_si)

        # MDB-referenced reward: positive reward for SI reduction relative to baseline.
        improvement_db = mdb_si - lcmv_si
        reward = c.reward_scale * improvement_db

        self.step_count += 1
        done = self.step_count >= c.max_steps

        info = {
            "theta_d": self.theta_d,
            "theta_u": self.theta_u,
            "null_d": self.null_d,
            "null_u": self.null_u,
            "mdb_si_db": mdb_si,
            "lcmv_si_db": lcmv_si,
            "best_si_db": self.best_si,
            "improvement_db": improvement_db,
        }
        return self._state(), float(reward), bool(done), info
