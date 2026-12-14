"""Sawyer top-down wall button press environment (button-press-topdown-wall-v3)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from mujoco import mjx

from metaworld_mjx.asset_paths import sawyer_xml_path
from metaworld_mjx.envs._helpers import as_f32, button_press_topdown_reward_v2
from metaworld_mjx.envs.sawyer_button_press_topdown_v3 import SawyerButtonPressTopdownEnvV3
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig


class SawyerButtonPressTopdownWallEnvV3(SawyerButtonPressTopdownEnvV3):
    """Press a wall-mounted button from above (button-press-topdown-wall-v3)."""

    def _tcp_closed(self, tcp_opened: jax.Array) -> jax.Array:
        # Meta-World 3.1.2, sawyer_button_press_topdown_wall_v3.py: max(obs[3], 0)
        # (3.0.0 had 1 - obs[3], as the top-down task still has).
        return jnp.maximum(tcp_opened, 0.0)

    def __init__(self, config: SawyerXYZConfig | None = None):
        super().__init__(config)

    @property
    def xml_path(self):
        return sawyer_xml_path("sawyer_button_press_topdown_wall.xml")
