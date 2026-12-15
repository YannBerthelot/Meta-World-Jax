"""Sawyer handle press side environment (handle-press-side-v3)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from mujoco import mjx

from metaworld_mjx import mjx_env
from metaworld_mjx.asset_paths import sawyer_xml_path
from metaworld_mjx.envs._helpers import as_f32, sample_obj_only_rand_vec, set_state_forward
from metaworld_mjx.envs.sawyer_xyz import SawyerXYZConfig, SawyerXYZEnv
from metaworld_mjx.utils import reward as reward_utils


class SawyerHandlePressSideEnvV3(SawyerXYZEnv):
    """Press a sideways handle downward (handle-press-side-v3)."""

    TARGET_RADIUS = 0.02

    def __init__(self, config: SawyerXYZConfig | None = None):
        super().__init__(config)
        self._box_body_id = mjx_env.body_id(self._mj_model, "box")
        self._handle_site_id = mjx_env.site_id(self._mj_model, "handleStart")
        self._goal_press_site_id = mjx_env.site_id(self._mj_model, "goalPress")
        self._art_qposadr = 9
        self._art_qveladr = 9

    def _uses_metaworld_double_reset(self) -> bool:
        # As in handle-press-v3: Meta-World's second reset_model settles the
        # hand with the box where the first put it, and a box drawn near the
        # hand stops the gripper on the handle (C MuJoCo, 64 draws: init_tcp
        # 1.5e-3 off in 2, moved over 1e-3 in 12). Settled once, the port's
        # first observation was 1.5e-3 off there; settled as Meta-World does,
        # 2.2e-4.
        return True

    @property
    def xml_path(self):
        return sawyer_xml_path("handle_press_sideways")

    def hand_init_pos(self) -> jax.Array:
        return as_f32([0.0, 0.6, 0.2])

    def mocap_low(self) -> jax.Array:
        return as_f32([-0.5, 0.40, 0.05])

    def mocap_high(self) -> jax.Array:
        return as_f32([0.5, 1.0, 0.5])

    def random_reset_bounds(self) -> tuple[jax.Array, jax.Array]:
        low = as_f32([-0.35, 0.65, -0.001])
        high = as_f32([-0.25, 0.75, 0.001])
        return low, high

    def get_obj_pos(self, data: mjx.Data) -> jax.Array:
        return data.site_xpos[self._handle_site_id]

    def get_obj_quat(self, data: mjx.Data) -> jax.Array:
        return jnp.zeros(4, dtype=jnp.float32)

    def reset_state_from_rand_vec(self, rand_vec: jax.Array) -> dict[str, jax.Array]:
        return {"box_pos": rand_vec[:3], "rand_vec": rand_vec}

    def sample_reset_state(self, rng: jax.Array) -> dict[str, jax.Array]:
        low, high = self.random_reset_bounds()
        vec = sample_obj_only_rand_vec(rng, low, high)
        return self.reset_state_from_rand_vec(vec)

    def apply_reset_state(
        self,
        model: mjx.Model,
        data: mjx.Data,
        reset_state: dict[str, jax.Array],
    ) -> tuple[mjx.Model, mjx.Data]:
        box_pos = reset_state["box_pos"]
        body_pos = model.body_pos.at[self._box_body_id].set(box_pos)
        model = model.replace(body_pos=body_pos)
        data = set_state_forward(
            model, data, self._art_qposadr, self._art_qveladr, jnp.float32(-0.001)
        )
        return model, data

    def finalize_reset(
        self,
        model: mjx.Model,
        data: mjx.Data,
        reset_state: dict[str, jax.Array],
    ) -> tuple[mjx.Model, mjx.Data, dict[str, jax.Array]]:
        goal_pos = data.site_xpos[self._goal_press_site_id]
        handle_init_pos = self.get_obj_pos(data)
        reset_state = {
            **reset_state,
            "obj_init_pos": reset_state["box_pos"],
            "goal_pos": goal_pos,
            "handle_init_pos": handle_init_pos,
        }
        return model, data, reset_state

    def compute_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        del action
        obj = self.get_obj_pos(data)
        tcp = self._tcp_center(data)
        target = info["goal_pos"]
        target_to_obj = jnp.abs(obj[2] - target[2])
        target_to_obj_init = jnp.abs(info["handle_init_pos"][2] - target[2])
        in_place = reward_utils.tolerance(
            target_to_obj,
            bounds=(0.0, self.TARGET_RADIUS),
            margin=jnp.abs(target_to_obj_init - self.TARGET_RADIUS),
            sigmoid="long_tail",
        )
        handle_radius = 0.02
        tcp_to_obj = jnp.linalg.norm(obj - tcp)
        tcp_to_obj_init = jnp.linalg.norm(info["handle_init_pos"] - info["init_tcp"])
        reach = reward_utils.tolerance(
            tcp_to_obj,
            bounds=(0.0, handle_radius),
            margin=jnp.abs(tcp_to_obj_init - handle_radius),
            sigmoid="long_tail",
        )
        reward = reward_utils.hamacher_product(reach, in_place)
        reward = jnp.where(target_to_obj <= self.TARGET_RADIUS, 1.0, reward) * 10.0
        metrics = {
            "success": (target_to_obj <= self.TARGET_RADIUS).astype(jnp.float32),
            "near_object": (tcp_to_obj <= 0.05).astype(jnp.float32),
            "grasp_success": jnp.array(1.0),
            "grasp_reward": reach,
            "in_place_reward": in_place,
            "obj_to_target": target_to_obj,
        }
        return reward, metrics
