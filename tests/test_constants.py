"""The port's per-task constants are Meta-World's.

Contract (Meta-World 3.1.2, ``metaworld/sawyer_xyz_env.py`` and each task's
``__init__``): the hand's start (``hand_init_pos``), the mocap's clip bounds
(``mocap_low``, ``mocap_high``), the observation's hand bounds
(``_HAND_SPACE``), the action's scale (``action_scale``, 1/100), the frame
skip (5), the horizon (``max_path_length``, 500), the physics timestep, the
hand's 50 settling steps at reset (``_reset_hand``'s default) and the mocap's
orientation (``[1, 0, 1, 0]``, written by ``set_xyz_action`` and
``_reset_hand``). The port computes in float32: its values are Meta-World's
rounded to float32, exactly. These are read nowhere else as a whole: a
start or bound copied wrong for one task moves its hand by centimetres
before any physics runs, and a wrong scale, skip or timestep changes every
step.
"""

import inspect

import numpy as np
import pytest
from metaworld.env_dict import ALL_V3_ENVIRONMENTS

from metaworld_mjx import make
from metaworld_mjx.envs.sawyer_xyz import HAND_SPACE_HIGH, HAND_SPACE_LOW, MOCAP_QUAT


def _float32(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).astype(np.float32)


@pytest.mark.parametrize("task", sorted(ALL_V3_ENVIRONMENTS))
def test_hand_mocap_and_timing_constants_are_metaworlds(task):
    """A hand start or mocap bound copied wrong for one task, or a scale,
    frame skip, horizon, timestep or settling count off for all."""
    metaworld = ALL_V3_ENVIRONMENTS[task]()
    port = make(task)
    for name in ("hand_init_pos", "mocap_low", "mocap_high"):
        np.testing.assert_array_equal(
            np.asarray(getattr(port, name)()), _float32(getattr(metaworld, name)), name
        )
    np.testing.assert_array_equal(HAND_SPACE_LOW, _float32(metaworld._HAND_SPACE.low))
    np.testing.assert_array_equal(HAND_SPACE_HIGH, _float32(metaworld._HAND_SPACE.high))
    np.testing.assert_array_equal(MOCAP_QUAT, [1.0, 0.0, 1.0, 0.0])
    settle = inspect.signature(metaworld._reset_hand).parameters["steps"].default
    assert (
        port.config.action_scale,
        port.n_substeps,
        port.config.max_path_length,
        port.mj_model.opt.timestep,
        port.dt,
        port.config.hand_reset_steps,
    ) == (
        metaworld.action_scale,
        metaworld.frame_skip,
        metaworld.max_path_length,
        metaworld.model.opt.timestep,
        metaworld.dt,
        settle,
    )
