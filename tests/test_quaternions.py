"""Matrix-to-quaternion conversion gives SciPy's quaternion, sign included."""

import jax
import numpy as np
from scipy.spatial.transform import Rotation

from metaworld_mjx.envs._helpers import xmat_to_quat_xyzw


def test_matches_scipy_including_sign():
    rotations = Rotation.random(2000, random_state=0)
    # Also rotations near each branch of the conversion: about each axis by
    # nearly pi, where a component other than w is the largest.
    extra = Rotation.from_rotvec(
        np.concatenate([np.eye(3) * angle for angle in (3.0, 3.1, 3.14)])
    )
    matrices = np.concatenate([rotations.as_matrix(), extra.as_matrix()])
    ours = np.asarray(jax.vmap(xmat_to_quat_xyzw)(matrices.astype(np.float32)))
    theirs = Rotation.from_matrix(matrices).as_quat()
    np.testing.assert_allclose(ours, theirs, atol=2e-6)
