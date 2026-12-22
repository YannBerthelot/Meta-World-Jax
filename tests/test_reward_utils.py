"""The JAX reward helpers give Meta-World's NumPy values."""

import jax
import numpy as np
import pytest
from metaworld.utils import reward_utils as reference

from metaworld_mjx.utils import reward as ours


@pytest.fixture(autouse=True)
def float64():
    # Meta-World computes in float64; only these tests switch JAX to it (the
    # physics, on MuJoCo Warp, is float32 only).
    with jax.enable_x64(True):
        yield


SIGMOIDS = [
    "gaussian",
    "hyperbolic",
    "long_tail",
    "reciprocal",
    "cosine",
    "linear",
    "quadratic",
    "tanh_squared",
]


@pytest.mark.parametrize("sigmoid", SIGMOIDS)
def test_tolerance(sigmoid):
    random = np.random.default_rng(0)
    for _ in range(300):
        low = random.uniform(-1, 1)
        bounds = (low, low + random.uniform(0, 1) * random.integers(0, 2))
        margin = random.uniform(0, 2) * random.integers(0, 2)
        x = random.uniform(-3, 3)
        value_at_margin = random.uniform(0.01, 0.99)
        if sigmoid in ("linear", "quadratic", "cosine") and margin == 0:
            continue
        expected = reference.tolerance(
            x,
            bounds=bounds,
            margin=margin,
            sigmoid=sigmoid,
            value_at_margin=value_at_margin,
        )
        got = ours.tolerance(
            x,
            bounds=bounds,
            margin=margin,
            sigmoid=sigmoid,
            value_at_margin=value_at_margin,
        )
        np.testing.assert_allclose(float(got), float(expected), atol=1e-12)


def test_hamacher_product():
    random = np.random.default_rng(1)
    for a, b in random.uniform(0, 1, size=(500, 2)).tolist() + [[1.0, 1.0], [0.0, 1.0]]:
        np.testing.assert_allclose(
            float(ours.hamacher_product(np.float64(a), np.float64(b))),
            reference.hamacher_product(a, b),
            atol=1e-12,
        )


def test_hamacher_product_of_zeros():
    # Both give 0. The port's helper takes arrays, as inside jit; given plain
    # Python floats it divides before jnp.where and raises ZeroDivisionError.
    zero = jax.numpy.asarray(0.0)
    assert reference.hamacher_product(0.0, 0.0) == 0
    assert float(ours.hamacher_product(zero, zero)) == 0.0


def test_rect_prism_tolerance():
    random = np.random.default_rng(2)
    for _ in range(300):
        zero, one = random.uniform(-1, 1, 3), random.uniform(-1, 1, 3)
        curr = random.uniform(-1.5, 1.5, 3)
        np.testing.assert_allclose(
            float(ours.rect_prism_tolerance(curr, zero, one)),
            reference.rect_prism_tolerance(curr, zero, one),
            atol=1e-12,
        )
