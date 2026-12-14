"""tools/drift.py's summary of per-step gaps.

Contract (from the tool's docstring): step 1 is the observation after the
first action; the gap at a checkpoint step is read at that step; the first
step above a threshold is the first whose gap is strictly larger, or None
(never); an episode that never passes counts as later than any that does,
so the median is None when most episodes never pass. Expected values are
worked out by hand from that contract.
"""

import numpy as np

from drift import summarise


def gaps_with_objects(rows: list[list[float]]) -> dict[str, np.ndarray]:
    objects = np.asarray(rows, dtype=np.float64)
    zeros = np.zeros_like(objects)
    return {
        "hand": zeros,
        "gripper": zeros,
        "objects": objects,
        "object_positions": objects,
    }


def test_steps_are_counted_from_one():
    """Catches an off-by-one: reporting the 0-based index of the first gap
    above 1 mm (1 instead of 2), or reading checkpoint step 1 at the reset
    instead of after the first action."""
    # Episode 0 passes 1 mm at its 2nd step and 1 cm at its 3rd; episode 1
    # passes 1 mm at its 3rd step only.
    summary = summarise(
        gaps_with_objects([[0.0, 0.002, 0.02], [0.0005, 0.0009, 0.005]])
    )

    first = summary["first_object_step_above"]
    assert first["1mm"]["per_episode"] == [2, 3]
    assert first["1mm"]["earliest"] == 2
    assert first["1cm"]["per_episode"] == [3, None]
    assert summary["gap"]["1"]["objects"] == {"median": 0.00025, "max": 0.0005}
    # Only checkpoints within the 3 steps: 10, 50, 100 and 500 are left out.
    assert list(summary["gap"]) == ["1"]


def test_a_gap_equal_to_the_threshold_has_not_passed_it():
    """Catches `>=` for `>`: a gap of exactly 1 cm reported as having passed
    "more than 1 cm"."""
    summary = summarise(gaps_with_objects([[0.01, 0.01, 0.0100001]]))

    assert summary["first_object_step_above"]["1cm"]["per_episode"] == [3]


def test_episodes_that_never_pass_count_in_the_median():
    """Catches dropping the episodes that never pass from the median, which
    would report the trajectories separating early (step 3) when most of
    them never do."""
    never_mostly = summarise(
        gaps_with_objects([[0.0, 0.0, 0.002], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    once_never = summarise(
        gaps_with_objects([[0.0, 0.0, 0.002], [0.0, 0.002, 0.002], [0.0, 0.0, 0.0]])
    )

    assert never_mostly["first_object_step_above"]["1mm"]["median"] is None
    assert never_mostly["first_object_step_above"]["1mm"]["earliest"] == 3
    # Sorted with never last: 2, 3, never; the median is 3.
    assert once_never["first_object_step_above"]["1mm"]["median"] == 3.0


def test_object_position_columns_are_metaworlds():
    """Catches PARTS["object_positions"] taking quaternion columns: Meta-World
    observes hand (3), gripper (1), then per object its position (3) and
    quaternion (4); the positions must equal its own _get_pos_objects()."""
    import metaworld.env_dict as env_dict

    from drift import PARTS

    env = env_dict.ALL_V3_ENVIRONMENTS["stick-pull-v3"]()  # two objects
    env._partially_observable = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._set_task_called = True
    env.seeded_rand_vec = True
    env.seed(0)
    env._freeze_rand_vec = False  # Meta-World's benchmark draw, then frozen
    env.reset()
    env._freeze_rand_vec = True
    obs, _ = env.reset()
    positions = np.asarray(env._get_pos_objects(), dtype=np.float64)
    np.testing.assert_allclose(obs[PARTS["object_positions"]], positions, atol=1e-12)


def test_thresholds_read_object_positions_not_quaternions():
    """Catches the first-step threshold applied to the objects part, whose
    quaternion columns can jump by 2 (a sign flip) with no motion at all."""
    quaternions_jump = np.array([[0.0, 2.0, 2.0]])
    still = np.zeros((1, 3))
    summary = summarise(
        {
            "hand": still,
            "gripper": still,
            "objects": quaternions_jump,
            "object_positions": still,
        }
    )

    assert summary["first_object_step_above"]["1mm"]["per_episode"] == [None]


def test_checkpoint_gap_is_the_median_over_episodes():
    """Catches the mean for the median: one episode out of three far off
    moves the mean (0.003) but not the median (0)."""
    summary = summarise(gaps_with_objects([[0.0], [0.0], [0.009]]))

    assert summary["gap"]["1"]["objects"]["median"] == 0.0
    assert summary["gap"]["1"]["objects"]["max"] == 0.009
