"""The benchmarks draw their tasks as Meta-World 3.0.0 does (metaworld/__init__.py).

- ML1 draws its test goals with ``seed + 1``: other goals than its train goals.
"""

import numpy as np
import pytest

from metaworld_mjx import mt_benchmarks as mb


@pytest.mark.parametrize("seed", [None, 3])
def test_ml1_tests_on_other_goals_than_it_trains_on(seed):
    """Catches meta-testing on the training goals: Meta-World draws ML1's test
    goals with seed + 1 (metaworld/__init__.py, ML1), unseeded draws when
    seed is None, so the two sets never share a goal."""
    benchmark = mb.ML1("reach-v3", seed=seed)
    train = {tuple(task.rand_vec) for task in benchmark.train_tasks}
    test = {tuple(task.rand_vec) for task in benchmark.test_tasks}
    assert len(train) == len(test) == 50
    assert not train & test


def test_ml1_draws_its_test_goals_with_the_next_seed():
    """Catches ML1's test goals drawn from another seed than Meta-World's
    seed + 1, which would change every published ML1 test set for a seed."""
    test = mb.ML1("reach-v3", seed=3).test_tasks
    next_train = mb.ML1("reach-v3", seed=4).train_tasks
    np.testing.assert_array_equal(
        mb.rand_vecs_for_env(test, "reach-v3"),
        mb.rand_vecs_for_env(next_train, "reach-v3"),
    )
