"""Simulator-free tests for the RoboDojo registry and planner helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cap_harness.contracts import JOINT_DIMENSIONS
from cap_harness.registry import ROBODOJO_PUBLIC_TOOL_NAMES
from cap_harness.robodojo.registry import (
    SEED_STRIDE,
    RoboDojoRegistryError,
    RoboDojoTaskRegistry,
    join_seed,
    split_seed,
)


def test_joint_dimension_registered() -> None:
    assert JOINT_DIMENSIONS["robodojo"] == 6


def test_public_tools_are_metadata_only() -> None:
    assert {
        "robodojo.get_task_metadata",
        "robodojo.get_controller_metadata",
    } == ROBODOJO_PUBLIC_TOOL_NAMES


@pytest.mark.parametrize(
    ("seed", "expected"), [(0, (0, 0)), (54, (0, 54)), (107, (1, 7)), (254, (2, 54))]
)
def test_seed_round_trip(seed: int, expected: tuple[int, int]) -> None:
    assert split_seed(seed) == expected
    assert join_seed(*expected) == seed


def test_seed_validation() -> None:
    with pytest.raises(ValueError):
        split_seed(-1)
    with pytest.raises(ValueError):
        join_seed(0, SEED_STRIDE)


def test_resolve_forms() -> None:
    registry = RoboDojoTaskRegistry()
    task = registry.resolve("insert_tubes")
    assert registry.resolve("insert_tubes:0") is task
    assert registry.resolve(("insert_tubes", 0)) is task
    assert task.horizon == 500
    assert task.arms == ("primary", "secondary")
    with pytest.raises(RoboDojoRegistryError):
        registry.resolve("insert_tubes:1")
    with pytest.raises(RoboDojoRegistryError):
        registry.resolve("stack_bowls")


def test_layout_ids_from_disk(tmp_path: Path) -> None:
    registry = RoboDojoTaskRegistry()
    task = registry.resolve("insert_tubes")
    folder = registry.layout_directory(task, 1, tmp_path)
    folder.mkdir(parents=True)
    for index in (0, 1, 2, 10):
        (folder / f"insert_tubes_{index}.json").write_text("{}")
    (folder / "insert_key_0.json").write_text("{}")
    assert registry.layout_ids(task, 1, tmp_path) == (0, 1, 2, 10)
    assert registry.seeds(task, 1, tmp_path) == (100, 101, 102, 110)
    assert registry.layout_ids(task, 2, tmp_path) == ()


def test_resample_keeps_last_waypoint() -> None:
    from cap_harness.robodojo.planning import resample

    path = np.arange(25 * 6, dtype=np.float64).reshape(25, 6)
    out = resample(path, 0.004, 0.04)
    assert out.shape == (3, 6)
    np.testing.assert_array_equal(out[-1], path[-1])
    np.testing.assert_array_equal(out[0], path[9])
    single = resample(path[:1], 0.004, 0.04)
    np.testing.assert_array_equal(single, path[:1])
