"""RoboDojo (Isaac Lab, dual ARX X5) support.

The adapter, planner and native bring-up import Isaac Sim, so they are exposed lazily: importing
this package for the registry never touches the simulator.
"""

from __future__ import annotations

from typing import Any

from cap_harness.robodojo.registry import (
    ROBODOJO_ARMS,
    ROBODOJO_CAMERA_NAMES,
    ROBODOJO_TASKS,
    SEED_STRIDE,
    RoboDojoRegistryError,
    RoboDojoTaskMetadata,
    RoboDojoTaskRegistry,
    join_seed,
    robodojo_root,
    split_seed,
)

_LAZY = {
    "BASE_FRAME": ("cap_harness.robodojo.adapter", "BASE_FRAME"),
    "RoboDojoAdapter": ("cap_harness.robodojo.adapter", "RoboDojoAdapter"),
    "RoboDojoCuroboPlanner": ("cap_harness.robodojo.planning", "RoboDojoCuroboPlanner"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        module_name, attribute = _LAZY[name]
        return getattr(importlib.import_module(module_name), attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BASE_FRAME",
    "ROBODOJO_ARMS",
    "ROBODOJO_CAMERA_NAMES",
    "ROBODOJO_TASKS",
    "SEED_STRIDE",
    "RoboDojoAdapter",
    "RoboDojoCuroboPlanner",
    "RoboDojoRegistryError",
    "RoboDojoTaskMetadata",
    "RoboDojoTaskRegistry",
    "join_seed",
    "robodojo_root",
    "split_seed",
]
