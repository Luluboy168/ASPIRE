"""RoboDojo (Isaac Lab, dual ARX X5) task registry.

Seeds map onto RoboDojo's saved evaluation layouts. RoboDojo stores, per task, one folder of
layouts for each evaluation seed (``Assets/Eval_Layout/RoboDojo/arx_x5/<eval_seed>/``), each
holding ``<task>_<layout_id>.json`` files. An ASPIRE seed encodes both numbers::

    seed = eval_seed * SEED_STRIDE + layout_id      # e.g. 0..54, 100..154, 200..254

so seed folder 0 can be used for development, folder 1 for unseen validation and folder 2 for
final held-out evaluation without the three ever overlapping.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import os
from pathlib import Path
import re

ROBODOJO_ARMS = ("primary", "secondary")
"""``primary`` is RoboDojo's ``left_arm`` (x = -0.3 m), ``secondary`` is ``right_arm``."""
ROBODOJO_NATIVE_ARMS = {"primary": "left", "secondary": "right"}
ROBODOJO_CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
ROBODOJO_NATIVE_CAMERAS = {
    "head": "cam_head",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
}
ROBODOJO_ENV_CONFIG = "arx_x5"
SEED_STRIDE = 100
BENCHMARK_NAME = "RoboDojo"


class RoboDojoRegistryError(KeyError):
    """Raised for unknown RoboDojo task references or seeds."""


def robodojo_root() -> Path:
    """The RoboDojo checkout: ``ROBODOJO_ROOT``, else ``../RoboDojo`` next to this repository."""
    configured = os.environ.get("ROBODOJO_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path(__file__).resolve().parents[3] / ".." / "RoboDojo").resolve()


def split_seed(seed: int) -> tuple[int, int]:
    """``(eval_seed, layout_id)`` for an ASPIRE seed."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return seed // SEED_STRIDE, seed % SEED_STRIDE


def join_seed(eval_seed: int, layout_id: int) -> int:
    if not 0 <= layout_id < SEED_STRIDE:
        raise ValueError(f"layout_id must be in [0, {SEED_STRIDE})")
    return eval_seed * SEED_STRIDE + layout_id


@dataclass(frozen=True, slots=True)
class RoboDojoTaskMetadata:
    """One supported RoboDojo task.

    ``horizon`` is RoboDojo's own ``step_lim``: the number of 25 Hz actions the official
    evaluation allows. The harness uses it as the default ``max_steps``.
    """

    task_name: str
    language: str
    horizon: int
    env_config: str = ROBODOJO_ENV_CONFIG
    camera_names: tuple[str, ...] = ROBODOJO_CAMERA_NAMES
    task_id: int = 0
    family: str = "robodojo"

    @property
    def suite_name(self) -> str:
        return self.task_name

    @property
    def task_ref(self) -> str:
        return f"{self.task_name}:{self.task_id}"

    @property
    def arms(self) -> tuple[str, ...]:
        return ROBODOJO_ARMS

    def to_manifest_record(self) -> dict[str, object]:
        """Program-visible task record (no scene state, no success predicate)."""
        return {
            "arms": self.arms,
            "camera_names": self.camera_names,
            "env_config": self.env_config,
            "family": self.family,
            "horizon": self.horizon,
            "language": self.language,
            "seed_stride": SEED_STRIDE,
            "suite_name": self.suite_name,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "task_ref": self.task_ref,
        }


ROBODOJO_TASKS: tuple[RoboDojoTaskMetadata, ...] = (
    RoboDojoTaskMetadata(
        task_name="insert_tubes",
        language="Insert the three tubes into the rack one by one.",
        horizon=500,
    ),
)


class RoboDojoTaskRegistry:
    """Resolve task references and enumerate the saved evaluation layouts on disk."""

    def __init__(self, tasks: Iterable[RoboDojoTaskMetadata] = ROBODOJO_TASKS) -> None:
        self._tasks = {task.task_name: task for task in tasks}
        if not self._tasks:
            raise ValueError("registry needs at least one task")

    @property
    def available_tasks(self) -> tuple[str, ...]:
        return tuple(self._tasks)

    def enumerate_tasks(self) -> tuple[RoboDojoTaskMetadata, ...]:
        return tuple(self._tasks.values())

    def resolve(
        self,
        task_ref: str | tuple[str, int] | RoboDojoTaskMetadata,
        task_id: int | None = None,
    ) -> RoboDojoTaskMetadata:
        if isinstance(task_ref, RoboDojoTaskMetadata):
            if task_ref.task_name not in self._tasks:
                raise RoboDojoRegistryError(task_ref.task_name)
            return task_ref
        if isinstance(task_ref, tuple):
            name, task_id = task_ref
        elif isinstance(task_ref, str) and ":" in task_ref:
            name, _, suffix = task_ref.partition(":")
            task_id = int(suffix)
        else:
            name = str(task_ref)
        if name not in self._tasks:
            raise RoboDojoRegistryError(name)
        if task_id not in (None, 0):
            raise RoboDojoRegistryError(f"each RoboDojo task has task_id 0, got {task_id}")
        return self._tasks[name]

    @staticmethod
    def layout_directory(
        metadata: RoboDojoTaskMetadata, eval_seed: int, root: Path | str | None = None
    ) -> Path:
        base = Path(root) if root is not None else robodojo_root()
        return (
            base / "Assets" / "Eval_Layout" / BENCHMARK_NAME / metadata.env_config / str(eval_seed)
        )

    def layout_ids(
        self, metadata: RoboDojoTaskMetadata, eval_seed: int, root: Path | str | None = None
    ) -> tuple[int, ...]:
        """Layout ids present on disk for one evaluation-seed folder.

        RoboDojo's ``SeedManager`` numbers layouts by their position in the sorted file list,
        and the files are named ``<task>_0..N-1``, so the file index and the id agree.
        """
        directory = self.layout_directory(metadata, eval_seed, root)
        pattern = re.compile(rf"^{re.escape(metadata.task_name)}_(\d+)\.json$")
        if not directory.is_dir():
            return ()
        ids = sorted(
            int(match.group(1))
            for path in directory.iterdir()
            if (match := pattern.match(path.name)) is not None
        )
        return tuple(ids)

    def seeds(
        self, metadata: RoboDojoTaskMetadata, eval_seed: int, root: Path | str | None = None
    ) -> tuple[int, ...]:
        return tuple(join_seed(eval_seed, i) for i in self.layout_ids(metadata, eval_seed, root))


__all__ = [
    "BENCHMARK_NAME",
    "ROBODOJO_ARMS",
    "ROBODOJO_CAMERA_NAMES",
    "ROBODOJO_ENV_CONFIG",
    "ROBODOJO_NATIVE_ARMS",
    "ROBODOJO_NATIVE_CAMERAS",
    "ROBODOJO_TASKS",
    "SEED_STRIDE",
    "RoboDojoRegistryError",
    "RoboDojoTaskMetadata",
    "RoboDojoTaskRegistry",
    "join_seed",
    "robodojo_root",
    "split_seed",
]
