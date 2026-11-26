"""A small stand-in for RoboDojo's ``EvalEnv`` (dual ARX X5) for simulator-free adapter tests.

It exposes exactly the native surface ``RoboDojoAdapter`` reads. Joints follow commanded
targets by ``joint_gain`` per ``take_action`` (1.0 = instantly, 0.0 = never), grippers move at
most ``gripper_rate`` of their stroke per call, and the episode bookkeeping mirrors RoboDojo's
``take_action``/``is_episode_end``: actions are ignored once ``end_flag`` is set or
``take_action_cnt == step_lim``; reaching ``step_lim`` without success sets ``end_flag`` and
clears ``success``.
"""

from __future__ import annotations

from collections.abc import Callable
import sys
import types
from typing import Any

import numpy as np

ARM_NAMES = ("left", "right")
GRIPPER_SCALE = (-0.01, 0.044)
JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))
ENV_ORIGIN = np.array([10.0, -5.0, 0.0])
CAMERA_NAMES = ("cam_head", "cam_left_wrist", "cam_right_wrist")
INITIAL_JOINTS = {
    "left": np.array([0.0, 0.1, 0.2, 0.0, 0.0, 0.0]),
    "right": np.array([0.0, 0.3, 0.4, 0.0, 0.0, 0.0]),
}
IMAGE_HEIGHT = 6
IMAGE_WIDTH = 8


class FakeUnStableError(Exception):
    """Stands in for ``utils.cluttered_generator.UnStableError``."""


def install_fake_cluttered_generator(monkeypatch: Any) -> type[Exception]:
    """Provide ``utils.cluttered_generator.UnStableError`` for the lifetime of a test."""
    utils = types.ModuleType("utils")
    generator = types.ModuleType("utils.cluttered_generator")
    generator.UnStableError = FakeUnStableError  # type: ignore[attr-defined]
    utils.cluttered_generator = generator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "utils", utils)
    monkeypatch.setitem(sys.modules, "utils.cluttered_generator", generator)
    return FakeUnStableError


class FakeTensor:
    """Torch-like wrapper: the adapter calls ``detach().cpu()`` before ``np.asarray``."""

    def __init__(self, value: Any) -> None:
        self._value = np.asarray(value)

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def __getitem__(self, index: Any) -> FakeTensor:
        return FakeTensor(self._value[index])

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._value, dtype=dtype)


class FakeArticulation:
    def __init__(self, joint_velocity: np.ndarray) -> None:
        self.data = types.SimpleNamespace(joint_vel=FakeTensor(joint_velocity[None, :]))


class FakeRobot:
    robot_name = "x5"
    ee_link_name = "link6"
    arm_joints_name = JOINT_NAMES
    gripper_scale = list(GRIPPER_SCALE)

    def __init__(self, native_arm: str) -> None:
        self.native_arm = native_arm
        self.arm_joint_indices = [2, 3, 4, 5, 6, 7]
        self.gripper_move: dict[str, Any] = {"sign": 1}
        x = -0.3 if native_arm == "left" else 0.3
        self.entity_origin_pose = [x, 0.0, 0.74, 1.0, 0.0, 0.0, 0.0]
        self.joints = INITIAL_JOINTS[native_arm].copy()
        self.gripper_native = GRIPPER_SCALE[1]  # fully open
        self.gripper_floor_fraction = 0.0  # a held object stalls the jaw above this stroke
        self.endpose_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        # joint_vel has 8 entries: 2 non-arm joints, 6 arm joints (indices 2..7).
        self.velocity = np.concatenate([[9.0, 9.0], 0.01 * np.arange(1, 7)])

    @property
    def open_fraction(self) -> float:
        low, high = GRIPPER_SCALE
        fraction = (self.gripper_native - low) / (high - low)
        return fraction if self.gripper_move["sign"] == 1 else 1.0 - fraction

    def set_open_fraction(self, fraction: float) -> None:
        low, high = GRIPPER_SCALE
        if self.gripper_move["sign"] != 1:
            fraction = 1.0 - fraction
        self.gripper_native = low + fraction * (high - low)


class FakeRobotManager:
    def __init__(self, robots: list[FakeRobot]) -> None:
        self.robots = robots
        self.robot_list = list(robots)
        self.robot_key = [FakeArticulation(r.velocity) for r in robots]
        self.scene = types.SimpleNamespace(env_origins=FakeTensor(ENV_ORIGIN[None, :]))
        self.planner: dict[str, Any] = {}
        self.ik_solver: dict[str, Any] = {}
        self.dt = 0.004

    def get_robot_by_arm_name(self, name: str) -> FakeRobot:
        for robot in self.robots:
            if f"{robot.native_arm}_arm" == name:
                return robot
        raise KeyError(name)

    def get_joint(self, robot: FakeRobot, env_idx_list: list[int]) -> list[np.ndarray]:
        assert env_idx_list == [0]
        return [robot.joints.copy()]

    def get_end_effector_real_val(self, robot: FakeRobot, env_idx_list: list[int]) -> list[Any]:
        assert env_idx_list == [0]
        return [np.array([robot.gripper_native])]

    def get_real_endpose(
        self, robot: FakeRobot, env_idx_list: list[int], is_relative: bool = False
    ) -> list[np.ndarray]:
        assert env_idx_list == [0] and is_relative
        position = np.array([0.1 + robot.joints[0], 0.2 + robot.joints[1], 0.3])
        return [np.concatenate([position, robot.endpose_quaternion])]


class FakeObsManager:
    def __init__(self, env: FakeRoboDojoEnv) -> None:
        self._env = env
        self.collect_interval = 10
        self.instruction: Any = [["  Insert the tubes.  "]]
        self.render_calls = 0

    def render_for_capture(self) -> None:
        self.render_calls += 1

    def get_obs(self, env_idx_list: list[int]) -> list[dict[str, Any]]:
        assert env_idx_list == [0]
        depth = (
            self._env.depth_override
            if self._env.depth_override is not None
            else np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 0.75)
        )
        vision = {}
        for index, name in enumerate(CAMERA_NAMES):
            color = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 10 * (index + 1), dtype=np.uint8)
            vision[name] = {"color": color, "depth": np.array(depth, dtype=np.float64)}
        return [{"vision": vision}]


class _FakeCamera:
    def __init__(self, index: int) -> None:
        self.index = index

    def get_world_pose(self, camera_axes: str = "usd") -> tuple[FakeTensor, FakeTensor]:
        assert camera_axes == "ros"
        position = ENV_ORIGIN + np.array([0.1 * self.index, 0.2, 1.0 + self.index])
        return FakeTensor(position), FakeTensor([0.5, 0.0, 0.0, 0.5])  # un-normalised on purpose


class FakeCameraManager:
    def __init__(self) -> None:
        self.camera_names = [list(CAMERA_NAMES)]
        self.cameras = [[_FakeCamera(i) for i in range(len(CAMERA_NAMES))]]

    @staticmethod
    def get_camera_intrinsics(index: int, env_idx: int) -> np.ndarray:
        assert env_idx == 0
        return np.array([[300.0 + index, 0, 4.0], [0, 300.0 + index, 3.0], [0, 0, 1.0]])


class FakeRewardManager:
    def get_score(self) -> list[float]:
        return [42.0]


class FakeRoboDojoEnv:
    """Scriptable native environment.

    ``success_at`` / ``failure_at`` end the episode when ``take_action_cnt`` reaches them;
    ``success_fn(env)`` ends it with success as soon as it returns True after an action.
    """

    def __init__(
        self,
        task_name: str = "insert_tubes",
        eval_seed: int = 0,
        *,
        joint_gain: float = 1.0,
        gripper_rate: float = 0.2,
        success_at: int | None = None,
        failure_at: int | None = None,
        success_fn: Callable[[FakeRoboDojoEnv], bool] | None = None,
        invalid_at_reset: bool = False,
        reset_error: Exception | None = None,
    ) -> None:
        self.task_name = task_name
        self.eval_seed = eval_seed
        self.joint_gain = joint_gain
        self.gripper_rate = gripper_rate
        self.success_at = success_at
        self.failure_at = failure_at
        self.success_fn = success_fn
        self.invalid_at_reset = invalid_at_reset
        self.reset_error = reset_error
        self.depth_override: np.ndarray | None = None
        self.take_action_error: Exception | None = None
        self.dt = 0.004
        self.step_lim = 0
        self.end_flag = [False]
        self.success = [True]  # RoboDojo: True means "not failed yet"
        self.take_action_cnt = [0]
        self.robots = {arm: FakeRobot(arm) for arm in ARM_NAMES}
        self.robot_manager = FakeRobotManager(list(self.robots.values()))
        self.obs_manager = FakeObsManager(self)
        self.camera_manager = FakeCameraManager()
        self.reward_manager = FakeRewardManager()
        self.reset_calls: list[list[int]] = []
        self.run_reward_calls = 0
        self.get_score_calls = 0
        self.take_action_calls: list[dict[str, np.ndarray]] = []
        self.closed = 0

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: list[int]) -> None:
        self.reset_calls.append(list(seed))
        if self.reset_error is not None:
            raise self.reset_error
        self.end_flag = [self.invalid_at_reset]
        self.success = [True]
        self.take_action_cnt = [0]

    def run_reward(self) -> None:
        self.run_reward_calls += 1

    def get_score(self) -> None:
        self.get_score_calls += 1

    def gen_detailed_instruction(self, index: int) -> str:
        return f"detailed instruction {index}"

    def close(self) -> None:
        self.closed += 1

    # ------------------------------------------------------------------ stepping
    def take_action(self, action: dict[str, np.ndarray]) -> None:
        self.take_action_calls.append({k: np.array(v, copy=True) for k, v in action.items()})
        if self.take_action_error is not None:
            raise self.take_action_error
        if self.end_flag[0] or self.take_action_cnt[0] == self.step_lim:
            return
        for arm, robot in self.robots.items():
            target = np.asarray(action[f"{arm}_arm_joint_state"], dtype=np.float64)
            assert target.shape == (6,)
            robot.joints = robot.joints + self.joint_gain * (target - robot.joints)
            wanted = float(np.asarray(action[f"{arm}_ee_joint_state"], dtype=np.float64)[0])
            current = robot.open_fraction
            step = np.clip(wanted - current, -self.gripper_rate, self.gripper_rate)
            robot.set_open_fraction(max(float(current + step), robot.gripper_floor_fraction))
        self.take_action_cnt[0] += 1
        self._update_episode_end()

    def _update_episode_end(self) -> None:
        count = self.take_action_cnt[0]
        if (self.success_at is not None and count >= self.success_at) or (
            self.success_fn is not None and self.success_fn(self)
        ):
            self.end_flag[0] = True
            self.success[0] = True
        elif (self.failure_at is not None and count >= self.failure_at) or count >= self.step_lim:
            self.end_flag[0] = True
            self.success[0] = False

    # ------------------------------------------------------------------ test helpers
    def joints(self, arm: str) -> np.ndarray:
        return self.robots[arm].joints.copy()


class FakeEnvFactory:
    """``env_factory`` that records its calls and returns one :class:`FakeRoboDojoEnv`."""

    def __init__(self, **env_kwargs: Any) -> None:
        self.env_kwargs = env_kwargs
        self.calls: list[tuple[str, int]] = []
        self.env: FakeRoboDojoEnv | None = None

    def __call__(self, task_name: str, eval_seed: int) -> FakeRoboDojoEnv:
        self.calls.append((task_name, eval_seed))
        self.env = FakeRoboDojoEnv(task_name, eval_seed, **self.env_kwargs)
        return self.env
