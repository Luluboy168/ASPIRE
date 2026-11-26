"""In-process cuRobo planning through RoboDojo's own ``CuroboPlanner`` for the ARX X5.

RoboDojo already builds and warms one cuRobo motion planner and IK solver for the X5 when its
environment starts (``RobotManager._setup_planner``). Both arms share it: a target pose is
mapped into an arm's base frame through that arm's ``entity_origin_pose``. This module adapts
it to the harness provider protocols.

Collision model: RoboDojo's planner knows the robot's self-collision spheres and a table slab
only. It does not see the task objects, and two arms planned one after the other do not see
each other, so trajectories are reported with ``collision_aware=False``.

Timing: cuRobo interpolates at the physics step (0.004 s); trajectories are resampled to the
harness control period (0.04 s), always keeping the final waypoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re
from typing import Any

import numpy as np

from cap_harness.contracts import (
    IKResult,
    PlanningScene,
    PlanResult,
    Pose,
    RobotPlanningContext,
    RobotState,
    SynchronizedPlanResult,
    SynchronizedTrajectory,
    Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode

PLANNER_NAME = "curobo_robodojo"
JOINT_DIMENSION = 6
X5_JOINT_LIMITS = (
    (-3.14, 2.618),
    (-0.05, 3.50),
    (-0.10, 3.20),
    (-1.60, 1.55),
    (-1.57, 1.57),
    (-2.00, 2.00),
)
"""ARX X5 joint ranges (ARX5 SDK). RoboDojo's URDF and USD declare +-10 rad for joints 1-5, so
cuRobo would happily return configurations the simulated arm cannot reach: measured, a 5 cm
descent from reset asked joint3 for -0.28 rad while the arm stalls at -0.04 against its own link
at full effort. The simulator stops agree with these ranges (joint3 >= -0.04, joint5 +-1.56)."""


START_CLAMP_RAD = 0.05
START_INSET_RAD = 0.01


def clamp_start(joints: np.ndarray) -> np.ndarray:
    """Measured joints moved just inside :data:`X5_JOINT_LIMITS` when at or slightly past a limit.

    The simulated joints are not limited (the USD says +/-10 rad), so contact can push a joint a
    few mrad past the real X5 limit (measured: joint4 = 1.5523 > 1.55 after seating a tube).
    cuRobo rejects a start state that is past *or exactly on* a limit (measured: 1.55 fails,
    1.545 plans), so every later plan for that arm would fail. Joints within
    :data:`START_CLAMP_RAD` outside or :data:`START_INSET_RAD` inside a limit are set to
    ``limit -/+ START_INSET_RAD``; larger overshoots are left alone so a genuinely invalid state
    still fails loudly.
    """
    q = np.asarray(joints, dtype=np.float64).copy()
    for index, (low, high) in enumerate(X5_JOINT_LIMITS):
        if low - START_CLAMP_RAD <= q[index] < low + START_INSET_RAD:
            q[index] = low + START_INSET_RAD
        elif high - START_INSET_RAD < q[index] <= high + START_CLAMP_RAD:
            q[index] = high - START_INSET_RAD
    return q


def limited_planner_config(source_yml: str | Path, output_dir: str | Path) -> Path:
    """Copy RoboDojo's X5 cuRobo yml and URDF with :data:`X5_JOINT_LIMITS` written in.

    Meshes still resolve through the original ``asset_root_path``; RoboDojo's files are untouched.
    """
    import yaml

    source_yml = Path(source_yml)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(source_yml.read_text(encoding="utf-8"))
    kinematics = config["robot_cfg"]["kinematics"]
    urdf_text = Path(kinematics["urdf_path"]).read_text(encoding="utf-8")
    for index, (low, high) in enumerate(X5_JOINT_LIMITS, start=1):
        pattern = re.compile(
            rf'(<joint name="joint{index}".*?<limit[^>]*?)lower="[^"]*"([^>]*?)upper="[^"]*"',
            re.DOTALL,
        )
        urdf_text, count = pattern.subn(rf'\g<1>lower="{low}"\g<2>upper="{high}"', urdf_text, 1)
        if count != 1:
            raise ValueError(
                f"could not rewrite the limits of joint{index} in {kinematics['urdf_path']}"
            )
    urdf_path = output_dir / "X5A_limited.urdf"
    urdf_path.write_text(urdf_text, encoding="utf-8")
    kinematics["urdf_path"] = str(urdf_path)
    yml_path = output_dir / "curobo_limited.yml"
    yml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return yml_path


def _pose_list(pose: Pose) -> list[float]:
    return [float(v) for v in pose.position] + [float(v) for v in pose.quaternion_wxyz]


def resample(path: np.ndarray, source_dt: float, target_dt: float) -> np.ndarray:
    """Keep every ``target_dt / source_dt``-th row of a dense path, always ending on its last."""
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or len(path) == 0:
        raise ValueError("path must be a non-empty 2-D array")
    stride = max(1, int(round(target_dt / source_dt)))
    indices = list(range(stride - 1, len(path), stride))
    if not indices or indices[-1] != len(path) - 1:
        indices.append(len(path) - 1)
    return path[indices].copy()


class RoboDojoCuroboPlanner:
    """IK, joint-space and pose planning on RoboDojo's warmed X5 cuRobo instance."""

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter
        self._planners: dict[str, Any] = {}

    # ------------------------------------------------------------------ native helpers
    def _native(self, arm: str) -> tuple[Any, Any]:
        """The arm's robot and a cuRobo planner built on the joint-limited X5 model.

        RoboDojo builds one planner per robot model at start-up; it is replaced (in RoboDojo's
        own tables too, so its ee-pose actions agree) by one whose URDF carries the real limits.
        """
        robot = self._adapter.native_robot(arm)
        planner = self._planners.get(robot.robot_name)
        if planner is None:
            # A reused environment (persistent run-batch worker) already carries the limited
            # planner from an earlier episode; building another would repeat cuRobo's warm-up.
            manager = self._adapter.native_env.robot_manager
            installed = getattr(manager, "_cap_harness_limited_planners", None)
            if installed is None:
                installed = {}
                manager._cap_harness_limited_planners = installed
            planner = installed.get(robot.robot_name)
            if planner is None:
                planner = self._build_limited_planner(robot)
                installed[robot.robot_name] = planner
            self._planners[robot.robot_name] = planner
        return robot, planner

    def _build_limited_planner(self, robot: Any) -> Any:
        import os

        from env.planner_manager.curobo_planner import CuroboPlanner

        manager = self._adapter.native_env.robot_manager
        cache = Path(
            os.environ.get(
                "CAP_HARNESS_ROBODOJO_CACHE",
                Path.home() / ".cache" / "cap-harness" / "robodojo",
            )
        )
        yml_path = limited_planner_config(robot.curobo_yml_path, cache / robot.robot_name)
        manager.planner.pop(robot.robot_name, None)
        manager.ik_solver.pop(robot.robot_name, None)
        planner = CuroboPlanner(
            robot_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            active_joints_name=robot.arm_joints_name,
            all_joints=robot.arm_joints_name,
            dt=manager.dt,
            yml_path=str(yml_path),
            table_height=0.74 - float(robot.entity_origin_pose[2]),
        )
        manager.planner[robot.robot_name] = planner
        manager.ik_solver[robot.robot_name] = planner
        return planner

    def _source_dt(self, planner: Any) -> float:
        dt = getattr(planner, "dt", None)
        if dt is None:
            dt = float(self._adapter.native_env.dt)
        return float(dt)

    @staticmethod
    def _validate(state: RobotState, target: Pose | np.ndarray, arm: str) -> ApiError | None:
        if not isinstance(state, RobotState):
            return ApiError(ErrorCode.INVALID_REQUEST, "robot_state is invalid")
        if arm not in state.joint_positions:
            return ApiError(ErrorCode.NOT_FOUND, f"unknown arm {arm!r}")
        if isinstance(target, Pose):
            if target.frame != state.base_frame:
                return ApiError(
                    ErrorCode.INVALID_REQUEST, "target pose and robot state frames do not match"
                )
            return None
        joints = np.asarray(target, dtype=np.float64)
        if joints.shape != (JOINT_DIMENSION,) or not np.all(np.isfinite(joints)):
            return ApiError(
                ErrorCode.INVALID_REQUEST,
                f"joint target must contain {JOINT_DIMENSION} finite values",
            )
        return None

    def _default_gripper(self, robot_state: RobotState, arm: str) -> float:
        """The last *commanded* jaw target, falling back to the measured one.

        A jaw stalled on a held object measures partly open; re-commanding that measured value
        removes the grip force (measured: a closed grasp reading 0.44 dropped to 0 N during the
        next motion and the tube stayed on the table).
        """
        commanded = getattr(self._adapter, "commanded_gripper", None)
        value = commanded(arm) if callable(commanded) else None
        return float(robot_state.gripper_positions[arm] if value is None else value)

    def _trajectory(
        self,
        robot_state: RobotState,
        waypoints: np.ndarray,
        arm: str,
        gripper_position: float | None,
        mode: str,
    ) -> Trajectory:
        gripper = (
            self._default_gripper(robot_state, arm)
            if gripper_position is None
            else gripper_position
        )
        waypoints = np.asarray(waypoints, dtype=np.float64)
        return Trajectory(
            joint_positions=waypoints,
            dt_s=self._adapter.control_period_s,
            joint_names=robot_state.joint_names[arm],
            planner=f"{PLANNER_NAME}_{mode}",
            collision_aware=False,
            expected_start=robot_state,
            arm=arm,
            gripper_positions=np.full(len(waypoints), float(gripper)),
            embodiment=robot_state.embodiment,
        )

    def nearest_equivalent(self, arm: str, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """``goal`` with each joint moved by whole turns to the in-limit value nearest ``start``.

        The X5's continuous-range joints let cuRobo answer with a configuration one full turn
        away (measured: joint1 = 6.2835 for a 5 cm descent from all-zero joints). That pose is
        the same, but driving there spins the arm through the scene.
        """
        low = np.array([limit[0] for limit in X5_JOINT_LIMITS])
        high = np.array([limit[1] for limit in X5_JOINT_LIMITS])
        start = np.asarray(start, dtype=np.float64)
        result = np.asarray(goal, dtype=np.float64).copy()
        for index in range(result.size):
            candidates = [
                result[index] + 2.0 * np.pi * turns
                for turns in (-2, -1, 0, 1, 2)
                if low[index] - 1e-6 <= result[index] + 2.0 * np.pi * turns <= high[index] + 1e-6
            ]
            if candidates:
                result[index] = min(candidates, key=lambda value: abs(value - start[index]))
        return result

    def _cspace_path(
        self, arm: str, start: np.ndarray, goal: np.ndarray
    ) -> tuple[np.ndarray | None, str]:
        _, planner = self._native(arm)
        try:
            result = planner.plan_joint(start, goal)
        except Exception as exc:
            return None, f"cuRobo joint-space planning raised {type(exc).__name__}: {exc}"
        if result.get("status") != "Success" or result.get("position") is None:
            return None, "cuRobo joint-space planning failed"
        dense = np.vstack([start[None, :], np.asarray(result["position"], dtype=np.float64)])
        return resample(dense, self._source_dt(planner), self._adapter.control_period_s), ""

    def _plan_pose_path(
        self, robot_state: RobotState, target: Pose, arm: str
    ) -> tuple[np.ndarray | None, str]:
        robot, planner = self._native(arm)
        start = clamp_start(robot_state.joint_positions[arm])
        try:
            result = planner.plan_path(
                start, _pose_list(target), real_robot_pose=list(robot.entity_origin_pose)
            )
        except Exception as exc:
            result = {"status": "Fail", "message": f"{type(exc).__name__}: {exc}"}
        if result.get("status") == "Success" and result.get("position") is not None:
            path = np.asarray(result["position"], dtype=np.float64)
            if float(np.max(np.abs(path[-1] - start))) <= np.pi:
                dense = np.vstack([start[None, :], path])
                return resample(dense, self._source_dt(planner), self._adapter.control_period_s), ""
            # The pose plan winds a joint by a full turn; drive to the equivalent goal instead.
            goal = self.nearest_equivalent(arm, start, path[-1])
            return self._cspace_path(arm, start, goal)
        # cuRobo's trajectory optimizer can fail where IK succeeds; fall back to IK + c-space.
        ik = self.solve_ik(target, robot_state, arm=arm)
        if not ik.ok or ik.joint_positions is None:
            return None, "cuRobo found no trajectory and no IK solution for the pose"
        return self._cspace_path(arm, start, ik.joint_positions)

    # ------------------------------------------------------------------ provider protocols
    def solve_ik(
        self, target_pose: Pose, robot_state: RobotState, *, arm: str = "primary"
    ) -> IKResult:
        arm = self._adapter.resolve_arm(arm)
        error = self._validate(robot_state, target_pose, arm)
        if error is not None:
            return IKResult(ok=False, arm=arm, error=error, embodiment=robot_state.embodiment)
        robot, planner = self._native(arm)
        seed = clamp_start(robot_state.joint_positions[arm])
        try:
            result = planner.solve_ik_to_joint(
                seed, _pose_list(target_pose), real_robot_pose=list(robot.entity_origin_pose)
            )
        except Exception as exc:
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=robot_state.embodiment,
                error=ApiError(
                    ErrorCode.IK_FAILED,
                    f"cuRobo IK raised {type(exc).__name__}: {exc}",
                    details={"provider": PLANNER_NAME},
                ),
            )
        if result.get("status") != "Success":
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=robot_state.embodiment,
                error=ApiError(
                    ErrorCode.IK_FAILED, "IK failed", details={"provider": PLANNER_NAME}
                ),
            )
        joints = np.asarray(result["joint_value"], dtype=np.float64).reshape(JOINT_DIMENSION)
        joints = self.nearest_equivalent(arm, seed, joints)
        return IKResult(
            ok=True,
            joint_positions=joints,
            arm=arm,
            embodiment=robot_state.embodiment,
            diagnostics={"provider": PLANNER_NAME, "self_collision_checked": True},
        )

    def plan_to_joints(
        self,
        robot_state: RobotState,
        target_joints: np.ndarray,
        *,
        arm: str = "primary",
        gripper_position: float | None = None,
        scene: PlanningScene | None = None,
        context: RobotPlanningContext | None = None,
        time_dilation_factor: float | None = None,
        interpolation_dt_s: float | None = None,
        maximum_trajectory_dt_s: float | None = None,
    ) -> PlanResult:
        arm = self._adapter.resolve_arm(arm)
        goal = np.asarray(target_joints, dtype=np.float64)
        error = self._validate(robot_state, goal, arm)
        if error is not None:
            return PlanResult(ok=False, error=error)
        start = clamp_start(robot_state.joint_positions[arm])
        waypoints, failure = self._cspace_path(
            arm, start, self.nearest_equivalent(arm, start, goal)
        )
        if waypoints is None:
            return PlanResult(
                ok=False,
                error=ApiError(
                    ErrorCode.PLANNING_FAILED, failure, details={"provider": PLANNER_NAME}
                ),
            )
        return PlanResult(
            ok=True,
            trajectory=self._trajectory(robot_state, waypoints, arm, gripper_position, "cspace"),
            diagnostics={
                "provider": PLANNER_NAME,
                "planning_mode": "cspace",
                "waypoints": len(waypoints),
            },
        )

    def plan_to_pose(
        self,
        robot_state: RobotState,
        target_pose: Pose,
        *,
        arm: str = "primary",
        gripper_position: float | None = None,
        scene: PlanningScene | None = None,
        context: RobotPlanningContext | None = None,
        time_dilation_factor: float | None = None,
        interpolation_dt_s: float | None = None,
        maximum_trajectory_dt_s: float | None = None,
    ) -> PlanResult:
        arm = self._adapter.resolve_arm(arm)
        error = self._validate(robot_state, target_pose, arm)
        if error is not None:
            return PlanResult(ok=False, error=error)
        waypoints, failure = self._plan_pose_path(robot_state, target_pose, arm)
        if waypoints is None:
            return PlanResult(
                ok=False,
                error=ApiError(
                    ErrorCode.PLANNING_FAILED, failure, details={"provider": PLANNER_NAME}
                ),
            )
        return PlanResult(
            ok=True,
            trajectory=self._trajectory(robot_state, waypoints, arm, gripper_position, "pose"),
            diagnostics={
                "provider": PLANNER_NAME,
                "planning_mode": "pose",
                "waypoints": len(waypoints),
            },
        )

    def plan_synchronized_motion(
        self,
        robot_state: RobotState,
        targets: Mapping[str, Pose],
        *,
        gripper_positions: Mapping[str, float] | None = None,
        scene: PlanningScene | None = None,
        context: RobotPlanningContext | None = None,
        time_dilation_factor: float | None = None,
        interpolation_dt_s: float | None = None,
        maximum_trajectory_dt_s: float | None = None,
    ) -> SynchronizedPlanResult:
        resolved = {self._adapter.resolve_arm(arm): pose for arm, pose in targets.items()}
        if set(resolved) != set(robot_state.arms):
            return SynchronizedPlanResult(
                ok=False,
                error=ApiError(ErrorCode.INVALID_REQUEST, "targets must name every robot arm"),
            )
        paths: dict[str, np.ndarray] = {}
        for arm, pose in resolved.items():
            if not isinstance(pose, Pose):
                return SynchronizedPlanResult(
                    ok=False,
                    error=ApiError(
                        ErrorCode.UNSUPPORTED, "synchronized planning requires pose targets"
                    ),
                )
            error = self._validate(robot_state, pose, arm)
            if error is not None:
                return SynchronizedPlanResult(ok=False, error=error)
            waypoints, failure = self._plan_pose_path(robot_state, pose, arm)
            if waypoints is None:
                return SynchronizedPlanResult(
                    ok=False,
                    error=ApiError(
                        ErrorCode.PLANNING_FAILED,
                        f"{arm}: {failure}",
                        details={"provider": PLANNER_NAME},
                    ),
                )
            paths[arm] = waypoints
        count = max(len(path) for path in paths.values())
        positions = {
            arm: np.vstack([path, np.repeat(path[-1:], count - len(path), axis=0)])
            for arm, path in paths.items()
        }
        if gripper_positions is not None:
            grippers = dict(gripper_positions)
        else:
            grippers = {arm: self._default_gripper(robot_state, arm) for arm in positions}
        trajectory = SynchronizedTrajectory(
            joint_positions=positions,
            dt_s=self._adapter.control_period_s,
            joint_names={arm: robot_state.joint_names[arm] for arm in positions},
            planner=PLANNER_NAME,
            collision_aware=False,
            expected_start=robot_state,
            gripper_positions={arm: np.full(count, float(grippers[arm])) for arm in positions},
            embodiment=robot_state.embodiment,
        )
        return SynchronizedPlanResult(
            ok=True,
            trajectory=trajectory,
            diagnostics={"provider": PLANNER_NAME, "waypoints": count},
        )


__all__ = ["PLANNER_NAME", "RoboDojoCuroboPlanner", "resample"]
