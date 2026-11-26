"""Simulator-free tests for the RoboDojo adapter and its cuRobo planner glue.

The native environment is replaced by ``tests/robodojo_fakes.py`` through the adapter's
``env_factory`` argument; nothing here imports Isaac Sim, Isaac Lab or RoboDojo.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from robodojo_fakes import (
    ENV_ORIGIN,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    INITIAL_JOINTS,
    JOINT_NAMES,
    FakeEnvFactory,
    FakeRoboDojoEnv,
    install_fake_cluttered_generator,
)

from cap_harness.contracts import (
    ArmCommand,
    Pose,
    RobotAction,
    RobotState,
    SynchronizedTrajectory,
    Trajectory,
)
from cap_harness.errors import ErrorCode
from cap_harness.robodojo import adapter as adapter_module
from cap_harness.robodojo.adapter import (
    GRIPPER_MAX_STEPS,
    GRIPPER_MIN_STEPS,
    TRAJECTORY_SETTLE_MAX_STEPS,
    RoboDojoAdapter,
)
from cap_harness.robodojo.planning import X5_JOINT_LIMITS, RoboDojoCuroboPlanner, resample

TASK = "insert_tubes"


@pytest.fixture(autouse=True)
def fake_cluttered_generator(monkeypatch: pytest.MonkeyPatch) -> type[Exception]:
    return install_fake_cluttered_generator(monkeypatch)


def make_adapter(
    *, horizon: int | None = None, seed: int = 0, **env_kwargs: Any
) -> tuple[RoboDojoAdapter, FakeRoboDojoEnv, FakeEnvFactory]:
    """A reset adapter bound to a fake environment."""
    factory = FakeEnvFactory(**env_kwargs)
    adapter = RoboDojoAdapter(env_factory=factory, horizon=horizon)
    adapter.reset(TASK, seed)
    assert factory.env is not None
    return adapter, factory.env, factory


def action(
    primary: np.ndarray | None = None,
    secondary: np.ndarray | None = None,
    *,
    gripper: float | None = None,
) -> RobotAction:
    commands = {}
    for arm, target in (("primary", primary), ("secondary", secondary)):
        if target is not None:
            commands[arm] = ArmCommand("joint_position", target, gripper, embodiment="robodojo")
    return RobotAction(commands)


def hold_target(adapter: RoboDojoAdapter, arm: str) -> np.ndarray:
    return adapter._q_target[arm].copy()


# ---------------------------------------------------------------------------- reset
def test_reset_observation_layout() -> None:
    adapter, _, _ = make_adapter()
    observation = adapter.get_observation()
    assert set(observation.cameras) == {"head", "left_wrist", "right_wrist"}
    for index, name in enumerate(("head", "left_wrist", "right_wrist")):
        camera = observation.cameras[name]
        assert camera.rgb.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
        assert camera.rgb.dtype == np.uint8
        assert camera.depth_m.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)
        np.testing.assert_allclose(camera.depth_m, 0.75)
        assert camera.intrinsics.shape == (3, 3)
        assert camera.intrinsics[0, 0] == pytest.approx(300.0 + index)
        assert camera.frame == f"camera/{name}"
        assert camera.camera_pose.frame == "world"
        # The env origin is subtracted from the native world pose.
        np.testing.assert_allclose(
            camera.camera_pose.position, [0.1 * index, 0.2, 1.0 + index], atol=1e-12
        )
        np.testing.assert_allclose(np.linalg.norm(camera.camera_pose.quaternion_wxyz), 1.0)


def test_reset_robot_state_and_context() -> None:
    adapter, env, _ = make_adapter()
    state = adapter.get_observation().robot_state
    assert state.embodiment == "robodojo"
    assert state.arms == ("primary", "secondary")
    assert state.base_frame == "world"
    # primary is RoboDojo's left arm, secondary its right arm.
    np.testing.assert_allclose(state.joint_positions["primary"], INITIAL_JOINTS["left"])
    np.testing.assert_allclose(state.joint_positions["secondary"], INITIAL_JOINTS["right"])
    for arm in ("primary", "secondary"):
        assert state.joint_positions[arm].shape == (6,)
        assert tuple(state.joint_names[arm]) == JOINT_NAMES
        # Velocities come from the articulation, indexed by arm_joint_indices.
        np.testing.assert_allclose(state.joint_velocities[arm], 0.01 * np.arange(1, 7))
        assert state.gripper_positions[arm] == pytest.approx(1.0)
        assert state.end_effector_poses[arm].frame == "world"
    np.testing.assert_allclose(
        state.end_effector_poses["primary"].position, [0.1, 0.3, 0.3], atol=1e-12
    )
    context = adapter.get_task_context()
    assert context.language == "Insert the tubes."
    assert context.task_name == TASK
    assert context.metadata["layout_id"] == 0
    assert env.run_reward_calls == 1
    assert env.get_score_calls == 1
    assert adapter.native_score() == 42.0


def test_end_effector_quaternion_is_normalised_with_positive_w() -> None:
    adapter, env, _ = make_adapter()
    env.robots["left"].endpose_quaternion = np.array([-2.0, 0.0, 0.0, 0.0])
    pose = adapter.get_robot_state().end_effector_poses["primary"]
    np.testing.assert_allclose(pose.quaternion_wxyz, [1.0, 0.0, 0.0, 0.0])


def test_language_falls_back_to_registry() -> None:
    class NoInstructionFactory(FakeEnvFactory):
        def __call__(self, task_name: str, eval_seed: int) -> FakeRoboDojoEnv:
            env = super().__call__(task_name, eval_seed)
            env.obs_manager.instruction = []
            return env

    adapter = RoboDojoAdapter(env_factory=NoInstructionFactory())
    adapter.reset(TASK, 0)
    assert adapter.get_task_context().language == adapter.metadata.language


def test_seed_is_split_into_eval_seed_and_layout() -> None:
    adapter, env, factory = make_adapter(seed=107)
    assert factory.calls == [(TASK, 1)]
    assert env.reset_calls == [[7]]
    assert adapter.episode_seed == 107
    context = adapter.get_task_context()
    assert context.metadata["eval_seed"] == 1
    assert context.metadata["layout_id"] == 7
    assert adapter.get_task_metadata()["layout_id"] == 7


def test_reset_sets_step_limit_from_horizon_or_registry() -> None:
    _, env, _ = make_adapter(horizon=17)
    assert env.step_lim == 17
    _, env, _ = make_adapter()
    assert env.step_lim == 500
    with pytest.raises(ValueError):
        RoboDojoAdapter(horizon=0)


def test_invalid_layout_at_reset_raises() -> None:
    factory = FakeEnvFactory(invalid_at_reset=True)
    adapter = RoboDojoAdapter(env_factory=factory)
    with pytest.raises(RuntimeError, match="invalid at reset"):
        adapter.reset(TASK, 3)


def test_unstable_layout_raises_runtime_error(fake_cluttered_generator: type[Exception]) -> None:
    factory = FakeEnvFactory(reset_error=fake_cluttered_generator("wobbly"))
    adapter = RoboDojoAdapter(env_factory=factory)
    with pytest.raises(RuntimeError, match="settled unstably"):
        adapter.reset(TASK, 3)


def test_second_reset_with_other_seed_folder_needs_fresh_process() -> None:
    adapter, _, _ = make_adapter(seed=5)
    adapter.reset(TASK, 6)  # same seed folder: fine
    with pytest.raises(RuntimeError, match="fresh process"):
        adapter.reset(TASK, 105)


def test_methods_require_reset() -> None:
    adapter = RoboDojoAdapter(env_factory=FakeEnvFactory())
    with pytest.raises(RuntimeError):
        adapter.get_robot_state()
    with pytest.raises(RuntimeError):
        adapter.get_task_context()
    assert adapter.check_success() is False
    assert adapter.commanded_gripper("primary") is None


def test_close_is_idempotent_and_closes_env_once() -> None:
    adapter, env, _ = make_adapter()
    adapter.close()
    adapter.close()
    assert env.closed == 1
    with pytest.raises(RuntimeError):
        adapter.native_env  # noqa: B018


def test_control_frequency_from_dt_and_collect_interval() -> None:
    adapter, _, _ = make_adapter()
    assert adapter.control_frequency == pytest.approx(25.0)
    assert adapter.control_period_s == pytest.approx(0.04)


def test_observation_is_cached_within_a_step() -> None:
    adapter, env, _ = make_adapter()
    renders = env.obs_manager.render_calls
    adapter.get_observation()
    adapter.get_observation()
    assert env.obs_manager.render_calls == renders  # reset already rendered this step
    adapter.step(action(hold_target(adapter, "primary")))
    assert env.obs_manager.render_calls == renders + 1


# ---------------------------------------------------------------------------- depth
def test_depth_is_sanitised() -> None:
    adapter, env, _ = make_adapter()
    depth = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 0.5)
    depth[0, 0] = np.inf
    depth[0, 1] = np.nan
    depth[0, 2] = -1.0
    depth[0, 3] = -np.inf
    depth[0, 4] = 0.0
    env.depth_override = depth
    adapter._obs_cache = None
    observed = adapter.get_observation().cameras["head"].depth_m
    np.testing.assert_array_equal(observed[0, :5], 0.0)
    np.testing.assert_allclose(observed[0, 5:], 0.5)
    np.testing.assert_allclose(observed[1:], 0.5)
    assert np.all(np.isfinite(observed))


def test_depth_with_channel_axis_is_squeezed() -> None:
    adapter, env, _ = make_adapter()
    env.depth_override = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 1), 0.25)
    adapter._obs_cache = None
    depth = adapter.get_observation().cameras["head"].depth_m
    assert depth.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)
    np.testing.assert_allclose(depth, 0.25)


# ---------------------------------------------------------------------------- gripper normalisation
@pytest.mark.parametrize(
    ("native", "expected"), [(-0.01, 0.0), (0.044, 1.0), (0.017, 0.5), (-1.0, 0.0), (1.0, 1.0)]
)
def test_gripper_normalisation(native: float, expected: float) -> None:
    adapter, env, _ = make_adapter()
    env.robots["left"].gripper_native = native
    assert adapter._measured_gripper("primary") == pytest.approx(expected)
    assert adapter.get_robot_state().gripper_positions["primary"] == pytest.approx(expected)


@pytest.mark.parametrize(("native", "expected"), [(-0.01, 1.0), (0.044, 0.0), (0.017, 0.5)])
def test_gripper_normalisation_inverted_sign(native: float, expected: float) -> None:
    adapter, env, _ = make_adapter()
    env.robots["right"].gripper_move["sign"] = -1
    env.robots["right"].gripper_native = native
    assert adapter._measured_gripper("secondary") == pytest.approx(expected)
    # The other arm is unaffected.
    assert adapter._measured_gripper("primary") == pytest.approx(1.0)


# ---------------------------------------------------------------------------- step
def test_step_changes_only_commanded_arm() -> None:
    adapter, env, _ = make_adapter()
    secondary_before = env.joints("right")
    primary_target = INITIAL_JOINTS["left"] + 0.1
    result = adapter.step(action(primary=primary_target))
    assert result.ok
    np.testing.assert_allclose(env.joints("left"), primary_target)
    np.testing.assert_allclose(env.joints("right"), secondary_before)
    np.testing.assert_allclose(hold_target(adapter, "secondary"), secondary_before)
    # The next secondary-only command keeps the primary target.
    secondary_target = INITIAL_JOINTS["right"] - 0.2
    adapter.step(action(secondary=secondary_target))
    np.testing.assert_allclose(env.joints("left"), primary_target)
    np.testing.assert_allclose(env.joints("right"), secondary_target)


def test_native_action_dict_shape() -> None:
    adapter, env, _ = make_adapter()
    adapter.step(action(INITIAL_JOINTS["left"] + 0.1, gripper=0.5))
    sent = env.take_action_calls[-1]
    assert set(sent) == {
        "left_arm_joint_state",
        "left_ee_joint_state",
        "right_arm_joint_state",
        "right_ee_joint_state",
    }
    assert sent["left_arm_joint_state"].shape == (6,)
    assert sent["right_arm_joint_state"].shape == (6,)
    assert sent["left_ee_joint_state"].shape == (1,)
    assert sent["right_ee_joint_state"].shape == (1,)
    np.testing.assert_allclose(sent["left_arm_joint_state"], INITIAL_JOINTS["left"] + 0.1)
    np.testing.assert_allclose(sent["left_ee_joint_state"], [0.5])
    # The un-commanded arm keeps its reset-time gripper command (measured fully open).
    np.testing.assert_allclose(sent["right_ee_joint_state"], [1.0])
    np.testing.assert_allclose(sent["right_arm_joint_state"], INITIAL_JOINTS["right"])


def test_gripper_none_keeps_previous_command() -> None:
    adapter, env, _ = make_adapter()
    adapter.step(action(INITIAL_JOINTS["left"], gripper=0.3))
    assert adapter.commanded_gripper("primary") == pytest.approx(0.3)
    adapter.step(action(INITIAL_JOINTS["left"] + 0.05, gripper=None))
    assert adapter.commanded_gripper("primary") == pytest.approx(0.3)
    np.testing.assert_allclose(env.take_action_calls[-1]["left_ee_joint_state"], [0.3])
    assert adapter.commanded_gripper("left") == pytest.approx(0.3)  # alias


def test_step_result_hides_reward_but_native_step_reports_it() -> None:
    adapter, _, _ = make_adapter(success_at=2)
    first = adapter.native_step(action(INITIAL_JOINTS["left"]))
    assert first.reward == 0.0 and not first.terminated
    public = adapter.step(action(INITIAL_JOINTS["left"]))
    assert public.reward is None
    assert public.terminated
    assert public.diagnostics["step_index"] == 2
    assert public.diagnostics["control_period_s"] == pytest.approx(0.04)


def test_native_step_reward_on_success() -> None:
    adapter, _, _ = make_adapter(success_at=1)
    result = adapter.native_step(action(INITIAL_JOINTS["left"]))
    assert result.ok and result.terminated and not result.truncated
    assert result.reward == 1.0
    assert result.diagnostics["native_action_count"] == 1
    assert adapter.success_observed_step == 1
    assert adapter.compute_reward() == 1.0


def test_step_rejects_wrong_embodiment_and_unknown_arm() -> None:
    adapter, env, _ = make_adapter()
    wrong = RobotAction(
        {"primary": ArmCommand("joint_position", np.zeros(6), embodiment="yam_real")}
    )
    with pytest.raises(ValueError, match="embodiment"):
        adapter.step(wrong)
    unknown = RobotAction(
        {"tertiary": ArmCommand("joint_position", np.zeros(6), embodiment="robodojo")}
    )
    result = adapter.step(unknown)
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.NOT_FOUND
    assert env.take_action_calls == []


def test_native_exception_becomes_adapter_failed() -> None:
    adapter, env, _ = make_adapter()
    env.take_action_error = RuntimeError("physx exploded")
    result = adapter.step(action(INITIAL_JOINTS["left"]))
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.ADAPTER_FAILED
    assert adapter.current_time_s == 0.0  # a failed step is not counted


def test_failed_native_step_keeps_previous_commands() -> None:
    adapter, env, _ = make_adapter()
    before_q = hold_target(adapter, "primary")
    before_g = adapter.commanded_gripper("primary")
    env.take_action_error = RuntimeError("physx exploded")
    result = adapter.step(action(INITIAL_JOINTS["left"] + 0.3, gripper=0.0))
    assert not result.ok
    np.testing.assert_allclose(hold_target(adapter, "primary"), before_q)
    assert adapter.commanded_gripper("primary") == before_g


def test_motions_after_episode_end_report_zero_steps() -> None:
    adapter, _, _ = make_adapter(horizon=1)
    adapter.step(action(INITIAL_JOINTS["left"]))
    assert adapter.set_gripper(0.0, arm="primary").steps_executed == 0
    assert adapter.set_grippers({"primary": 1.0, "secondary": 1.0}).steps_executed == 0
    assert adapter.go_home().steps_executed == 0


# ---------------------------------------------------------------------------- episode flags
def test_success_terminates_and_latches() -> None:
    adapter, env, _ = make_adapter(success_at=2)
    assert adapter.check_success() is False
    first = adapter.step(action(INITIAL_JOINTS["left"]))
    assert not first.terminated and not first.truncated
    second = adapter.step(action(INITIAL_JOINTS["left"]))
    assert second.ok and second.terminated and not second.truncated
    assert adapter.check_success() is True
    assert adapter.success_observed_step == 2
    # Even if the native env later stops reporting success, the latch holds.
    env.success[0] = False
    assert adapter.check_success() is True
    assert adapter.compute_reward() == 1.0


def test_check_success_without_latch_reads_native_flags() -> None:
    adapter, env, _ = make_adapter()
    env.end_flag[0] = True  # native success without a step through the adapter
    assert adapter.check_success() is True
    env.success[0] = False
    assert adapter.check_success() is False


def test_failure_terminates_without_truncation() -> None:
    adapter, _, _ = make_adapter(failure_at=2)
    adapter.step(action(INITIAL_JOINTS["left"]))
    result = adapter.step(action(INITIAL_JOINTS["left"]))
    assert result.terminated and not result.truncated
    assert adapter.check_success() is False
    assert adapter.compute_reward() == 0.0


def test_step_limit_truncates() -> None:
    adapter, _, _ = make_adapter(horizon=3)
    results = [adapter.step(action(INITIAL_JOINTS["left"])) for _ in range(3)]
    assert [r.truncated for r in results] == [False, False, True]
    assert [r.terminated for r in results] == [False, False, False]
    assert adapter.check_success() is False


def test_ended_episode_ignores_further_steps() -> None:
    adapter, env, _ = make_adapter(horizon=2)
    adapter.step(action(INITIAL_JOINTS["left"]))
    adapter.step(action(INITIAL_JOINTS["left"]))
    calls = len(env.take_action_calls)
    elapsed = adapter.current_time_s
    renders = env.obs_manager.render_calls
    again = adapter.native_step(action(INITIAL_JOINTS["left"] + 0.1))
    assert again.ok and again.truncated and not again.terminated
    assert again.reward == 0.0
    assert again.diagnostics["episode_already_ended"] is True
    assert len(env.take_action_calls) == calls
    assert adapter.current_time_s == elapsed
    assert adapter.step(action(INITIAL_JOINTS["left"])).diagnostics["step_index"] == 2
    assert env.obs_manager.render_calls == renders  # cached observation reused
    assert len(env.take_action_calls) == calls


def test_ended_after_success_reports_latched_reward() -> None:
    adapter, env, _ = make_adapter(success_at=1)
    adapter.step(action(INITIAL_JOINTS["left"]))
    env.success[0] = False
    again = adapter.native_step(action(INITIAL_JOINTS["left"]))
    assert again.reward == 1.0 and again.terminated
    assert len(env.take_action_calls) == 1


# ---------------------------------------------------------------------------- trajectories
def make_trajectory(
    adapter: RoboDojoAdapter,
    waypoints: np.ndarray,
    *,
    arm: str = "primary",
    dt_s: float | None = None,
    expected_start: RobotState | None = None,
    grippers: np.ndarray | None = None,
) -> Trajectory:
    state = adapter.get_robot_state()
    return Trajectory(
        joint_positions=waypoints,
        dt_s=adapter.control_period_s if dt_s is None else dt_s,
        joint_names=state.joint_names[arm],
        planner="test",
        collision_aware=False,
        expected_start=expected_start or state,
        arm=arm,
        gripper_positions=grippers,
        embodiment="robodojo",
    )


def shifted_state(state: RobotState, arm: str, delta: float) -> RobotState:
    positions = {a: np.array(q) for a, q in state.joint_positions.items()}
    positions[arm] = positions[arm] + delta
    return dataclasses.replace(state, joint_positions=positions)


def test_execute_trajectory_runs_all_waypoints() -> None:
    adapter, env, _ = make_adapter()
    start = INITIAL_JOINTS["left"]
    waypoints = np.linspace(start, start + 0.3, 6)[1:]
    result = adapter.execute_trajectory(make_trajectory(adapter, waypoints))
    assert result.ok
    assert result.steps_executed == 5
    assert result.final_errors["primary"] <= 0.01
    np.testing.assert_allclose(env.joints("left"), waypoints[-1])
    assert len(env.take_action_calls) == 5


def test_execute_trajectory_applies_trajectory_gripper() -> None:
    adapter, env, _ = make_adapter()
    waypoints = np.tile(INITIAL_JOINTS["left"], (3, 1))
    grippers = np.array([0.9, 0.7, 0.5])
    adapter.execute_trajectory(make_trajectory(adapter, waypoints, grippers=grippers))
    sent = [call["left_ee_joint_state"][0] for call in env.take_action_calls]
    np.testing.assert_allclose(sent, grippers)


def test_execute_trajectory_settles_after_last_waypoint() -> None:
    adapter, _, _ = make_adapter(joint_gain=0.5)
    start = INITIAL_JOINTS["left"]
    waypoints = np.stack([start + 0.2, start + 0.4])
    result = adapter.execute_trajectory(make_trajectory(adapter, waypoints))
    assert result.ok
    assert 2 < result.steps_executed <= 2 + TRAJECTORY_SETTLE_MAX_STEPS
    assert result.final_errors["primary"] <= 0.01


def test_execute_trajectory_wrong_dt_raises() -> None:
    adapter, env, _ = make_adapter()
    trajectory = make_trajectory(
        adapter, np.tile(INITIAL_JOINTS["left"], (2, 1)), dt_s=adapter.control_period_s * 2
    )
    with pytest.raises(ValueError, match="dt_s"):
        adapter.execute_trajectory(trajectory)
    assert env.take_action_calls == []


def test_execute_trajectory_stale_start() -> None:
    adapter, env, _ = make_adapter()
    stale = shifted_state(adapter.get_robot_state(), "primary", 0.05)
    trajectory = make_trajectory(
        adapter, np.tile(INITIAL_JOINTS["left"], (3, 1)), expected_start=stale
    )
    result = adapter.execute_trajectory(trajectory)
    assert not result.ok
    assert result.steps_executed == 0
    assert result.error is not None and result.error.code == ErrorCode.STALE_PLAN
    assert result.final_errors["primary"] == pytest.approx(0.05)
    assert env.take_action_calls == []


def test_execute_trajectory_start_within_tolerance_is_accepted() -> None:
    adapter, _, _ = make_adapter()
    near = shifted_state(adapter.get_robot_state(), "primary", 0.015)
    result = adapter.execute_trajectory(
        make_trajectory(adapter, np.tile(INITIAL_JOINTS["left"], (2, 1)), expected_start=near)
    )
    assert result.ok


def test_execute_trajectory_timeout_when_arm_does_not_converge() -> None:
    adapter, _, _ = make_adapter(joint_gain=0.0)
    waypoints = np.tile(INITIAL_JOINTS["left"] + 0.3, (2, 1))
    result = adapter.execute_trajectory(make_trajectory(adapter, waypoints))
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.TIMEOUT
    assert result.steps_executed == 2 + TRAJECTORY_SETTLE_MAX_STEPS
    assert result.final_errors["primary"] == pytest.approx(0.3)


def test_execute_trajectory_reports_truncation_mid_motion() -> None:
    adapter, _, _ = make_adapter(horizon=2)
    start = INITIAL_JOINTS["left"]
    result = adapter.execute_trajectory(
        make_trajectory(adapter, np.linspace(start, start + 0.3, 6)[1:])
    )
    assert not result.ok and result.truncated and not result.terminated
    assert result.steps_executed == 2
    assert result.error is not None and result.error.code == ErrorCode.TRUNCATED


def test_execute_synchronized_trajectory_moves_both_arms() -> None:
    adapter, env, _ = make_adapter()
    state = adapter.get_robot_state()
    count = 4
    positions = {
        "primary": np.linspace(INITIAL_JOINTS["left"], INITIAL_JOINTS["left"] + 0.2, count + 1)[1:],
        "secondary": np.linspace(INITIAL_JOINTS["right"], INITIAL_JOINTS["right"] - 0.2, count + 1)[
            1:
        ],
    }
    trajectory = SynchronizedTrajectory(
        joint_positions=positions,
        dt_s=adapter.control_period_s,
        joint_names={arm: state.joint_names[arm] for arm in positions},
        planner="test",
        collision_aware=False,
        expected_start=state,
        embodiment="robodojo",
    )
    result = adapter.execute_trajectory(trajectory)
    assert result.ok and result.steps_executed == count
    np.testing.assert_allclose(env.joints("left"), positions["primary"][-1])
    np.testing.assert_allclose(env.joints("right"), positions["secondary"][-1])


# ---------------------------------------------------------------------------- grippers
def test_set_gripper_stops_when_target_reached() -> None:
    adapter, env, _ = make_adapter()
    result = adapter.set_gripper(0.0)
    assert result.ok
    # 20 % of the stroke per action: five actions to close fully.
    assert result.steps_executed == 5
    assert adapter._measured_gripper("primary") == pytest.approx(0.0, abs=1e-9)
    assert len(env.take_action_calls) == 5
    assert adapter.commanded_gripper("primary") == 0.0
    assert adapter.commanded_gripper("secondary") == pytest.approx(1.0)


def test_set_gripper_stops_on_stall() -> None:
    adapter, env, _ = make_adapter()
    env.robots["left"].gripper_floor_fraction = 0.44  # a held tube
    result = adapter.set_gripper(0.0, arm="left")
    assert result.ok
    assert GRIPPER_MIN_STEPS <= result.steps_executed < GRIPPER_MAX_STEPS
    assert result.steps_executed == 4
    assert adapter._measured_gripper("primary") == pytest.approx(0.44)
    # The commanded value stays at the request, not the stalled measurement.
    assert adapter.commanded_gripper("primary") == 0.0


def test_set_gripper_minimum_steps_when_already_at_target() -> None:
    adapter, _, _ = make_adapter()
    result = adapter.set_gripper(1.0)
    assert result.ok and result.steps_executed == GRIPPER_MIN_STEPS


def test_set_gripper_never_exceeds_ten_steps() -> None:
    adapter, env, _ = make_adapter(gripper_rate=0.01)
    result = adapter.set_gripper(0.0)
    assert result.steps_executed == GRIPPER_MAX_STEPS
    assert len(env.take_action_calls) == GRIPPER_MAX_STEPS


def test_set_gripper_only_commands_one_arm_and_keeps_joint_targets() -> None:
    adapter, env, _ = make_adapter()
    adapter.step(action(INITIAL_JOINTS["left"] + 0.1))
    before = hold_target(adapter, "primary")
    adapter.set_gripper(0.0, arm="right")
    np.testing.assert_allclose(hold_target(adapter, "primary"), before)
    assert adapter.commanded_gripper("secondary") == 0.0
    assert adapter.commanded_gripper("primary") == pytest.approx(1.0)
    assert env.robots["left"].open_fraction == pytest.approx(1.0)


def test_close_gripper_closes_requested_arm() -> None:
    adapter, _, _ = make_adapter()
    assert adapter.close_gripper(arm="secondary").ok
    assert adapter.commanded_gripper("secondary") == 0.0


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf"), "x"])
def test_set_gripper_validates_position(bad: object) -> None:
    adapter, env, _ = make_adapter()
    result = adapter.set_gripper(bad)  # type: ignore[arg-type]
    assert not result.ok and result.steps_executed == 0
    assert result.error is not None and result.error.code == ErrorCode.INVALID_REQUEST
    assert env.take_action_calls == []


def test_set_gripper_unknown_arm() -> None:
    adapter, _, _ = make_adapter()
    result = adapter.set_gripper(0.5, arm="tertiary")
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.NOT_FOUND


def test_set_gripper_reports_truncation() -> None:
    adapter, _, _ = make_adapter(horizon=2)
    result = adapter.set_gripper(0.0)
    assert not result.ok and result.truncated
    assert result.steps_executed == 2
    assert result.error is not None and result.error.code == ErrorCode.TRUNCATED


def test_set_grippers_requires_both_arms() -> None:
    adapter, env, _ = make_adapter()
    for positions in ({"primary": 0.5}, {"primary": 0.5, "secondary": 0.5, "extra": 1.0}):
        result = adapter.set_grippers(positions)
        assert not result.ok and result.steps_executed == 0
        assert result.error is not None and result.error.code == ErrorCode.INVALID_REQUEST
    assert env.take_action_calls == []


def test_set_grippers_rejects_out_of_range() -> None:
    adapter, env, _ = make_adapter()
    result = adapter.set_grippers({"primary": 0.5, "secondary": 2.0})
    assert not result.ok and result.steps_executed == 0
    assert env.take_action_calls == []


def test_set_grippers_takes_exactly_one_step() -> None:
    adapter, env, _ = make_adapter()
    target_before = hold_target(adapter, "primary")
    result = adapter.set_grippers({"primary": 0.2, "secondary": 0.6})
    assert result.ok and result.steps_executed == 1
    assert len(env.take_action_calls) == 1
    sent = env.take_action_calls[0]
    np.testing.assert_allclose(sent["left_ee_joint_state"], [0.2])
    np.testing.assert_allclose(sent["right_ee_joint_state"], [0.6])
    np.testing.assert_allclose(sent["left_arm_joint_state"], target_before)
    assert adapter.commanded_gripper("primary") == pytest.approx(0.2)
    assert adapter.commanded_gripper("secondary") == pytest.approx(0.6)


# ---------------------------------------------------------------------------- go_home
def home_success(env: FakeRoboDojoEnv) -> bool:
    return all(
        np.max(np.abs(env.joints(arm) - INITIAL_JOINTS[arm])) <= 0.001 for arm in ("left", "right")
    )


def test_go_home_returns_both_arms_and_keeps_gripper_command() -> None:
    adapter, env, _ = make_adapter()
    adapter.step(
        action(
            INITIAL_JOINTS["left"] + np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.0]),
            INITIAL_JOINTS["right"] - np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),
            gripper=0.4,
        )
    )
    calls = len(env.take_action_calls)
    result = adapter.go_home(arm="primary")
    assert result.ok and not result.terminated and not result.truncated
    assert result.steps_executed >= 6  # 0.3 rad at <= 0.05 rad per step
    np.testing.assert_allclose(env.joints("left"), INITIAL_JOINTS["left"], atol=1e-9)
    np.testing.assert_allclose(env.joints("right"), INITIAL_JOINTS["right"], atol=1e-9)
    assert adapter.commanded_gripper("primary") == pytest.approx(0.4)
    assert adapter.commanded_gripper("secondary") == pytest.approx(0.4)
    for call in env.take_action_calls[calls:]:
        np.testing.assert_allclose(call["left_ee_joint_state"], [0.4])
        np.testing.assert_allclose(call["right_ee_joint_state"], [0.4])


def test_go_home_waypoints_are_rate_limited() -> None:
    adapter, env, _ = make_adapter()
    adapter.step(action(INITIAL_JOINTS["left"] + 0.5))
    calls = len(env.take_action_calls)
    adapter.go_home()
    targets = [INITIAL_JOINTS["left"] + 0.5] + [
        call["left_arm_joint_state"] for call in env.take_action_calls[calls:]
    ]
    steps = [np.max(np.abs(b - a)) for a, b in zip(targets, targets[1:], strict=False)]
    assert max(steps) <= adapter_module.HOME_MAX_STEP_RAD + 1e-9


def test_go_home_when_already_home_takes_one_step() -> None:
    adapter, env, _ = make_adapter()
    result = adapter.go_home()
    assert result.ok and result.steps_executed == 1
    assert len(env.take_action_calls) == 1


def test_go_home_ok_when_task_succeeds_while_homing() -> None:
    adapter, env, _ = make_adapter(success_fn=home_success)
    # Moving away does not trigger success (the arms are not home).
    result = adapter.step(action(INITIAL_JOINTS["left"] + 0.3))
    assert not result.terminated
    homed = adapter.go_home()
    assert homed.ok
    assert env.end_flag[0] and adapter.check_success()
    assert adapter.success_observed_step == homed.steps_executed + 1


def test_go_home_reports_truncation() -> None:
    adapter, _, _ = make_adapter(horizon=3)
    adapter.step(action(INITIAL_JOINTS["left"] + 1.0))
    result = adapter.go_home()
    assert not result.ok and result.truncated
    assert result.error is not None and result.error.code == ErrorCode.TRUNCATED


def test_go_home_requires_reset() -> None:
    adapter = RoboDojoAdapter(env_factory=FakeEnvFactory())
    with pytest.raises(RuntimeError):
        adapter.go_home()


# ---------------------------------------------------------------------------- metadata
def test_controller_metadata() -> None:
    adapter, _, _ = make_adapter(horizon=123)
    metadata = adapter.get_controller_metadata()
    limits = np.asarray(X5_JOINT_LIMITS)
    assert metadata["action_dimension"] == 12
    np.testing.assert_allclose(metadata["action_lower_bounds"], np.tile(limits[:, 0], 2))
    np.testing.assert_allclose(metadata["action_upper_bounds"], np.tile(limits[:, 1], 2))
    assert metadata["control_frequency_hz"] == pytest.approx(25.0)
    assert metadata["control_period_s"] == pytest.approx(0.04)
    assert metadata["step_limit"] == 123
    assert metadata["arm_names"] == ("primary", "secondary")
    assert metadata["native_arm_names"] == {"primary": "left_arm", "secondary": "right_arm"}
    assert metadata["supported_action_modes"] == ("joint_position",)
    assert metadata["camera_names"] == ("head", "left_wrist", "right_wrist")


def test_task_metadata_is_public() -> None:
    adapter, _, _ = make_adapter(seed=204)
    record = adapter.get_task_metadata()
    assert record["seed"] == 204
    assert record["eval_seed"] == 2
    assert record["layout_id"] == 4
    assert record["language"] == "Insert the tubes."
    assert record["detailed_instruction"] == "detailed instruction 0"
    with pytest.raises(TypeError):
        record["seed"] = 1  # type: ignore[index]


def test_planning_context_and_base_transforms() -> None:
    adapter, _, _ = make_adapter()
    context = adapter.get_planning_context()
    assert context.embodiment == "robodojo"
    assert context.end_effector_links == {"primary": "link6", "secondary": "link6"}
    np.testing.assert_allclose(context.base_transforms["primary"][:3, 3], [-0.3, 0.0, 0.74])
    np.testing.assert_allclose(context.base_transforms["secondary"][:3, 3], [0.3, 0.0, 0.74])


def test_resolve_arm_aliases() -> None:
    adapter = RoboDojoAdapter(env_factory=FakeEnvFactory())
    assert adapter.resolve_arm("left") == "primary"
    assert adapter.resolve_arm("right") == "secondary"
    assert adapter.resolve_arm("primary") == "primary"
    assert adapter.embodiment == "robodojo"


def test_env_origin_matches_fake() -> None:
    adapter, _, _ = make_adapter()
    np.testing.assert_allclose(adapter._env_origin(), ENV_ORIGIN)


# ---------------------------------------------------------------------------- planner
def make_state(*, grippers: dict[str, float] | None = None) -> RobotState:
    grippers = grippers or {"primary": 0.7, "secondary": 0.8}
    pose = Pose(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), "world")
    return RobotState(
        joint_positions={"primary": np.zeros(6), "secondary": np.zeros(6)},
        joint_velocities={"primary": np.zeros(6), "secondary": np.zeros(6)},
        end_effector_poses={"primary": pose, "secondary": pose},
        gripper_positions=grippers,
        base_frame="world",
        joint_names={"primary": JOINT_NAMES, "secondary": JOINT_NAMES},
        embodiment="robodojo",
    )


class StubRobot:
    robot_name = "x5"
    entity_origin_pose = [0.0, 0.0, 0.74, 1.0, 0.0, 0.0, 0.0]


class StubAdapter:
    control_period_s = 0.04

    def __init__(self, commanded: dict[str, float | None] | None = None) -> None:
        self.commanded = commanded or {}

    def resolve_arm(self, arm: str) -> str:
        return {"left": "primary", "right": "secondary"}.get(arm, arm)

    def commanded_gripper(self, arm: str) -> float | None:
        return self.commanded.get(arm)

    def native_robot(self, arm: str) -> StubRobot:
        return StubRobot()


class BareAdapter(StubAdapter):
    """An adapter without ``commanded_gripper``."""

    commanded_gripper = None  # type: ignore[assignment]


class StubCuroboPlanner:
    dt = 0.004

    def __init__(self) -> None:
        self.joint_goals: list[np.ndarray] = []

    def plan_joint(self, start: np.ndarray, goal: np.ndarray) -> dict[str, Any]:
        self.joint_goals.append(np.asarray(goal))
        return {"status": "Success", "position": np.linspace(start, goal, 51)[1:]}

    def plan_path(
        self, start: np.ndarray, pose: list[float], real_robot_pose: Any
    ) -> dict[str, Any]:
        goal = np.array([0.4, 0.5, 0.6, 0.0, 0.0, 0.0])
        return {"status": "Success", "position": np.linspace(start, goal, 51)[1:]}

    def solve_ik_to_joint(self, seed: np.ndarray, pose: list[float], real_robot_pose: Any) -> dict:
        return {"status": "Success", "joint_value": np.array([2 * np.pi + 0.3, 0.5, 0, 0, 0, 0])}


def make_planner(adapter: StubAdapter) -> tuple[RoboDojoCuroboPlanner, StubCuroboPlanner]:
    planner = RoboDojoCuroboPlanner(adapter)
    stub = StubCuroboPlanner()
    planner._planners["x5"] = stub  # skip building cuRobo
    return planner, stub


TARGET_POSE = Pose(np.array([0.1, 0.2, 0.3]), np.array([1.0, 0.0, 0.0, 0.0]), "world")


def test_default_gripper_prefers_commanded_over_measured() -> None:
    planner, _ = make_planner(StubAdapter({"primary": 0.0}))
    state = make_state(grippers={"primary": 0.44, "secondary": 0.8})
    assert planner._default_gripper(state, "primary") == 0.0
    # No commanded value for this arm: fall back to the measurement.
    assert planner._default_gripper(state, "secondary") == pytest.approx(0.8)


def test_default_gripper_falls_back_without_adapter_support() -> None:
    state = make_state()
    planner, _ = make_planner(BareAdapter())
    assert planner._default_gripper(state, "primary") == pytest.approx(0.7)


def test_trajectory_gripper_follows_commanded_value() -> None:
    planner, _ = make_planner(StubAdapter({"primary": 0.0}))
    state = make_state(grippers={"primary": 0.44, "secondary": 0.8})
    waypoints = np.zeros((4, 6))
    trajectory = planner._trajectory(state, waypoints, "primary", None, "cspace")
    np.testing.assert_array_equal(trajectory.gripper_positions, np.zeros(4))
    assert trajectory.planner == "curobo_robodojo_cspace"
    assert trajectory.collision_aware is False
    assert trajectory.dt_s == pytest.approx(0.04)
    assert trajectory.expected_start is state
    # An explicit request wins over both.
    explicit = planner._trajectory(state, waypoints, "primary", 0.9, "pose")
    np.testing.assert_allclose(explicit.gripper_positions, 0.9)


def test_trajectory_gripper_falls_back_to_measured() -> None:
    planner, _ = make_planner(StubAdapter({"primary": None}))
    trajectory = planner._trajectory(make_state(), np.zeros((2, 6)), "primary", None, "pose")
    np.testing.assert_allclose(trajectory.gripper_positions, 0.7)


def test_plan_to_joints_uses_commanded_gripper_and_resamples() -> None:
    planner, stub = make_planner(StubAdapter({"primary": 0.0}))
    state = make_state(grippers={"primary": 0.44, "secondary": 0.8})
    goal = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.0])
    result = planner.plan_to_joints(state, goal, arm="left")
    assert result.ok and result.trajectory is not None
    trajectory = result.trajectory
    assert trajectory.arm == "primary"
    # 50 dense 4 ms rows + the start row resample to 0.04 s: 9, 19, ... plus the last.
    assert len(trajectory.joint_positions) == 6
    np.testing.assert_allclose(trajectory.joint_positions[-1], goal)
    np.testing.assert_array_equal(trajectory.gripper_positions, np.zeros(6))
    assert stub.joint_goals


def test_plan_to_joints_validates_target() -> None:
    planner, _ = make_planner(StubAdapter())
    result = planner.plan_to_joints(make_state(), np.zeros(5))
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.INVALID_REQUEST
    result = planner.plan_to_joints(make_state(), np.full(6, np.nan))
    assert not result.ok


def test_plan_to_pose_uses_commanded_gripper() -> None:
    planner, _ = make_planner(StubAdapter({"primary": 0.25}))
    result = planner.plan_to_pose(make_state(), TARGET_POSE)
    assert result.ok and result.trajectory is not None
    np.testing.assert_allclose(result.trajectory.joint_positions[-1], [0.4, 0.5, 0.6, 0, 0, 0])
    np.testing.assert_allclose(result.trajectory.gripper_positions, 0.25)


def test_plan_to_pose_rejects_other_frame() -> None:
    planner, _ = make_planner(StubAdapter())
    other = Pose(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), "table")
    result = planner.plan_to_pose(make_state(), other)
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.INVALID_REQUEST


def test_plan_to_pose_unwinds_full_turn_paths() -> None:
    planner, stub = make_planner(StubAdapter())

    def winding_path(start: np.ndarray, pose: list[float], real_robot_pose: Any) -> dict[str, Any]:
        goal = np.array([2 * np.pi + 0.3, 0.5, 0.5, 0.0, 0.0, 0.0])
        return {"status": "Success", "position": np.linspace(start, goal, 51)[1:]}

    stub.plan_path = winding_path  # type: ignore[method-assign]
    result = planner.plan_to_pose(make_state(), TARGET_POSE)
    assert result.ok and result.trajectory is not None
    np.testing.assert_allclose(result.trajectory.joint_positions[-1][0], 0.3)
    assert np.max(np.abs(result.trajectory.joint_positions)) < np.pi


def test_plan_synchronized_defaults_each_arm_to_its_commanded_gripper() -> None:
    planner, _ = make_planner(StubAdapter({"primary": 0.0, "secondary": 0.6}))

    def fake_paths(state: RobotState, pose: Pose, arm: str) -> tuple[np.ndarray, str]:
        length = 3 if arm == "primary" else 5
        return np.full((length, 6), 0.1), ""

    planner._plan_pose_path = fake_paths  # type: ignore[method-assign]
    state = make_state(grippers={"primary": 0.44, "secondary": 0.9})
    result = planner.plan_synchronized_motion(state, {"left": TARGET_POSE, "right": TARGET_POSE})
    assert result.ok and result.trajectory is not None
    trajectory = result.trajectory
    assert trajectory.waypoint_count == 5  # the shorter path is padded with its last row
    np.testing.assert_allclose(trajectory.gripper_positions["primary"], 0.0)
    np.testing.assert_allclose(trajectory.gripper_positions["secondary"], 0.6)
    explicit = planner.plan_synchronized_motion(
        state,
        {"primary": TARGET_POSE, "secondary": TARGET_POSE},
        gripper_positions={"primary": 1.0, "secondary": 0.5},
    )
    assert explicit.trajectory is not None
    np.testing.assert_allclose(explicit.trajectory.gripper_positions["primary"], 1.0)
    np.testing.assert_allclose(explicit.trajectory.gripper_positions["secondary"], 0.5)


def test_plan_synchronized_requires_every_arm() -> None:
    planner, _ = make_planner(StubAdapter())
    result = planner.plan_synchronized_motion(make_state(), {"primary": TARGET_POSE})
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.INVALID_REQUEST


def test_solve_ik_maps_full_turn_back_into_limits() -> None:
    planner, _ = make_planner(StubAdapter())
    result = planner.solve_ik(TARGET_POSE, make_state(), arm="primary")
    assert result.ok and result.joint_positions is not None
    assert result.joint_positions[0] == pytest.approx(0.3)


# ---------------------------------------------------------------------------- planning helpers
def test_resample_stride_and_endpoints() -> None:
    path = np.arange(26 * 6, dtype=np.float64).reshape(26, 6)
    out = resample(path, 0.004, 0.04)
    np.testing.assert_array_equal(out[0], path[9])
    np.testing.assert_array_equal(out[1], path[19])
    np.testing.assert_array_equal(out[-1], path[25])  # last row always kept
    assert out.shape == (3, 6)
    exact = resample(path[:20], 0.004, 0.04)
    assert exact.shape == (2, 6)
    np.testing.assert_array_equal(exact[-1], path[19])
    unchanged = resample(path, 0.04, 0.04)
    np.testing.assert_array_equal(unchanged, path)
    result = resample(path, 0.04, 0.004)  # target finer than source: stride clamps to 1
    np.testing.assert_array_equal(result, path)


@pytest.mark.parametrize("bad", [np.zeros(6), np.zeros((0, 6))])
def test_resample_rejects_bad_paths(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        resample(bad, 0.004, 0.04)


def test_resample_returns_a_copy() -> None:
    path = np.zeros((3, 6))
    out = resample(path, 0.04, 0.04)
    out[:] = 1.0
    assert not path.any()


def test_nearest_equivalent_unwinds_joint1_full_turn() -> None:
    planner, _ = make_planner(StubAdapter())
    delta = 0.3
    goal = np.array([2 * np.pi + delta, 0.5, 0.5, 0.0, 0.0, 0.0])
    start = np.array([0.2, 0.5, 0.5, 0.0, 0.0, 0.0])
    result = planner.nearest_equivalent("primary", start, goal)
    assert result[0] == pytest.approx(delta)
    np.testing.assert_allclose(result[1:], goal[1:])
    # The input is not modified.
    assert goal[0] == pytest.approx(2 * np.pi + delta)
    negative = planner.nearest_equivalent("primary", start, goal - 4 * np.pi)
    assert negative[0] == pytest.approx(delta)


def test_nearest_equivalent_stays_within_limits() -> None:
    planner, _ = make_planner(StubAdapter())
    low = np.array([lim[0] for lim in X5_JOINT_LIMITS])
    high = np.array([lim[1] for lim in X5_JOINT_LIMITS])
    rng = np.random.default_rng(0)
    for _ in range(200):
        in_limits = rng.uniform(low, high)
        turns = rng.integers(-2, 3, size=6)
        shifted = in_limits + 2 * np.pi * turns
        result = planner.nearest_equivalent("primary", (low + high) / 2, shifted)
        assert np.all(result >= low - 1e-6) and np.all(result <= high + 1e-6)
        # Same configuration modulo whole turns.
        residual = (result - shifted) / (2 * np.pi)
        np.testing.assert_allclose(residual, np.round(residual), atol=1e-9)


def test_nearest_equivalent_leaves_in_limit_goal_alone() -> None:
    planner, _ = make_planner(StubAdapter())
    goal = np.array([0.5, 1.0, 1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(planner.nearest_equivalent("primary", np.zeros(6), goal), goal)


def test_caller_horizon_never_extends_the_official_step_limit() -> None:
    _, env, _ = make_adapter(horizon=1000)
    assert env.step_lim == 500
