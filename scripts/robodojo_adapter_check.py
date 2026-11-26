"""Host-side checks of the RoboDojo adapter against the live simulator (not a program).

    python scripts/robodojo_adapter_check.py --seed 0 --out /tmp/robodojo_check

Checks, in order:
  1. reset produces a valid observation (3 RGB-D cameras, both arms);
  2. IK on each arm's current end-effector pose returns (nearly) the current joints, i.e. the
     planner's tool frame and the reported end-effector frame agree;
  3. camera calibration: each end effector projected with the reported intrinsics and pose
     lands inside the head image, and depth there is consistent with the camera distance;
  4. a 25 Hz step holds position; from an unfolded pose a planned 5 cm descent executes;
  5. gripper close/open, go_home, and RoboDojo's own success bookkeeping is reachable.
Writes head/wrist images with the projected end effectors marked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def project(point_world: np.ndarray, camera) -> tuple[float, float, float]:
    world_from_camera = camera.camera_pose.as_matrix()
    camera_from_world = np.linalg.inv(world_from_camera)
    p = camera_from_world @ np.append(point_world, 1.0)
    uvw = camera.intrinsics @ p[:3]
    return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2]), float(p[2])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="insert_tubes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("robodojo_check"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from cap_harness.contracts import ArmCommand, Pose, RobotAction
    from cap_harness.robodojo.adapter import RoboDojoAdapter

    report: dict[str, object] = {}
    adapter = RoboDojoAdapter()
    try:
        obs = adapter.reset(args.task, args.seed)
        report["control_frequency_hz"] = adapter.control_frequency
        report["language"] = obs.task_context.language
        report["cameras"] = {
            name: {
                "rgb_shape": list(cam.rgb.shape),
                "depth_valid_fraction": float(np.mean(cam.depth_m > 0)),
                "depth_median_m": float(np.median(cam.depth_m[cam.depth_m > 0]))
                if np.any(cam.depth_m > 0)
                else None,
                "fx": float(cam.intrinsics[0, 0]),
                "position": [round(float(v), 4) for v in cam.camera_pose.position],
            }
            for name, cam in obs.cameras.items()
        }
        state = obs.robot_state
        report["ee"] = {
            arm: [round(float(v), 4) for v in state.end_effector_poses[arm].position]
            for arm in state.arms
        }
        report["joints"] = {
            arm: [round(float(v), 4) for v in state.joint_positions[arm]] for arm in state.arms
        }
        report["grippers"] = {arm: float(state.gripper_positions[arm]) for arm in state.arms}

        planner = adapter.planner()
        ik = {}
        for arm in state.arms:
            result = planner.solve_ik(state.end_effector_poses[arm], state, arm=arm)
            ik[arm] = {
                "ok": result.ok,
                "max_joint_delta_rad": None
                if not result.ok
                else float(np.max(np.abs(result.joint_positions - state.joint_positions[arm]))),
                "error": None if result.ok else str(result.error),
            }
        report["ik_on_current_pose"] = ik

        from PIL import Image, ImageDraw

        projections = {}
        for name, cam in obs.cameras.items():
            image = Image.fromarray(np.asarray(cam.rgb))
            draw = ImageDraw.Draw(image)
            projections[name] = {}
            for arm, color in (("primary", (255, 0, 0)), ("secondary", (0, 0, 255))):
                u, v, z = project(state.end_effector_poses[arm].position, cam)
                inside = 0 <= u < cam.rgb.shape[1] and 0 <= v < cam.rgb.shape[0] and z > 0
                depth_here = float(cam.depth_m[int(v), int(u)]) if inside else None
                projections[name][arm] = {
                    "u": round(u, 1),
                    "v": round(v, 1),
                    "z_cam_m": round(z, 4),
                    "inside": inside,
                    "depth_at_pixel_m": depth_here,
                }
                if inside:
                    draw.ellipse([u - 6, v - 6, u + 6, v + 6], outline=color, width=3)
            image.save(args.out / f"{name}.png")
        report["ee_projection"] = projections

        hold = adapter.step(
            RobotAction(
                {
                    arm: ArmCommand(
                        "joint_position", state.joint_positions[arm], embodiment="robodojo"
                    )
                    for arm in state.arms
                }
            )
        )
        after = hold.observation.robot_state
        report["hold_step"] = {
            "ok": hold.ok,
            "max_drift_rad": float(
                max(
                    np.max(np.abs(after.joint_positions[a] - state.joint_positions[a]))
                    for a in state.arms
                )
            ),
        }

        descents = {}
        unfolded = np.array([0.0, 0.8, 0.7, -0.5, 0.0, 0.0])
        for arm in state.arms:
            # The X5 rests folded; a straight descent from there is outside its joint ranges.
            for _ in range(60):
                adapter.step(
                    RobotAction(
                        {arm: ArmCommand("joint_position", unfolded, embodiment="robodojo")}
                    )
                )
            current = adapter.get_robot_state()
            pose = current.end_effector_poses[arm]
            target = Pose(
                pose.position - np.array([0.0, 0.0, 0.05]), pose.quaternion_wxyz, pose.frame
            )
            plan = planner.plan_to_pose(current, target, arm=arm)
            entry = {"plan_ok": plan.ok, "error": None if plan.ok else str(plan.error)}
            if plan.ok:
                entry["waypoints"] = int(len(plan.trajectory.joint_positions))
                executed = adapter.execute_trajectory(plan.trajectory)
                reached = adapter.get_robot_state().end_effector_poses[arm].position
                entry.update(
                    {
                        "exec_ok": executed.ok,
                        "steps": executed.steps_executed,
                        "position_error_m": float(np.linalg.norm(reached - target.position)),
                        "exec_error": None if executed.ok else str(executed.error),
                    }
                )
            descents[arm] = entry
        report["descend_5cm"] = descents

        grip = {}
        for arm in state.arms:
            closed = adapter.close_gripper(arm=arm)
            g_closed = float(adapter.get_robot_state().gripper_positions[arm])
            opened = adapter.set_gripper(1.0, arm=arm)
            g_open = float(adapter.get_robot_state().gripper_positions[arm])
            grip[arm] = {
                "close_ok": closed.ok,
                "closed": g_closed,
                "close_steps": closed.steps_executed,
                "open_ok": opened.ok,
                "open": g_open,
            }
        report["gripper"] = grip

        home = adapter.go_home()
        report["go_home"] = {
            "ok": home.ok,
            "steps": home.steps_executed,
            "error": None if home.ok else str(home.error),
        }
        env = adapter.native_env
        report["native"] = {
            "take_action_cnt": int(env.take_action_cnt[0]),
            "step_lim": int(env.step_lim),
            "end_flag": bool(env.end_flag[0]),
            "success_flag": bool(env.success[0]),
            "process_score": adapter.native_score(),
            "check_success": adapter.check_success(),
        }
        report["controller_metadata"] = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in adapter.get_controller_metadata().items()
            if k
            not in (
                "action_lower_bounds",
                "action_upper_bounds",
                "native_arm_names",
                "gripper_semantics",
            )
        }
    finally:
        (args.out / "report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        print(json.dumps(report, indent=2, default=str), flush=True)
        adapter.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
