# RoboDojo, dual ARX X5, suite insert_tubes, task 0: motion smoke test (does NOT solve the task).
#
# Exercises the adapter end to end through the public program API with no perception service.
# The X5 rests folded, and from that pose a straight 5 cm descent at the same orientation is
# outside its joint ranges, so each arm first unfolds in joint space, then descends 5 cm with the
# in-process cuRobo planner, closes and reopens its gripper; finally both arms go home.

import math

UNFOLDED = (0.0, 0.8, 0.7, -0.5, 0.0, 0.0)

state = get_robot_state()
print("frame", state.base_frame, "arms", state.arms)
for arm in ("primary", "secondary"):
    unfold = move_to_joints(UNFOLDED, arm=arm)
    pose = get_robot_state().end_effector_poses[arm]
    print(arm, "unfold", unfold.ok, "ee", [round(float(v), 3) for v in pose.position])
    target = Pose(
        position=(float(pose.position[0]), float(pose.position[1]), float(pose.position[2]) - 0.05),
        quaternion_wxyz=tuple(float(v) for v in pose.quaternion_wxyz),
        frame=pose.frame,
    )
    moved = move_to_pose(target, arm=arm)
    reached = get_robot_state().end_effector_poses[arm].position
    error = math.sqrt(sum((float(reached[i]) - float(target.position[i])) ** 2 for i in range(3)))
    print(arm, "descend_5cm", moved.ok, moved.error, "position_error_m", round(error, 4))
    print(
        arm,
        "close_gripper",
        close_gripper(arm=arm).ok,
        round(float(get_robot_state().gripper_positions[arm]), 3),
    )
    print(
        arm,
        "open_gripper",
        open_gripper(arm=arm).ok,
        round(float(get_robot_state().gripper_positions[arm]), 3),
    )

home = go_home()
print("go_home", home.ok, home.error)
