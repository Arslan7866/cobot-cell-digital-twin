import numpy as np
import pytest

from app.kinematics import (
    forward_kinematics,
    inverse_kinematics,
    limit_violations,
    link_frames,
    matrix_to_pose,
    matrix_to_rpy,
    pose_to_matrix,
    rpy_to_matrix,
    singularity_report,
    within_limits,
)

CONFIGS = [
    [0, -90, 90, -90, -90, 0],
    [30, -60, 80, -110, -70, 20],
    [10, -45, -60, 15, 50, -30],
    [-120, -30, 45, 60, 80, -150],
    [75, -100, 120, -200, 60, 90],
]


def test_zero_pose_frames_stack_up_the_base():
    frames = link_frames([0, 0, 0, 0, 0, 0])
    assert len(frames) == 7
    np.testing.assert_allclose(frames[1][:3, 3], [0, 0, 89.2], atol=1e-9)
    # Upper arm and forearm stretched along -X; the wrist offset is sideways here.
    np.testing.assert_allclose(frames[6][:3, 3][0], -(425.0 + 392.2), atol=1e-6)


def test_home_tcp_includes_torch_length():
    flange = link_frames([0, -90, 90, -90, -90, 0])[-1][:3, 3]
    tcp = forward_kinematics([0, -90, 90, -90, -90, 0])[:3, 3]
    assert np.linalg.norm(tcp - flange) == pytest.approx(150.0, abs=1e-6)


@pytest.mark.parametrize("q", CONFIGS)
def test_ik_round_trip_recovers_pose(q):
    pose = matrix_to_pose(forward_kinematics(q))
    seed = [v + 4.0 for v in q]
    res = inverse_kinematics(pose, seed_deg=seed)
    assert res.success, res.message
    reached = matrix_to_pose(forward_kinematics(res.joints))
    np.testing.assert_allclose(reached[:3], pose[:3], atol=1e-2)
    # Compare orientations as matrices, RPY is ambiguous at +-180.
    np.testing.assert_allclose(rpy_to_matrix(*reached[3:]), rpy_to_matrix(*pose[3:]), atol=1e-4)


def test_ik_without_seed_still_finds_solution():
    pose = [-450, -100, 220, 180, 0, 0]
    res = inverse_kinematics(pose)
    assert res.success
    assert res.position_error < 1e-3


def test_ik_reports_unreachable_target():
    res = inverse_kinematics([2500, 0, 300, 180, 0, 0])
    assert not res.success
    assert "not reached" in res.message


def test_joint_limit_rejection():
    assert within_limits([0, -90, 90, -90, -90, 0])
    assert not within_limits([0, -90, 200, -90, -90, 0])
    assert limit_violations([0, 0, -181, 0, 0, 361]) == [3, 6]


def test_rpy_round_trip():
    for rpy in ([180, 0, 0], [10, 20, 30], [-45, 60, 170], [0, -90, 0]):
        back = matrix_to_rpy(rpy_to_matrix(*rpy))
        np.testing.assert_allclose(rpy_to_matrix(*back), rpy_to_matrix(*rpy), atol=1e-9)


def test_pose_matrix_round_trip():
    pose = [100.0, -200.0, 300.0, 170.0, 5.0, -80.0]
    np.testing.assert_allclose(matrix_to_pose(pose_to_matrix(pose)), pose, atol=1e-9)


def test_wrist_singularity_flagged():
    rep = singularity_report([0, -60, 80, -30, 0, 0])
    assert rep["singular"]
    assert "wrist" in rep["flags"]
    assert not singularity_report([0, -90, 90, -90, -90, 0])["singular"]
