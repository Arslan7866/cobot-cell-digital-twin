import numpy as np
import pytest

from app.programs import BRACKET_FILLET, PIPE_SADDLE
from app.trajectory import (
    arc_point,
    WeldProgram,
    fit_arc,
    interpolate_pose,
    plan_program,
    trapezoid_time,
)


@pytest.fixture
def bracket():
    return WeldProgram.from_dict(BRACKET_FILLET)


def test_linear_interpolation_midpoint():
    mid = interpolate_pose([0, 0, 0, 180, 0, 0], [100, 50, 20, 180, 0, 90], 0.5)
    np.testing.assert_allclose(mid[:3], [50, 25, 10], atol=1e-9)
    assert mid[5] == pytest.approx(45.0, abs=1e-6)


def test_arc_through_three_points():
    arc = fit_arc([0, 0, 0], [1, 1, 0], [2, 0, 0])
    np.testing.assert_allclose(arc.center, [1, 0, 0], atol=1e-9)
    assert arc.radius == pytest.approx(1.0)
    assert arc.length == pytest.approx(np.pi)
    np.testing.assert_allclose(arc_point(arc, 0.5), [1, 1, 0], atol=1e-9)



def test_collinear_points_have_no_arc():
    assert fit_arc([0, 0, 0], [1, 0, 0], [2, 0, 0]) is None


def test_trapezoid_time_reaches_cruise_speed():
    # 100 mm at 10 mm/s with 800 mm/s^2: accel takes 0.0125 s and 0.0625 mm.
    t = trapezoid_time(100, 10, 800)
    assert t == pytest.approx(2 * 10 / 800 + (100 - 100 / 800) / 10)
    # Short move stays triangular.
    assert trapezoid_time(0.05, 10, 800) == pytest.approx(2 * np.sqrt(0.05 / 800))


def test_plan_samples_are_time_ordered(bracket):
    plan = plan_program(bracket)
    ts = [s["t"] for s in plan["samples"]]
    assert ts == sorted(ts)
    assert plan["sample_count"] == len(plan["samples"])
    assert len(plan["segments"]) == len(bracket.waypoints)


def test_linear_weld_stays_on_the_line(bracket):
    plan = plan_program(bracket)
    seg = [s for s in plan["samples"] if s["waypoint"] == 2]
    assert len(seg) > 100
    for s in seg:
        assert s["pose"][0] == pytest.approx(-560.0, abs=0.05)
        assert s["pose"][2] == pytest.approx(32.0, abs=0.05)
    ys = [s["pose"][1] for s in seg]
    assert ys == sorted(ys)


def test_circular_segment_follows_arc(bracket):
    plan = plan_program(bracket)
    assert plan["segments"][3]["motion"] == "circular"
    arc = fit_arc(bracket.waypoints[2].pose, bracket.waypoints[3].via, bracket.waypoints[3].pose)
    for s in plan["samples"]:
        if s["waypoint"] == 3:
            d = np.linalg.norm(np.asarray(s["pose"][:3]) - arc.center)
            assert d == pytest.approx(arc.radius, abs=0.05)
    assert plan["segments"][3]["length_mm"] == pytest.approx(arc.length, abs=0.01)


def test_cycle_time_matches_segment_sum(bracket):
    plan = plan_program(bracket)
    total = sum(s["duration_s"] for s in plan["segments"])
    # Plus the arc strike delay before the first weld move.
    assert plan["cycle_time_s"] == pytest.approx(total + 0.35, abs=0.01)
    assert plan["samples"][-1]["t"] == pytest.approx(plan["cycle_time_s"], abs=1e-3)
    weld = plan["segments"][2]
    # 180 mm at 8 mm/s plus short ramps.
    assert weld["duration_s"] == pytest.approx(180 / 8, abs=0.05)
    assert plan["weld_length_mm"] == pytest.approx(180 + plan["segments"][3]["length_mm"] + 120, abs=0.01)


def test_sample_programs_are_safe(bracket):
    for p in (BRACKET_FILLET, PIPE_SADDLE):
        plan = plan_program(WeldProgram.from_dict(p))
        assert plan["safe"], plan["issues"]


def test_joint_limit_violation_is_reported(bracket):
    bracket.waypoints[0].pose = [-560.0, -250.0, 130.0, 180, 0, 0]
    plan = plan_program(bracket)
    # Force a limit break by starting outside the J3 range and moving in joint space.
    bracket.start_joints = [0, -90, 170, -90, -90, 0]
    bracket.waypoints = bracket.waypoints[:1]
    bracket.waypoints[0].motion = "linear"
    plan = plan_program(bracket)
    assert plan["samples"][0]["limit_violation"] == []
    from app.trajectory import WeldProgram as WP
    bad = WP.from_dict(BRACKET_FILLET)
    bad.start_joints = [0, -90, 190, -90, -90, 0]
    plan = plan_program(bad)
    assert not plan["safe"]
    assert any(i["type"] == "joint_limit" for i in plan["issues"])


def test_unreachable_waypoint_is_reported():
    p = WeldProgram.from_dict(PIPE_SADDLE)
    p.waypoints[1].pose = [-1800.0, 60.0, 40.0, 180, 15, 0]
    plan = plan_program(p)
    assert any(i["type"] == "unreachable" for i in plan["issues"])


def test_singularity_on_path_is_reported():
    p = WeldProgram.from_dict(PIPE_SADDLE)
    # Torch straight up with wrist aligned puts J5 at zero.
    p.start_joints = [0, -60, 80, -30, 0, 0]
    plan = plan_program(p)
    assert any(i["type"] == "singularity" for i in plan["issues"])
