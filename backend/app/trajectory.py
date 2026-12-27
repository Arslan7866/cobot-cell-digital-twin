"""Weld seam trajectory planning.

Turns a list of weld waypoints into a time-stamped joint trajectory. Cartesian
moves are sampled in task space (straight lines or three-point arcs), then each
sample is solved with IK using the previous sample as the seed so the arm stays
on one configuration. Every sample carries the weld schedule and the result of
the joint-limit and singularity checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .kinematics import (
    JOINT_SPEED_LIMIT_DEG,
    TORCH_LENGTH,
    forward_kinematics,
    inverse_kinematics,
    limit_violations,
    matrix_to_pose,
    matrix_to_rpy,
    rpy_to_matrix,
    singularity_report,
)

Motion = Literal["joint", "linear", "circular"]

SAMPLE_DT = 0.04  # s, 25 Hz trajectory output
DEFAULT_JOINT_ACCEL = 240.0  # deg/s^2
DEFAULT_CART_ACCEL = 800.0  # mm/s^2
MAX_SEGMENT_SAMPLES = 3000  # keeps a bad speed or far target from flooding the output
ARC_START_DELAY = 0.35  # s, time for the arc to establish before travel


@dataclass
class WeldSchedule:
    arc_on: bool = False
    current_a: float = 0.0
    voltage_v: float = 0.0
    wire_feed_m_min: float = 0.0

    def to_dict(self) -> dict:
        return {
            "arc_on": self.arc_on,
            "current_a": self.current_a,
            "voltage_v": self.voltage_v,
            "wire_feed_m_min": self.wire_feed_m_min,
        }


@dataclass
class Waypoint:
    name: str
    pose: list[float]  # x y z rx ry rz, mm and deg
    motion: Motion = "linear"
    speed: float = 50.0  # mm/s for cartesian moves, deg/s for joint moves
    via: list[float] | None = None  # through-point for circular moves
    weld: WeldSchedule = field(default_factory=WeldSchedule)
    blend_mm: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> "Waypoint":
        w = d.get("weld") or {}
        return cls(
            name=d.get("name", "wp"),
            pose=[float(v) for v in d["pose"]],
            motion=d.get("motion", "linear"),
            speed=float(d.get("speed", 50.0)),
            via=[float(v) for v in d["via"]] if d.get("via") else None,
            weld=WeldSchedule(
                arc_on=bool(w.get("arc_on", False)),
                current_a=float(w.get("current_a", 0.0)),
                voltage_v=float(w.get("voltage_v", 0.0)),
                wire_feed_m_min=float(w.get("wire_feed_m_min", 0.0)),
            ),
            blend_mm=float(d.get("blend_mm", 0.0)),
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "pose": self.pose,
            "motion": self.motion,
            "speed": self.speed,
            "via": self.via,
            "weld": self.weld.to_dict(),
            "blend_mm": self.blend_mm,
        }


@dataclass
class WeldProgram:
    name: str
    start_joints: list[float]
    waypoints: list[Waypoint]
    torch_mm: float = TORCH_LENGTH
    work_object: str = "wobj_fixture"

    @classmethod
    def from_dict(cls, d: dict) -> "WeldProgram":
        return cls(
            name=d.get("name", "program"),
            start_joints=[float(v) for v in d.get("start_joints", [0, -90, 90, -90, -90, 0])],
            waypoints=[Waypoint.from_dict(w) for w in d.get("waypoints", [])],
            torch_mm=float(d.get("torch_mm", TORCH_LENGTH)),
            work_object=d.get("work_object", "wobj_fixture"),
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "start_joints": self.start_joints,
            "torch_mm": self.torch_mm,
            "work_object": self.work_object,
            "waypoints": [w.to_dict() for w in self.waypoints],
        }


# ---------------------------------------------------------------- rotations

def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    tr = np.trace(r)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(np.clip(dot, -1, 1))
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) / s) * q0 + (math.sin(t * theta) / s) * q1


def interpolate_pose(a: list[float], b: list[float], t: float) -> list[float]:
    pa, pb = np.asarray(a[:3]), np.asarray(b[:3])
    p = pa + (pb - pa) * t
    q = slerp(matrix_to_quat(rpy_to_matrix(*a[3:])), matrix_to_quat(rpy_to_matrix(*b[3:])), t)
    return [float(v) for v in (*p, *matrix_to_rpy(quat_to_matrix(q)))]


# ---------------------------------------------------------------- arcs

@dataclass
class Arc:
    center: np.ndarray
    u: np.ndarray  # unit vector from centre to start
    v: np.ndarray  # unit vector in plane, 90 deg from u in sweep direction
    radius: float
    sweep: float  # rad, signed positive along v
    length: float


def fit_arc(p0, p1, p2) -> Arc | None:
    """Circle through start, via and end. None if the three points are collinear."""
    p0, p1, p2 = (np.asarray(p, dtype=float)[:3] for p in (p0, p1, p2))
    a, b = p1 - p0, p2 - p0
    n = np.cross(a, b)
    nn = float(np.dot(n, n))
    if nn < 1e-9:
        return None
    center = p0 + (np.cross(n, a) * np.dot(b, b) + np.cross(b, n) * np.dot(a, a)) / (2 * nn)
    radius = float(np.linalg.norm(p0 - center))
    normal = n / math.sqrt(nn)
    u = (p0 - center) / radius
    v = np.cross(normal, u)

    def angle(p):
        d = p - center
        return math.atan2(float(np.dot(d, v)), float(np.dot(d, u))) % (2 * math.pi)

    a_via, a_end = angle(p1), angle(p2)
    # v was built so the end lies at a positive angle only if the normal points
    # the right way; if the via is past the end, the arc goes the other way.
    if a_via > a_end:
        v = -v
        a_end = (2 * math.pi - a_end) % (2 * math.pi)
    sweep = a_end if a_end > 1e-9 else 2 * math.pi
    return Arc(center, u, v, radius, sweep, radius * sweep)


def arc_point(arc: Arc, t: float) -> np.ndarray:
    ang = arc.sweep * t
    return arc.center + arc.radius * (math.cos(ang) * arc.u + math.sin(ang) * arc.v)


# ---------------------------------------------------------------- timing

def trapezoid_time(distance: float, vmax: float, accel: float) -> float:
    """Time for a rest-to-rest move with a trapezoidal (or triangular) profile."""
    if distance <= 1e-9 or vmax <= 0:
        return 0.0
    d_acc = vmax * vmax / accel
    if distance >= d_acc:
        return 2 * vmax / accel + (distance - d_acc) / vmax
    return 2 * math.sqrt(distance / accel)


def trapezoid_progress(t: float, total: float, distance: float, vmax: float, accel: float) -> float:
    """Fraction of distance covered at time t."""
    if total <= 0:
        return 1.0
    t = min(max(t, 0.0), total)
    peak = min(vmax, math.sqrt(distance * accel)) if distance > 0 else 0
    t_acc = peak / accel if accel > 0 else 0
    d_acc = 0.5 * accel * t_acc * t_acc
    t_flat = max(total - 2 * t_acc, 0.0)
    if t < t_acc:
        d = 0.5 * accel * t * t
    elif t < t_acc + t_flat:
        d = d_acc + peak * (t - t_acc)
    else:
        td = total - t
        d = distance - 0.5 * accel * td * td
    return float(np.clip(d / distance, 0.0, 1.0)) if distance > 0 else 1.0


# ---------------------------------------------------------------- planner

def plan_program(program: WeldProgram) -> dict:
    samples: list[dict] = []
    segments: list[dict] = []
    issues: list[dict] = []

    q_prev = np.asarray(program.start_joints, dtype=float)
    pose_prev = matrix_to_pose(forward_kinematics(q_prev, program.torch_mm))
    t_now = 0.0
    weld_length = 0.0
    travel_length = 0.0
    arc_was_on = False

    def record(t, q, pose, wp_index, wp, seg_progress):
        viol = limit_violations(q)
        sing = singularity_report(q)
        s = {
            "t": round(t, 4),
            "joints": [round(float(v), 4) for v in q],
            "pose": [round(float(v), 3) for v in pose],
            "waypoint": wp_index,
            "segment_progress": round(seg_progress, 4),
            "weld": wp.weld.to_dict(),
            "limit_violation": viol,
            "singular": bool(sing["singular"]),
            "singularity_flags": sing["flags"],
            "manipulability": round(sing["manipulability"], 5),
        }
        samples.append(s)
        if viol:
            issues.append({"t": s["t"], "waypoint": wp_index, "type": "joint_limit",
                           "detail": "joint limit exceeded on " + ", ".join(f"J{j}" for j in viol)})
        if sing["singular"]:
            issues.append({"t": s["t"], "waypoint": wp_index, "type": "singularity",
                           "detail": "near " + ("/".join(sing["flags"]) or "singular") + " singularity"})

    start_wp = Waypoint("start", pose_prev, "joint")
    record(0.0, q_prev, pose_prev, -1, start_wp, 0.0)

    for idx, wp in enumerate(program.waypoints):
        motion = wp.motion
        arc = None
        if motion == "circular":
            if wp.via is None:
                issues.append({"t": t_now, "waypoint": idx, "type": "input",
                               "detail": f"{wp.name}: circular move has no via point, using linear"})
                motion = "linear"
            else:
                arc = fit_arc(pose_prev, wp.via, wp.pose)
                if arc is None:
                    issues.append({"t": t_now, "waypoint": idx, "type": "input",
                                   "detail": f"{wp.name}: via point is collinear, using linear"})
                    motion = "linear"

        # Solve the end of the move first so joint-space distance is known.
        end_reachable = True
        if motion == "joint":
            # Joint moves carry the target pose along for display only.
            q_end = q_prev.copy()
            ik_end = inverse_kinematics(wp.pose, seed_deg=q_prev, torch=program.torch_mm)
            q_end = np.asarray(ik_end.joints)
        else:
            ik_end = inverse_kinematics(wp.pose, seed_deg=q_prev, torch=program.torch_mm)
            q_end = np.asarray(ik_end.joints)
            if not ik_end.success and ik_end.message.startswith("target pose not reached"):
                end_reachable = False
                issues.append({"t": t_now, "waypoint": idx, "type": "unreachable",
                               "detail": f"{wp.name}: IK did not converge (pos err {ik_end.position_error:.2f} mm)"})

        if motion == "joint":
            dist = float(np.max(np.abs(q_end - q_prev)))
            vmax = max(min(wp.speed, float(np.max(JOINT_SPEED_LIMIT_DEG))), 1.0)
            duration = trapezoid_time(dist, vmax, DEFAULT_JOINT_ACCEL)
            seg_len = float(np.linalg.norm(np.asarray(wp.pose[:3]) - np.asarray(pose_prev[:3])))
        elif motion == "circular" and arc is not None:
            seg_len = arc.length
            vmax = max(wp.speed, 0.1)
            duration = trapezoid_time(seg_len, vmax, DEFAULT_CART_ACCEL)
        else:
            seg_len = float(np.linalg.norm(np.asarray(wp.pose[:3]) - np.asarray(pose_prev[:3])))
            vmax = max(wp.speed, 0.1)
            duration = trapezoid_time(seg_len, vmax, DEFAULT_CART_ACCEL)

        if wp.weld.arc_on and not arc_was_on:
            # Hold position while the arc strikes.
            steps = max(1, int(round(ARC_START_DELAY / SAMPLE_DT)))
            for k in range(1, steps + 1):
                record(t_now + k * ARC_START_DELAY / steps, q_prev, pose_prev, idx, wp, 0.0)
            t_now += ARC_START_DELAY
        arc_was_on = wp.weld.arc_on

        duration = max(duration, SAMPLE_DT)
        steps = max(1, int(math.ceil(duration / SAMPLE_DT)))
        if steps > MAX_SEGMENT_SAMPLES:
            steps = MAX_SEGMENT_SAMPLES
        q_seed = q_prev.copy()
        lost = False
        for k in range(1, steps + 1):
            tau = duration * k / steps
            if motion == "joint":
                dist_j = float(np.max(np.abs(q_end - q_prev)))
                f = trapezoid_progress(tau, duration, dist_j, vmax, DEFAULT_JOINT_ACCEL)
                q = q_prev + (q_end - q_prev) * f
                pose = matrix_to_pose(forward_kinematics(q, program.torch_mm))
            else:
                f = trapezoid_progress(tau, duration, seg_len, vmax, DEFAULT_CART_ACCEL)
                if motion == "circular" and arc is not None:
                    pose = interpolate_pose(pose_prev, wp.pose, f)
                    pose[:3] = [float(v) for v in arc_point(arc, f)]
                else:
                    pose = interpolate_pose(pose_prev, wp.pose, f)
                if k == steps:
                    q = q_end
                elif not end_reachable:
                    # No point solving every sample of a move that leaves the
                    # workspace; hold the last valid configuration.
                    q = q_seed
                elif lost and k % 10 != 0:
                    # After a sample fails, probe again every tenth sample
                    # rather than running a full IK on each one.
                    q = q_seed
                else:
                    ik = inverse_kinematics(pose, seed_deg=q_seed, torch=program.torch_mm)
                    q = np.asarray(ik.joints)
                    failed = not ik.success and ik.message.startswith("target pose not reached")
                    if failed:
                        issues.append({"t": t_now + tau, "waypoint": idx, "type": "unreachable",
                                       "detail": f"{wp.name}: path sample not reachable"})
                        q = q_seed
                    lost = failed
            q_seed = q
            record(t_now + tau, q, pose, idx, wp, f)

        if wp.weld.arc_on:
            weld_length += seg_len
        else:
            travel_length += seg_len

        segments.append({
            "index": idx,
            "name": wp.name,
            "motion": motion,
            "length_mm": round(seg_len, 2),
            "duration_s": round(duration, 3),
            "start_t": round(t_now, 3),
            "end_t": round(t_now + duration, 3),
            "speed": wp.speed,
            "arc_on": wp.weld.arc_on,
            "end_joints": [round(float(v), 3) for v in q_end],
        })
        t_now += duration
        q_prev = q_end
        pose_prev = list(wp.pose) if motion != "joint" else matrix_to_pose(
            forward_kinematics(q_end, program.torch_mm))

    # Collapse repeated issue reports of the same type on the same waypoint.
    unique: list[dict] = []
    seen = set()
    for it in issues:
        key = (it["waypoint"], it["type"])
        if key not in seen:
            seen.add(key)
            unique.append(it)

    weld_time = sum(s["duration_s"] for s in segments if s["arc_on"])
    return {
        "program": program.name,
        "samples": samples,
        "segments": segments,
        "issues": unique,
        "safe": not unique,
        "cycle_time_s": round(t_now, 3),
        "weld_time_s": round(weld_time, 3),
        "weld_length_mm": round(weld_length, 2),
        "travel_length_mm": round(travel_length, 2),
        "sample_count": len(samples),
    }
