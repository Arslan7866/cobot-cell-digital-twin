"""Forward and inverse kinematics for a 6-axis articulated welding arm.

Standard Denavit-Hartenberg convention. Link lengths are in millimetres and
joint angles in degrees at the module boundary; everything inside works in
radians.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# a [mm], alpha [rad], d [mm], theta offset [rad]
DH_TABLE = [
    (0.0, np.pi / 2, 89.2, 0.0),
    (-425.0, 0.0, 0.0, 0.0),
    (-392.2, 0.0, 0.0, 0.0),
    (0.0, np.pi / 2, 109.3, 0.0),
    (0.0, -np.pi / 2, 94.75, 0.0),
    (0.0, 0.0, 82.5, 0.0),
]

# Straight welding torch on the flange, tip 150 mm out along tool Z.
TORCH_LENGTH = 150.0

JOINT_LIMITS_DEG = np.array([
    [-360.0, 360.0],
    [-360.0, 360.0],
    [-180.0, 180.0],
    [-360.0, 360.0],
    [-360.0, 360.0],
    [-360.0, 360.0],
])

# Max joint speed used for cycle-time estimates [deg/s].
# Farthest the torch tip can get from the shoulder joint, from sampling the
# workspace, plus a small margin.
MAX_REACH_MM = 1080.0

JOINT_SPEED_LIMIT_DEG = np.array([180.0, 180.0, 180.0, 360.0, 360.0, 360.0])


def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def tool_transform(length: float = TORCH_LENGTH) -> np.ndarray:
    t = np.eye(4)
    t[2, 3] = length
    return t


def link_frames(joints_deg) -> list[np.ndarray]:
    """Base frame plus the frame after each joint (6 matrices)."""
    q = np.deg2rad(np.asarray(joints_deg, dtype=float))
    frames = [np.eye(4)]
    t = np.eye(4)
    for i, (a, alpha, d, off) in enumerate(DH_TABLE):
        t = t @ dh_transform(a, alpha, d, q[i] + off)
        frames.append(t.copy())
    return frames


def forward_kinematics(joints_deg, torch: float = TORCH_LENGTH) -> np.ndarray:
    """Pose of the torch tip (TCP) as a 4x4 matrix."""
    return link_frames(joints_deg)[-1] @ tool_transform(torch)


def rpy_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Fixed-axis roll/pitch/yaw in degrees: R = Rz(rz) Ry(ry) Rx(rx)."""
    rx, ry, rz = np.deg2rad([rx, ry, rz])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rot_z @ rot_y @ rot_x


def matrix_to_rpy(r: np.ndarray) -> np.ndarray:
    pitch = np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0]))
    if np.isclose(np.cos(pitch), 0.0, atol=1e-9):
        # Gimbal lock: put everything on roll.
        roll = np.arctan2(-r[1, 2], r[1, 1])
        yaw = 0.0
    else:
        roll = np.arctan2(r[2, 1], r[2, 2])
        yaw = np.arctan2(r[1, 0], r[0, 0])
    return np.rad2deg([roll, pitch, yaw])


def pose_to_matrix(pose) -> np.ndarray:
    x, y, z, rx, ry, rz = pose
    t = np.eye(4)
    t[:3, :3] = rpy_to_matrix(rx, ry, rz)
    t[:3, 3] = [x, y, z]
    return t


def matrix_to_pose(t: np.ndarray) -> list[float]:
    return [float(v) for v in (*t[:3, 3], *matrix_to_rpy(t[:3, :3]))]


def rotation_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """Rotation vector taking current orientation to target, in the base frame."""
    r_err = r_target @ r_current.T
    cos_angle = np.clip((np.trace(r_err) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        # Near 180 degrees the skew part vanishes; recover the axis from R + I.
        m = (r_err + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(m), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] > 1e-9:
            axis = m[:, k] / axis[k]
        axis = axis / np.linalg.norm(axis)
        return axis * angle
    axis = np.array([
        r_err[2, 1] - r_err[1, 2],
        r_err[0, 2] - r_err[2, 0],
        r_err[1, 0] - r_err[0, 1],
    ]) / (2.0 * np.sin(angle))
    return axis * angle


def geometric_jacobian(joints_deg, torch: float = TORCH_LENGTH) -> np.ndarray:
    frames = link_frames(joints_deg)
    p_tcp = (frames[-1] @ tool_transform(torch))[:3, 3]
    jac = np.zeros((6, 6))
    for i in range(6):
        z = frames[i][:3, 2]
        p = frames[i][:3, 3]
        jac[:3, i] = np.cross(z, p_tcp - p)
        jac[3:, i] = z
    return jac


def within_limits(joints_deg, margin_deg: float = 0.0) -> bool:
    q = np.asarray(joints_deg, dtype=float)
    return bool(np.all(q >= JOINT_LIMITS_DEG[:, 0] + margin_deg) and
                np.all(q <= JOINT_LIMITS_DEG[:, 1] - margin_deg))


def limit_violations(joints_deg) -> list[int]:
    q = np.asarray(joints_deg, dtype=float)
    return [i + 1 for i in range(6)
            if q[i] < JOINT_LIMITS_DEG[i, 0] or q[i] > JOINT_LIMITS_DEG[i, 1]]


def singularity_report(joints_deg) -> dict:
    """Flag wrist, elbow and shoulder singularities and report manipulability."""
    q = np.deg2rad(np.asarray(joints_deg, dtype=float))
    jac = geometric_jacobian(joints_deg)
    # Scale linear rows to metres so the determinant is not dominated by mm.
    scaled = jac.copy()
    scaled[:3] /= 1000.0
    svals = np.linalg.svd(scaled, compute_uv=False)
    manip = float(np.prod(svals))
    flags = []
    if abs(np.sin(q[4])) < np.sin(np.deg2rad(5.0)):
        flags.append("wrist")
    if abs(np.sin(q[2])) < np.sin(np.deg2rad(5.0)):
        flags.append("elbow")
    frames = link_frames(joints_deg)
    # Wrist centre projected onto the base XY plane, distance from joint 1 axis.
    wrist = frames[5][:3, 3]
    if np.hypot(wrist[0], wrist[1]) < 50.0:
        flags.append("shoulder")
    return {
        "singular": bool(flags) or svals[-1] < 1e-3,
        "flags": flags,
        "manipulability": manip,
        "min_singular_value": float(svals[-1]),
        "condition": float(svals[0] / max(svals[-1], 1e-12)),
    }


@dataclass
class IKResult:
    success: bool
    joints: list[float]
    iterations: int
    position_error: float
    orientation_error: float
    message: str = ""
    limit_hits: list[int] = field(default_factory=list)


def inverse_kinematics(target_pose, seed_deg=None, torch: float = TORCH_LENGTH,
                       max_iter: int = 200, pos_tol: float = 1e-3,
                       rot_tol: float = 1e-5, damping: float = 0.05) -> IKResult:
    """Damped least-squares IK.

    target_pose is [x, y, z, rx, ry, rz] (mm, deg). The damping grows as the
    arm approaches a singularity so the step stays bounded.
    """
    target = pose_to_matrix(target_pose)
    shoulder = np.array([0.0, 0.0, DH_TABLE[0][2]])
    if np.linalg.norm(target[:3, 3] - shoulder) > MAX_REACH_MM:
        q0 = np.asarray(seed_deg if seed_deg is not None else [0, -90, 90, -90, -90, 0], dtype=float)
        cur = forward_kinematics(q0, torch)
        p_err = float(np.linalg.norm(target[:3, 3] - cur[:3, 3]))
        r_err = float(np.linalg.norm(rotation_error(target[:3, :3], cur[:3, :3])))
        return IKResult(False, [float(v) for v in q0], 0, p_err, r_err,
                        "target pose not reached", limit_violations(q0))
    seeds = []
    if seed_deg is not None:
        seeds.append(np.asarray(seed_deg, dtype=float))
    seeds += [np.array(s, dtype=float) for s in (
        [0, -90, 90, -90, -90, 0],
        [45, -60, 100, -120, -90, 30],
        [-45, -120, -100, -60, 90, -30],
        [90, -80, 60, -70, -90, 0],
        [180, -100, 80, -80, 90, 0],
    )]

    best: IKResult | None = None
    for seed in seeds:
        res = _solve_from(target, seed, torch, max_iter, pos_tol, rot_tol, damping)
        if res.success:
            return res
        if best is None or (res.position_error + 100 * res.orientation_error) < (
                best.position_error + 100 * best.orientation_error):
            best = res
    assert best is not None
    return best


def _solve_from(target, seed, torch, max_iter, pos_tol, rot_tol, damping) -> IKResult:
    q = seed.astype(float).copy()
    p_err = r_err_norm = float("inf")
    window: list[float] = []
    it = 0
    for it in range(1, max_iter + 1):
        cur = forward_kinematics(q, torch)
        e_pos = target[:3, 3] - cur[:3, 3]
        e_rot = rotation_error(target[:3, :3], cur[:3, :3])
        p_err = float(np.linalg.norm(e_pos))
        r_err_norm = float(np.linalg.norm(e_rot))
        if p_err < pos_tol and r_err_norm < rot_tol:
            break
        # Targets outside the workspace settle into a local minimum. Give up
        # once the error stops improving instead of burning all iterations.
        cost = p_err + 300.0 * r_err_norm
        window.append(cost)
        if len(window) > 15:
            before = window.pop(0)
            if before - min(window) < 0.01 * max(before, 1.0):
                break
        # Orientation error is in radians; scale it to mm so both parts of the
        # task vector carry similar weight (1 rad ~ 300 mm of tip motion).
        err = np.concatenate([e_pos, e_rot * 300.0])
        jac = geometric_jacobian(q, torch)
        jac[3:] *= 300.0
        jjt = jac @ jac.T
        sigma_min = np.linalg.svd(jjt, compute_uv=False)[-1]
        lam = damping if sigma_min > 1e-2 else damping * 4.0
        dq = jac.T @ np.linalg.solve(jjt + (lam ** 2) * np.eye(6), err)
        step = np.linalg.norm(dq)
        if step > 0.3:
            dq *= 0.3 / step
        q = q + np.rad2deg(dq)
        # Keep the solution on the same turn as the seed.
        q = (q + 180.0) % 360.0 - 180.0
        q = np.where(np.abs(q) > 180.0, q, q)

    ok = p_err < pos_tol and r_err_norm < rot_tol
    hits = limit_violations(q)
    msg = ""
    if not ok:
        msg = "target pose not reached"
    elif hits:
        ok = False
        msg = "solution violates joint limits: " + ", ".join(f"J{h}" for h in hits)
    return IKResult(ok, [float(v) for v in q], it, p_err, r_err_norm, msg, hits)
