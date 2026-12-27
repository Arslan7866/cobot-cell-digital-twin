"""Sample weld programs and the cell layout used by the 3D view."""
from __future__ import annotations

import copy

# Cell geometry in robot base coordinates, mm, Z up. The robot is bolted to the
# table top, so the table surface is at z = 0 and the floor is below it.
CELL = {
    "table": {"center": [-420.0, -100.0, -20.0], "size": [900.0, 760.0, 40.0]},
    "fixture_plate": {"center": [-450.0, -110.0, 6.0], "size": [440.0, 380.0, 12.0]},
    "base_plate": {"origin": [-640.0, -280.0, 12.0], "size": [330.0, 300.0, 12.0]},
    "rib": {"start": [-552.0, -262.0], "corner": [-552.0, -18.0], "end": [-330.0, -18.0],
            "thickness": 10.0, "height": 90.0, "z": 24.0, "corner_radius": 60.0},
    "clamps": [
        {"position": [-345.0, -262.0, 24.0], "rotation": 90.0},
        {"position": [-620.0, -40.0, 24.0], "rotation": 0.0},
    ],
    "floor_z": -760.0,
}

BRACKET_FILLET = {
    "id": "bracket-fillet",
    "name": "bracket_fillet",
    "description": "Fillet weld around a stiffener rib on a base plate",
    "start_joints": [0, -90, 90, -90, -90, 0],
    "torch_mm": 150.0,
    "work_object": "wobj_fixture",
    "waypoints": [
        {"name": "Approach", "pose": [-560.0, -250.0, 130.0, 180, 0, 0], "motion": "joint", "speed": 90},
        {"name": "Seam start", "pose": [-560.0, -250.0, 32.0, 180, 0, 0], "motion": "linear", "speed": 50},
        {"name": "Fillet 1", "pose": [-560.0, -70.0, 32.0, 180, 0, 0], "motion": "linear", "speed": 8,
         "weld": {"arc_on": True, "current_a": 185, "voltage_v": 22.4, "wire_feed_m_min": 8.2}},
        {"name": "Corner arc", "pose": [-500.0, -10.0, 32.0, 180, 0, 0], "via": [-542.4, -27.6, 32.0, 180, 0, 0],
         "motion": "circular", "speed": 7,
         "weld": {"arc_on": True, "current_a": 178, "voltage_v": 21.8, "wire_feed_m_min": 7.9}},
        {"name": "Fillet 2", "pose": [-380.0, -10.0, 32.0, 180, 0, 0], "motion": "linear", "speed": 8,
         "weld": {"arc_on": True, "current_a": 185, "voltage_v": 22.4, "wire_feed_m_min": 8.2}},
        {"name": "Retract", "pose": [-380.0, -10.0, 130.0, 180, 0, 0], "motion": "linear", "speed": 60},
        {"name": "Home", "pose": [-486.95, -109.3, 281.7, 180, 0, 90], "motion": "joint", "speed": 90},
    ],
}

PIPE_SADDLE = {
    "id": "pipe-saddle",
    "name": "pipe_saddle",
    "description": "Short straight beads on a saddle joint, with a tilted torch",
    "start_joints": [0, -90, 90, -90, -90, 0],
    "torch_mm": 150.0,
    "work_object": "wobj_fixture",
    "waypoints": [
        {"name": "Approach", "pose": [-470.0, 60.0, 140.0, 180, 15, 0], "motion": "joint", "speed": 90},
        {"name": "Bead start", "pose": [-470.0, 60.0, 40.0, 180, 15, 0], "motion": "linear", "speed": 50},
        {"name": "Bead end", "pose": [-330.0, 60.0, 40.0, 180, 15, 0], "motion": "linear", "speed": 7,
         "weld": {"arc_on": True, "current_a": 165, "voltage_v": 21.0, "wire_feed_m_min": 7.2}},
        {"name": "Retract", "pose": [-330.0, 60.0, 140.0, 180, 15, 0], "motion": "linear", "speed": 60},
        {"name": "Home", "pose": [-486.95, -109.3, 281.7, 180, 0, 90], "motion": "joint", "speed": 90},
    ],
}

_PROGRAMS = {p["id"]: p for p in (BRACKET_FILLET, PIPE_SADDLE)}


def list_programs() -> list[dict]:
    return [{"id": p["id"], "name": p["name"], "description": p["description"],
             "waypoints": len(p["waypoints"])} for p in _PROGRAMS.values()]


def get_program(pid: str) -> dict | None:
    p = _PROGRAMS.get(pid)
    return copy.deepcopy(p) if p else None


def save_program(pid: str, data: dict) -> dict:
    data = copy.deepcopy(data)
    data["id"] = pid
    _PROGRAMS[pid] = data
    return copy.deepcopy(data)
