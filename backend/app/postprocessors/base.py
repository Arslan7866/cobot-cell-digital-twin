from __future__ import annotations

import csv
import io
import json
from abc import ABC, abstractmethod
from typing import Callable

from ..trajectory import WeldProgram

_REGISTRY: dict[str, type["PostProcessor"]] = {}


class PostProcessor(ABC):
    """Base class for controller-specific program exporters."""

    name: str = ""
    label: str = ""
    extension: str = "txt"
    language: str = "text"
    description: str = ""

    def __init__(self, options: dict | None = None):
        self.options = options or {}

    @abstractmethod
    def generate(self, program: WeldProgram, plan: dict) -> str:
        ...

    def filename(self, program: WeldProgram) -> str:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in program.name)
        return f"{safe}.{self.extension}"

    # Helpers shared by the dialects.

    @staticmethod
    def fmt(values, digits: int = 2) -> str:
        return ", ".join(f"{float(v):.{digits}f}" for v in values)

    @staticmethod
    def joint_targets(program: WeldProgram, plan: dict) -> list[list[float]]:
        """Joint solution at the end of each segment, in waypoint order."""
        return [seg["end_joints"] for seg in plan["segments"]]


def register(cls: type[PostProcessor]) -> type[PostProcessor]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} needs a name")
    _REGISTRY[cls.name] = cls
    return cls


def get(name: str, options: dict | None = None) -> PostProcessor:
    try:
        return _REGISTRY[name](options)
    except KeyError:
        raise KeyError(f"unknown post-processor '{name}'") from None


def available() -> list[dict]:
    items = [
        {"name": c.name, "label": c.label, "extension": c.extension,
         "language": c.language, "description": c.description}
        for c in _REGISTRY.values()
    ]
    items += [
        {"name": "json", "label": "Trajectory JSON", "extension": "json",
         "language": "json", "description": "Sampled trajectory with joints, TCP pose and weld schedule"},
        {"name": "csv", "label": "Trajectory CSV", "extension": "csv",
         "language": "csv", "description": "One row per trajectory sample"},
    ]
    return items


def export_trajectory_json(program: WeldProgram, plan: dict) -> str:
    doc = {
        "program": program.name,
        "work_object": program.work_object,
        "torch_mm": program.torch_mm,
        "cycle_time_s": plan["cycle_time_s"],
        "segments": plan["segments"],
        "samples": [
            {"t": s["t"], "joints_deg": s["joints"], "tcp": s["pose"], **s["weld"]}
            for s in plan["samples"]
        ],
    }
    return json.dumps(doc, indent=2)


def export_trajectory_csv(program: WeldProgram, plan: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["t_s", "j1", "j2", "j3", "j4", "j5", "j6", "x", "y", "z",
                "rx", "ry", "rz", "arc_on", "current_a", "voltage_v", "wire_feed_m_min"])
    for s in plan["samples"]:
        wd = s["weld"]
        w.writerow([f"{s['t']:.3f}", *[f"{j:.3f}" for j in s["joints"]],
                    *[f"{p:.3f}" for p in s["pose"]],
                    int(wd["arc_on"]), wd["current_a"], wd["voltage_v"], wd["wire_feed_m_min"]])
    return buf.getvalue()


DATA_EXPORTERS: dict[str, Callable[[WeldProgram, dict], str]] = {
    "json": export_trajectory_json,
    "csv": export_trajectory_csv,
}
