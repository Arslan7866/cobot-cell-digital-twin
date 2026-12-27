"""Plain G-code with welding M-codes, for gantry welders and cell controllers
that accept RS-274 style input. Orientation is written as A/B/C."""
from __future__ import annotations

from ..trajectory import WeldProgram, fit_arc
from .base import PostProcessor, register


@register
class GcodePostProcessor(PostProcessor):
    name = "gcode"
    label = "G-code"
    extension = "nc"
    language = "gcode"
    description = "RS-274 G-code, G1 linear and G2/G3 arc moves, M62/M63 arc control"

    def generate(self, program: WeldProgram, plan: dict) -> str:
        lines = [
            f"({program.name})",
            f"(cycle time estimate {plan['cycle_time_s']:.1f} s)",
            "G21 (mm)",
            "G90 (absolute)",
            "G94 (feed per minute)",
            "M63 (arc off)",
        ]
        arc_on = False
        n = 10
        targets = self.joint_targets(program, plan)
        prev = None
        for wp, seg, q in zip(program.waypoints, plan["segments"], targets):
            x, y, z, a, b, c = wp.pose
            feed = wp.speed * 60.0  # mm/s to mm/min
            lines.append(f"({wp.name})")
            if wp.weld.arc_on and not arc_on:
                lines.append(
                    f"N{n} M62 (arc on) S{wp.weld.current_a:.0f} "
                    f"(V={wp.weld.voltage_v:.1f} WFS={wp.weld.wire_feed_m_min:.1f})")
                n += 10
                arc_on = True
            elif not wp.weld.arc_on and arc_on:
                lines.append(f"N{n} M63 (arc off)")
                n += 10
                arc_on = False

            if seg["motion"] == "joint":
                lines.append(f"N{n} G0 X{x:.3f} Y{y:.3f} Z{z:.3f} A{a:.3f} B{b:.3f} C{c:.3f}")
            elif seg["motion"] == "circular" and wp.via and prev is not None:
                arc = fit_arc(prev, wp.via, wp.pose)
                # I/J are the centre offsets from the start of the move.
                i = arc.center[0] - prev[0] if arc else 0.0
                j = arc.center[1] - prev[1] if arc else 0.0
                code = "G3" if self._ccw(prev, wp.via, wp.pose) else "G2"
                lines.append(
                    f"N{n} {code} X{x:.3f} Y{y:.3f} Z{z:.3f} I{i:.3f} J{j:.3f} F{feed:.0f}")
            else:
                code = "G1" if wp.weld.arc_on else "G0"
                f = f" F{feed:.0f}" if code == "G1" else ""
                lines.append(f"N{n} {code} X{x:.3f} Y{y:.3f} Z{z:.3f} A{a:.3f} B{b:.3f} C{c:.3f}{f}")
            n += 10
            prev = wp.pose
        if arc_on:
            lines.append(f"N{n} M63 (arc off)")
        lines.append("M30")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _ccw(p0, via, p1) -> bool:
        return (via[0] - p0[0]) * (p1[1] - p0[1]) - (via[1] - p0[1]) * (p1[0] - p0[0]) > 0
