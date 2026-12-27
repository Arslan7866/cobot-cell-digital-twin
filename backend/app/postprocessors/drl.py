"""DRL-style script for cobot controllers that use a Python-like motion language."""
from __future__ import annotations

from ..trajectory import WeldProgram
from .base import PostProcessor, register


@register
class DrlPostProcessor(PostProcessor):
    name = "drl"
    label = "DRL (cobot)"
    extension = "drl"
    language = "python"
    description = "Python-style cobot script with movej, movel, movec and arc on/off calls"

    def generate(self, program: WeldProgram, plan: dict) -> str:
        travel_v = float(self.options.get("travel_speed", 80))
        lines = [
            f"# {program.name}",
            f"# cycle time estimate {plan['cycle_time_s']:.1f} s, weld length {plan['weld_length_mm']:.1f} mm",
            "",
            f"set_tcp([0.0, 0.0, {program.torch_mm:.1f}, 0.0, 0.0, 0.0])",
            f"set_work_object(\"{program.work_object}\")",
            "",
            f"movej([{self.fmt(program.start_joints)}], vel=60, acc=80)",
        ]
        arc_on = False
        targets = self.joint_targets(program, plan)
        for wp, seg, q in zip(program.waypoints, plan["segments"], targets):
            lines.append("")
            lines.append(f"# {wp.name}")
            if wp.weld.arc_on and not arc_on:
                lines.append(
                    f"arc_on(current={wp.weld.current_a:.0f}, voltage={wp.weld.voltage_v:.1f}, "
                    f"wire_feed={wp.weld.wire_feed_m_min:.1f})")
                arc_on = True
            elif not wp.weld.arc_on and arc_on:
                lines.append("arc_off()")
                arc_on = False

            if seg["motion"] == "joint":
                lines.append(f"movej([{self.fmt(q)}], vel={wp.speed:.0f}, acc=120)")
            elif seg["motion"] == "circular" and wp.via:
                lines.append(
                    f"movec(posx([{self.fmt(wp.via)}]), posx([{self.fmt(wp.pose)}]), "
                    f"vel={wp.speed:.1f}, acc=100)")
            else:
                v = wp.speed if wp.weld.arc_on else max(wp.speed, travel_v)
                blend = f", radius={wp.blend_mm:.1f}" if wp.blend_mm > 0 else ""
                lines.append(f"movel(posx([{self.fmt(wp.pose)}]), vel={v:.1f}, acc=200{blend})")
        if arc_on:
            lines.append("arc_off()")
        lines.append("")
        return "\n".join(lines)
