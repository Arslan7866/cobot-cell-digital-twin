"""ABB RAPID module using the joint targets solved by the planner."""
from __future__ import annotations

from ..kinematics import rpy_to_matrix
from ..trajectory import matrix_to_quat
from ..trajectory import WeldProgram
from .base import PostProcessor, register


def _orient(pose) -> str:
    q = matrix_to_quat(rpy_to_matrix(*pose[3:]))
    return "[" + ", ".join(f"{v:.5f}" for v in q) + "]"


def _robtarget(pose) -> str:
    x, y, z = pose[:3]
    return f"[[{x:.2f}, {y:.2f}, {z:.2f}], {_orient(pose)}, [0, 0, 0, 0], [9E9, 9E9, 9E9, 9E9, 9E9, 9E9]]"


@register
class RapidPostProcessor(PostProcessor):
    name = "rapid"
    label = "RAPID (ABB)"
    extension = "mod"
    language = "rapid"
    description = "RAPID module with MoveJ, MoveL, MoveC and ArcL weld instructions"

    def generate(self, program: WeldProgram, plan: dict) -> str:
        proc = "".join(ch if ch.isalnum() else "_" for ch in program.name)
        lines = [
            f"MODULE {proc}_mod",
            f"    ! cycle time estimate {plan['cycle_time_s']:.1f} s",
            f"    PERS tooldata tWeldTorch := [TRUE, [[0, 0, {program.torch_mm:.1f}], [1, 0, 0, 0]], "
            "[1.2, [0, 0, 60], [1, 0, 0, 0], 0, 0, 0]];",
            "",
            f"    PROC {proc}()",
            f"        MoveAbsJ [{self.fmt(program.start_joints)}, 9E9], v200, fine, tWeldTorch;",
        ]
        arc_on = False
        targets = self.joint_targets(program, plan)
        for wp, seg, q in zip(program.waypoints, plan["segments"], targets):
            lines.append(f"        ! {wp.name}")
            target = _robtarget(wp.pose)
            if wp.weld.arc_on and not arc_on:
                lines.append(
                    f"        ArcLStart {target}, v{wp.speed:.0f}, "
                    f"seam{wp.weld.current_a:.0f}, weld{wp.weld.voltage_v:.0f}, fine, tWeldTorch;")
                arc_on = True
                continue
            if not wp.weld.arc_on and arc_on:
                lines.append(f"        ArcLEnd {target}, v{wp.speed:.0f}, seam_end, weld_end, fine, tWeldTorch;")
                arc_on = False
                continue
            if seg["motion"] == "joint":
                lines.append(f"        MoveAbsJ [{self.fmt(q)}, 9E9], v{wp.speed * 2:.0f}, z10, tWeldTorch;")
            elif seg["motion"] == "circular" and wp.via:
                move = "ArcC" if arc_on else "MoveC"
                if arc_on:
                    lines.append(
                        f"        ArcC {_robtarget(wp.via)}, {target}, v{wp.speed:.0f}, "
                        f"seam{wp.weld.current_a:.0f}, weld{wp.weld.voltage_v:.0f}, z1, tWeldTorch;")
                else:
                    lines.append(f"        {move} {_robtarget(wp.via)}, {target}, v{wp.speed:.0f}, z1, tWeldTorch;")
            elif arc_on:
                lines.append(
                    f"        ArcL {target}, v{wp.speed:.0f}, seam{wp.weld.current_a:.0f}, "
                    f"weld{wp.weld.voltage_v:.0f}, z1, tWeldTorch;")
            else:
                zone = f"z{wp.blend_mm:.0f}" if wp.blend_mm > 0 else "fine"
                lines.append(f"        MoveL {target}, v{wp.speed:.0f}, {zone}, tWeldTorch;")
        if arc_on:
            lines.append("        ArcLEnd " + _robtarget(program.waypoints[-1].pose) +
                         ", v100, seam_end, weld_end, fine, tWeldTorch;")
        lines += ["    ENDPROC", "ENDMODULE", ""]
        return "\n".join(lines)
