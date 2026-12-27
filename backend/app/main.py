"""HTTP and WebSocket API for the welding cell twin."""
from __future__ import annotations

import asyncio

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import postprocessors as pp
from .kinematics import (
    DH_TABLE,
    JOINT_LIMITS_DEG,
    TORCH_LENGTH,
    forward_kinematics,
    inverse_kinematics,
    limit_violations,
    link_frames,
    matrix_to_pose,
    singularity_report,
)
from .programs import CELL, get_program, list_programs, save_program
from .trajectory import WeldProgram, plan_program

app = FastAPI(title="Welding cell twin API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class JointsIn(BaseModel):
    joints: list[float] = Field(min_length=6, max_length=6)
    torch_mm: float = TORCH_LENGTH


class IKIn(BaseModel):
    pose: list[float] = Field(min_length=6, max_length=6)
    seed: list[float] | None = None
    torch_mm: float = TORCH_LENGTH


class PlanIn(BaseModel):
    program: dict


class ExportIn(BaseModel):
    program: dict
    processor: str = "drl"
    options: dict = Field(default_factory=dict)


def _frames_payload(joints, torch):
    frames = link_frames(joints)
    tcp = forward_kinematics(joints, torch)
    return {
        "joints": [float(j) for j in joints],
        "frames": [
            {"origin": [round(float(v), 3) for v in f[:3, 3]],
             "rotation": [[round(float(v), 6) for v in row] for row in f[:3, :3]]}
            for f in frames
        ],
        "flange": [round(float(v), 3) for v in frames[-1][:3, 3]],
        "tcp": [round(v, 3) for v in matrix_to_pose(tcp)],
        "limit_violations": limit_violations(joints),
        "singularity": _clean(singularity_report(joints)),
    }


def _clean(d: dict) -> dict:
    return {k: (bool(v) if isinstance(v, np.bool_) else float(v) if isinstance(v, np.floating) else v)
            for k, v in d.items()}


def _plan_or_400(data: dict) -> tuple[WeldProgram, dict]:
    try:
        program = WeldProgram.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"bad program: {exc}") from None
    if not program.waypoints:
        raise HTTPException(status_code=422, detail="program has no waypoints")
    return program, plan_program(program)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/robot")
def robot():
    return {
        "name": "6-axis welding arm",
        "dh": [{"a": a, "alpha_deg": float(np.rad2deg(al)), "d": d} for a, al, d, _ in DH_TABLE],
        "torch_mm": TORCH_LENGTH,
        "joint_limits_deg": JOINT_LIMITS_DEG.tolist(),
        "cell": CELL,
    }


@app.post("/api/kinematics/fk")
def fk(body: JointsIn):
    return _frames_payload(body.joints, body.torch_mm)


@app.post("/api/kinematics/ik")
def ik(body: IKIn):
    res = inverse_kinematics(body.pose, seed_deg=body.seed, torch=body.torch_mm)
    out = {
        "success": res.success,
        "joints": [round(j, 4) for j in res.joints],
        "iterations": res.iterations,
        "position_error_mm": res.position_error,
        "orientation_error_rad": res.orientation_error,
        "message": res.message,
        "limit_hits": res.limit_hits,
    }
    if res.success:
        out["singularity"] = _clean(singularity_report(res.joints))
    return out


@app.get("/api/programs")
def programs():
    return list_programs()


@app.get("/api/programs/{pid}")
def program(pid: str):
    p = get_program(pid)
    if p is None:
        raise HTTPException(status_code=404, detail="program not found")
    return p


@app.put("/api/programs/{pid}")
def update_program(pid: str, body: dict):
    return save_program(pid, body)


@app.post("/api/plan")
def plan(body: PlanIn):
    _, result = _plan_or_400(body.program)
    return result


@app.get("/api/postprocessors")
def postprocessors():
    return pp.available()


@app.post("/api/export")
def export(body: ExportIn):
    program, result = _plan_or_400(body.program)
    if body.processor in pp.base.DATA_EXPORTERS:
        text = pp.base.DATA_EXPORTERS[body.processor](program, result)
        ext = "json" if body.processor == "json" else "csv"
        safe = program.name
        filename = f"{safe}.{ext}"
    else:
        try:
            proc = pp.get(body.processor, body.options)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        text = proc.generate(program, result)
        filename = proc.filename(program)
    return {
        "processor": body.processor,
        "filename": filename,
        "content": text,
        "lines": text.count("\n") + 1,
        "cycle_time_s": result["cycle_time_s"],
        "issues": result["issues"],
    }


@app.get("/api/export/{pid}/{processor}", response_class=PlainTextResponse)
def export_file(pid: str, processor: str):
    p = get_program(pid)
    if p is None:
        raise HTTPException(status_code=404, detail="program not found")
    body = ExportIn(program=p, processor=processor)
    return export(body)["content"]


@app.websocket("/ws/sim")
async def sim(ws: WebSocket):
    """Streams a planned trajectory.

    Client sends {"program": {...}, "speed": 1.0}. Playback speed can be
    changed while running with {"command": "speed", "value": 4} and paused or
    resumed with {"command": "pause"} / {"command": "resume"}.
    """
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            if "program" not in msg:
                continue
            try:
                program = WeldProgram.from_dict(msg["program"])
                result = plan_program(program)
            except Exception as exc:  # malformed program from the client
                await ws.send_json({"type": "error", "detail": str(exc)})
                continue
            speed = float(msg.get("speed", 1.0))
            paused = False
            await ws.send_json({"type": "planned", "cycle_time_s": result["cycle_time_s"],
                                "samples": len(result["samples"])})
            samples = result["samples"]
            i = 0
            while i < len(samples):
                # Check for control messages without blocking the stream.
                try:
                    ctrl = await asyncio.wait_for(ws.receive_json(), timeout=0.001)
                    cmd = ctrl.get("command")
                    if cmd == "pause":
                        paused = True
                    elif cmd == "resume":
                        paused = False
                    elif cmd == "speed":
                        speed = max(0.1, float(ctrl.get("value", 1.0)))
                    elif cmd == "stop":
                        break
                    elif "program" in ctrl:
                        program = WeldProgram.from_dict(ctrl["program"])
                        result = plan_program(program)
                        samples = result["samples"]
                        i = 0
                        continue
                except asyncio.TimeoutError:
                    pass
                if paused:
                    await asyncio.sleep(0.05)
                    continue
                s = samples[i]
                await ws.send_json({"type": "sample", "index": i, **s})
                if i + 1 < len(samples):
                    dt = samples[i + 1]["t"] - s["t"]
                    await asyncio.sleep(max(dt, 0.0) / speed)
                i += 1
            await ws.send_json({"type": "done"})
    except WebSocketDisconnect:
        return
