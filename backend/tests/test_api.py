import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.postprocessors import base
from app.postprocessors.base import PostProcessor, register

client = TestClient(app)


def test_health_and_robot():
    assert client.get("/api/health").json() == {"status": "ok"}
    robot = client.get("/api/robot").json()
    assert len(robot["dh"]) == 6
    assert robot["torch_mm"] == 150.0


def test_fk_endpoint():
    r = client.post("/api/kinematics/fk", json={"joints": [0, -90, 90, -90, -90, 0]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["frames"]) == 7
    assert body["tcp"][:3] == pytest.approx([-486.95, -109.3, 281.7], abs=0.01)
    assert body["limit_violations"] == []


def test_fk_rejects_wrong_joint_count():
    r = client.post("/api/kinematics/fk", json={"joints": [0, 0, 0]})
    assert r.status_code == 422


def test_ik_endpoint_round_trip():
    fk = client.post("/api/kinematics/fk", json={"joints": [25, -70, 95, -115, -80, 10]}).json()
    r = client.post("/api/kinematics/ik", json={"pose": fk["tcp"], "seed": [20, -70, 95, -115, -80, 10]})
    body = r.json()
    assert body["success"]
    assert body["joints"] == pytest.approx([25, -70, 95, -115, -80, 10], abs=0.01)


def test_program_listing_and_fetch():
    ids = [p["id"] for p in client.get("/api/programs").json()]
    assert "bracket-fillet" in ids
    prog = client.get("/api/programs/bracket-fillet").json()
    assert len(prog["waypoints"]) == 7
    assert client.get("/api/programs/missing").status_code == 404


def test_plan_endpoint():
    prog = client.get("/api/programs/bracket-fillet").json()
    plan = client.post("/api/plan", json={"program": prog}).json()
    assert plan["safe"]
    assert plan["cycle_time_s"] > 50
    assert plan["samples"][0]["joints"] == pytest.approx(prog["start_joints"])


def test_plan_rejects_empty_program():
    r = client.post("/api/plan", json={"program": {"name": "x", "waypoints": []}})
    assert r.status_code == 422


def test_postprocessor_list_has_builtin_dialects():
    names = {p["name"] for p in client.get("/api/postprocessors").json()}
    assert {"drl", "gcode", "rapid", "json", "csv"} <= names


@pytest.mark.parametrize("proc,marker", [
    ("drl", "movec("),
    ("gcode", "G2"),
    ("rapid", "ArcLStart"),
    ("json", "\"joints_deg\""),
    ("csv", "t_s,j1"),
])
def test_export_formats(proc, marker):
    prog = client.get("/api/programs/bracket-fillet").json()
    r = client.post("/api/export", json={"program": prog, "processor": proc})
    assert r.status_code == 200
    body = r.json()
    assert marker in body["content"]
    assert body["filename"].startswith("bracket_fillet.")


def test_export_unknown_processor():
    prog = client.get("/api/programs/bracket-fillet").json()
    r = client.post("/api/export", json={"program": prog, "processor": "nope"})
    assert r.status_code == 404


def test_custom_postprocessor_plugin():
    @register
    class UpperPost(PostProcessor):
        name = "test_upper"
        label = "Test"
        extension = "up"

        def generate(self, program, plan):
            return program.name.upper()

    try:
        prog = client.get("/api/programs/pipe-saddle").json()
        body = client.post("/api/export", json={"program": prog, "processor": "test_upper"}).json()
        assert body["content"] == "PIPE_SADDLE"
        assert body["filename"] == "pipe_saddle.up"
    finally:
        base._REGISTRY.pop("test_upper", None)


def test_websocket_streams_samples():
    prog = client.get("/api/programs/pipe-saddle").json()
    with client.websocket_connect("/ws/sim") as ws:
        ws.send_json({"program": prog, "speed": 50})
        first = ws.receive_json()
        assert first["type"] == "planned"
        sample = ws.receive_json()
        assert sample["type"] == "sample"
        assert len(sample["joints"]) == 6
        ws.send_json({"command": "stop"})
