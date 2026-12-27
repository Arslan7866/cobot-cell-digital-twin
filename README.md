# Cobot cell digital twin

Offline programming and simulation for a 6-axis welding cell. You lay out a weld seam as waypoints, the planner solves the arm motion and checks it for joint limits and singularities, and the result can be played back on a 3D model of the cell or exported as a robot program.

![3D view of the cell during a weld](docs/screenshots/digital-twin-3d.png)

## What it does

- Forward kinematics from the standard DH table of the arm, including the 150 mm torch.
- Inverse kinematics with damped least squares. It starts from the previous solution so the arm stays in the same configuration along a path, and gives up early on targets outside the workspace.
- Trajectory planning for joint, linear and circular (three-point arc) moves with trapezoidal speed profiles, travel speed per waypoint and an arc strike delay.
- Weld schedules per waypoint: arc on/off, current, voltage and wire feed.
- Safety checks on every trajectory sample: joint limits, wrist, elbow and shoulder singularities, and unreachable points.
- Cycle time, arc time and weld length estimates.
- Program export through post-processors. DRL-style cobot script, G-code and ABB RAPID are included, plus JSON and CSV trajectory dumps.
- A live stream of the trajectory over a WebSocket (`/ws/sim`) with play, pause and speed control.

## Screens

Segment timing from the planner, with the solved joint target at the end of each move:

![Segment table](docs/screenshots/path-planner.png)

Exported RAPID module for the bracket fillet program:

![Program export](docs/screenshots/program-export.png)

## Running it

Backend (Python 3.11 or newer):

    cd backend
    python -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app.main:app --port 5104 --reload

Frontend (Node 20 or newer), in another terminal:

    cd frontend
    npm install
    npm run dev

Then open http://localhost:5174. The dev server proxies `/api` and `/ws` to port 5104.

With Docker:

    docker compose up --build

The UI is then on http://localhost:5174 and the API on http://localhost:5104.

## Using the UI

- Pick a program in the top bar. `bracket_fillet` welds around a stiffener rib with a corner arc, `pipe_saddle` is a short straight bead with a tilted torch.
- Play, pause, step and speed controls are under the 3D view. The orange bars on the timeline mark the parts of the cycle where the arc is on.
- Switch the left panel to Jog to move J1 to J6 by hand. In Sim mode the sliders follow the playback.
- Edit waypoint positions, motion type, speed and arc state in the Weld path tab, then press Re-plan.
- The Program export tab lists the available post-processors and lets you download the generated file.

Drag to orbit the 3D view, scroll to zoom. ISO, TOP and FRONT reset the camera.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/robot` | DH parameters, joint limits, cell layout |
| POST | `/api/kinematics/fk` | Joint angles to TCP pose and link frames |
| POST | `/api/kinematics/ik` | TCP pose to joint angles |
| GET | `/api/programs` | Stored programs |
| GET/PUT | `/api/programs/{id}` | Read or replace a program |
| POST | `/api/plan` | Plan a program, returns samples, segments, checks and cycle time |
| GET | `/api/postprocessors` | Registered exporters |
| POST | `/api/export` | Export a program with a chosen post-processor |
| WS | `/ws/sim` | Stream trajectory samples |

Waypoint format:

    {
      "name": "Corner arc",
      "pose": [-500.0, -10.0, 32.0, 180, 0, 0],
      "via": [-542.4, -27.6, 32.0, 180, 0, 0],
      "motion": "circular",
      "speed": 7,
      "weld": {"arc_on": true, "current_a": 178, "voltage_v": 21.8, "wire_feed_m_min": 7.9}
    }

Poses are `[x, y, z, rx, ry, rz]` in mm and degrees, with fixed-axis roll, pitch and yaw.

## Adding a post-processor

Subclass `PostProcessor` in `backend/app/postprocessors/`, implement `generate`, and decorate the class with `@register`. Import the module in `postprocessors/__init__.py`. It then shows up in `/api/postprocessors` and in the export tab.

    from .base import PostProcessor, register

    @register
    class MyPost(PostProcessor):
        name = "my_controller"
        label = "My controller"
        extension = "prg"

        def generate(self, program, plan):
            lines = []
            for wp, seg in zip(program.waypoints, plan["segments"]):
                lines.append(f"MOVE {wp.motion} {self.fmt(wp.pose)}")
            return "\n".join(lines)

`plan["segments"]` has the solved joint target for each waypoint, so a dialect that needs joint moves can use those directly.

## Tests

    cd backend
    pytest

The tests cover FK, IK round trips, joint limit rejection, singularity flags, line and arc interpolation, cycle time, unreachable targets, the API endpoints, each export format, registering a custom post-processor, and the WebSocket stream.

## Layout

    backend/
      app/
        kinematics.py       DH forward kinematics, Jacobian, damped least-squares IK
        trajectory.py       seam interpolation, speed profiles, checks, cycle time
        programs.py         sample programs and cell layout
        postprocessors/     exporter base class, registry, DRL, G-code, RAPID
        main.py             FastAPI routes and WebSocket
      tests/
    frontend/
      src/
        kinematics.ts       same DH model, used to draw the arm
        scene.ts            Three.js cell, robot, seam and arc effects
        App.tsx             panels, playback, waypoint editor, export view
    docs/screenshots/
    tools/capture.py        regenerates the screenshots with headless Chromium

## Notes

The arm model uses the link dimensions of a typical 6-axis cobot in the 5 kg class. The generated robot programs are a starting point and should be checked on the real controller before running them, especially tool data, work object and weld data names in RAPID.
