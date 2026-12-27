import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { axis, linkFrames, origin, tcpOf, type Vec3 } from "./kinematics";
import type { CellLayout, Sample } from "./types";

// Robot coordinates are Z-up, Three.js is Y-up.
function toScene(p: Vec3 | number[]): THREE.Vector3 {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}

const UP = new THREE.Vector3(0, 1, 0);

function cylinderBetween(mesh: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  mesh.scale.set(1, Math.max(len, 0.001), 1);
  if (len > 1e-6) mesh.quaternion.setFromUnitVectors(UP, dir.normalize());
}

function mat(color: number, metalness = 0.4, roughness = 0.45, extra: THREE.MeshStandardMaterialParameters = {}) {
  return new THREE.MeshStandardMaterial({ color, metalness, roughness, ...extra });
}

export class CellScene {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  robot = new THREE.Group();
  private links: THREE.Mesh[] = [];
  private jointBodies: THREE.Group[] = [];
  private torch = new THREE.Group();
  private seamDone: THREE.Mesh | null = null;
  private seamPlanned: THREE.Line | null = null;
  private seamPoints: THREE.Vector3[] = [];
  private arcLight = new THREE.PointLight(0xbfe0ff, 0, 900, 1.6);
  private arcCore: THREE.Mesh;
  private sparks: THREE.Points;
  private sparkVel: Float32Array;
  private sparkLife: Float32Array;
  private markers = new THREE.Group();
  private raf = 0;
  private lastTime = performance.now();
  private arcOn = false;
  private disposed = false;
  showFrames = false;
  private frameAxes: THREE.AxesHelper[] = [];

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    this.scene.background = new THREE.Color(0x0d1117);
    this.scene.fog = new THREE.Fog(0x0d1117, 3200, 6500);

    this.camera = new THREE.PerspectiveCamera(38, 1, 10, 12000);
    this.camera.position.set(-1280, 640, -820);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(-380, 170, 80);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 500;
    this.controls.maxDistance = 4500;

    this.buildLights();
    this.buildFloor();
    this.buildRobot();

    this.arcCore = new THREE.Mesh(
      new THREE.SphereGeometry(7, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xeaf6ff, transparent: true, opacity: 0 }),
    );
    this.scene.add(this.arcCore, this.arcLight);

    const count = 90;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    this.sparkVel = new Float32Array(count * 3);
    this.sparkLife = new Float32Array(count);
    this.sparks = new THREE.Points(
      geo,
      new THREE.PointsMaterial({
        color: 0xffc46b,
        size: 5,
        transparent: true,
        opacity: 0.95,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.sparks.frustumCulled = false;
    this.scene.add(this.sparks, this.markers);
    this.setJoints([0, -90, 90, -90, -90, 0]);

    this.resize();
    this.loop();
  }

  private buildLights() {
    this.scene.add(new THREE.HemisphereLight(0xc9d6e3, 0x1a1f26, 0.9));
    const key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(-900, 1800, 1200);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    const cam = key.shadow.camera;
    cam.left = -1400; cam.right = 1400; cam.top = 1400; cam.bottom = -1400;
    cam.near = 200; cam.far = 5000;
    key.shadow.bias = -0.0004;
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x8fb3d9, 0.6);
    fill.position.set(1200, 700, -900);
    this.scene.add(fill);
  }

  private buildFloor() {
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(9000, 9000),
      mat(0x11161d, 0.1, 0.95),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -760;
    floor.receiveShadow = true;
    this.scene.add(floor);

    const grid = new THREE.GridHelper(8000, 80, 0x2f3b4a, 0x1d2631);
    grid.position.y = -759;
    this.scene.add(grid);
    const fine = new THREE.GridHelper(8000, 400, 0x182029, 0x161d25);
    fine.position.y = -759.5;
    this.scene.add(fine);
  }

  buildCell(cell: CellLayout) {
    const steel = mat(0x4b5563, 0.6, 0.5);
    const plate = mat(0x7b8794, 0.55, 0.42);
    const dark = mat(0x2b323b, 0.5, 0.55);

    // Pedestal under the robot down to the floor.
    const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(150, 190, 760, 40), dark);
    pedestal.position.set(0, -380, 0);
    pedestal.castShadow = pedestal.receiveShadow = true;
    this.scene.add(pedestal);

    const t = cell.table;
    const [tw, td, th] = t.size;
    const table = new THREE.Mesh(new THREE.BoxGeometry(tw, th, td), steel);
    table.position.copy(toScene(t.center));
    table.castShadow = table.receiveShadow = true;
    this.scene.add(table);
    const legH = t.center[2] - th / 2 - cell.floor_z;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(60, legH, 60), dark);
      leg.position.copy(toScene([
        t.center[0] + sx * (tw / 2 - 70),
        t.center[1] + sy * (td / 2 - 70),
        cell.floor_z + legH / 2,
      ]));
      leg.castShadow = true;
      this.scene.add(leg);
    }
    // Edge strip so the table reads as a solid bench from a distance.
    const strip = new THREE.Mesh(new THREE.BoxGeometry(tw + 2, 6, td + 2), mat(0x6b7280, 0.6, 0.4));
    strip.position.copy(toScene([t.center[0], t.center[1], t.center[2] + th / 2 - 3]));
    this.scene.add(strip);

    const f = cell.fixture_plate;
    const fixture = new THREE.Mesh(new THREE.BoxGeometry(f.size[0], f.size[2], f.size[1]), mat(0x3a434d, 0.5, 0.6));
    fixture.position.copy(toScene([f.center[0], f.center[1], f.center[2]]));
    fixture.receiveShadow = true;
    this.scene.add(fixture);
    // Tapped hole pattern on the fixture plate
    const holeMat = mat(0x1c2229, 0.3, 0.8);
    for (let x = -f.size[0] / 2 + 25; x < f.size[0] / 2 - 10; x += 50) {
      for (let y = -f.size[1] / 2 + 25; y < f.size[1] / 2 - 10; y += 50) {
        const hole = new THREE.Mesh(new THREE.CylinderGeometry(5, 5, 1.5, 10), holeMat);
        hole.position.copy(toScene([f.center[0] + x, f.center[1] + y, f.center[2] + f.size[2] / 2 + 0.4]));
        this.scene.add(hole);
      }
    }

    const b = cell.base_plate;
    const basePlate = new THREE.Mesh(new THREE.BoxGeometry(b.size[0], b.size[2], b.size[1]), plate);
    basePlate.position.copy(toScene([
      b.origin[0] + b.size[0] / 2,
      b.origin[1] + b.size[1] / 2,
      b.origin[2] + b.size[2] / 2,
    ]));
    basePlate.castShadow = basePlate.receiveShadow = true;
    this.scene.add(basePlate);

    this.buildRib(cell);

    for (const c of cell.clamps) {
      const g = new THREE.Group();
      const body = new THREE.Mesh(new THREE.BoxGeometry(34, 70, 34), mat(0xc2410c, 0.3, 0.5));
      body.position.y = 35;
      const arm = new THREE.Mesh(new THREE.BoxGeometry(90, 14, 26), mat(0x9ca3af, 0.7, 0.35));
      arm.position.set(30, 62, 0);
      const screw = new THREE.Mesh(new THREE.CylinderGeometry(6, 6, 50, 12), mat(0xd1d5db, 0.8, 0.3));
      screw.position.set(62, 45, 0);
      g.add(body, arm, screw);
      g.position.copy(toScene(c.position));
      g.rotation.y = THREE.MathUtils.degToRad(c.rotation);
      g.traverse((o) => { o.castShadow = true; });
      this.scene.add(g);
    }
  }

  private buildRib(cell: CellLayout) {
    const r = cell.rib;
    const ribMat = mat(0x8a95a1, 0.55, 0.4);
    const h = r.height;
    const th = r.thickness;
    // Rib centre line runs along the seam offset by half the thickness plus a
    // small gap. The seam is at x = -560 on the first leg and y = -10 on the second.
    const legA = Math.abs(r.corner[1] - r.start[1]);
    const a = new THREE.Mesh(new THREE.BoxGeometry(th, h, legA - r.corner_radius + 10), ribMat);
    a.position.copy(toScene([r.start[0], (r.start[1] + r.corner[1] - r.corner_radius) / 2 + 5, r.z + h / 2]));
    const legB = Math.abs(r.end[0] - r.corner[0]);
    const b = new THREE.Mesh(new THREE.BoxGeometry(legB - r.corner_radius, h, th), ribMat);
    b.position.copy(toScene([(r.corner[0] + r.corner_radius + r.end[0]) / 2, r.corner[1], r.z + h / 2]));

    // Quarter bend at the corner, built as a curved extrusion.
    const shape = new THREE.Shape();
    const ro = r.corner_radius + th / 2;
    const ri = r.corner_radius - th / 2;
    shape.absarc(0, 0, ro, Math.PI, Math.PI * 1.5, false);
    shape.absarc(0, 0, ri, Math.PI * 1.5, Math.PI, true);
    const bend = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth: h, bevelEnabled: false, curveSegments: 32 }), ribMat);
    bend.rotation.x = -Math.PI / 2;
    bend.position.copy(toScene([r.corner[0] + r.corner_radius, r.corner[1] - r.corner_radius, r.z]));
    for (const m of [a, b, bend]) {
      m.castShadow = m.receiveShadow = true;
      this.scene.add(m);
    }
  }

  private buildRobot() {
    const yellow = mat(0xd9a521, 0.35, 0.38);
    const shell = mat(0xe5e7eb, 0.25, 0.42);
    const dark = mat(0x262c33, 0.5, 0.45);
    const jointMat = mat(0x30363d, 0.55, 0.4);

    const base = new THREE.Mesh(new THREE.CylinderGeometry(78, 92, 50, 48), dark);
    base.position.y = 25;
    const baseRing = new THREE.Mesh(new THREE.CylinderGeometry(70, 70, 44, 48), yellow);
    baseRing.position.y = 70;
    this.robot.add(base, baseRing);

    // Link tubes between consecutive joint origins, updated every frame.
    const radii = [0, 62, 56, 48, 40, 38];
    for (let i = 0; i < 6; i++) {
      const m = new THREE.Mesh(new THREE.CylinderGeometry(radii[i] || 40, radii[i] || 40, 1, 32), i % 2 ? yellow : shell);
      m.castShadow = true;
      this.links.push(m);
      this.robot.add(m);
    }
    for (let i = 0; i < 6; i++) {
      const g = new THREE.Group();
      const r = [66, 64, 56, 46, 42, 40][i];
      const body = new THREE.Mesh(new THREE.CylinderGeometry(r, r, r * 1.7, 40), i < 2 ? jointMat : yellow);
      body.castShadow = true;
      const cap = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.62, r * 0.62, r * 1.74, 32), dark);
      g.add(body, cap);
      const axes = new THREE.AxesHelper(120);
      axes.visible = false;
      g.add(axes);
      this.frameAxes.push(axes);
      this.jointBodies.push(g);
      this.robot.add(g);
    }

    // Wrist flange and torch.
    const flange = new THREE.Mesh(new THREE.CylinderGeometry(32, 32, 14, 32), mat(0xb8c0c8, 0.8, 0.3));
    flange.position.y = 7;
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(17, 20, 70, 24), dark);
    neck.position.y = 45;
    const body = new THREE.Mesh(new THREE.CylinderGeometry(13, 15, 55, 24), mat(0x1f6feb, 0.3, 0.45));
    body.position.y = 105;
    const nozzle = new THREE.Mesh(new THREE.CylinderGeometry(8, 11, 28, 24), mat(0xb87333, 0.85, 0.3));
    nozzle.position.y = 136;
    const tip = new THREE.Mesh(new THREE.CylinderGeometry(1.2, 1.2, 12, 8), mat(0xd1d5db, 0.9, 0.2));
    tip.position.y = 150;
    this.torch.add(flange, neck, body, nozzle, tip);
    this.robot.add(this.torch);

    this.scene.add(this.robot);
  }

  setJoints(joints: number[]) {
    const frames = linkFrames(joints);
    const pts = frames.map((f) => toScene(origin(f)));

    // Joint bodies sit at the frame before the joint and spin about that
    // frame's Z axis.
    for (let i = 0; i < 6; i++) {
      const f = frames[i];
      const g = this.jointBodies[i];
      const z = toScene(axis(f, 2)).normalize();
      g.position.copy(pts[i]);
      g.quaternion.setFromUnitVectors(UP, z);
    }

    // Shoulder: base top up to joint 2.
    cylinderBetween(this.links[1], pts[1], pts[2]);
    // Upper arm and forearm.
    cylinderBetween(this.links[2], pts[2], pts[3]);
    cylinderBetween(this.links[3], pts[3], pts[4]);
    // Wrist offsets are short; draw them anyway so the chain is continuous.
    cylinderBetween(this.links[4], pts[4], pts[5]);
    cylinderBetween(this.links[5], pts[5], pts[6]);
    this.links[0].visible = false;

    const flange = frames[6];
    const z = toScene(axis(flange, 2)).normalize();
    this.torch.position.copy(pts[6]);
    this.torch.quaternion.setFromUnitVectors(UP, z);

    const tcp = toScene(tcpOf(joints));
    this.arcCore.position.copy(tcp);
    this.arcLight.position.copy(tcp).add(new THREE.Vector3(0, 20, 0));
  }

  setFrameAxes(show: boolean) {
    this.showFrames = show;
    this.frameAxes.forEach((a) => (a.visible = show));
  }

  setSeam(samples: Sample[], waypoints: { pose: number[]; name: string }[]) {
    if (this.seamDone) {
      this.scene.remove(this.seamDone);
      this.seamDone.geometry.dispose();
      this.seamDone = null;
    }
    if (this.seamPlanned) {
      this.scene.remove(this.seamPlanned);
      this.seamPlanned.geometry.dispose();
      this.seamPlanned = null;
    }
    this.markers.clear();

    const weld = samples.filter((s) => s.weld.arc_on);
    this.seamPoints = [];
    for (const s of weld) {
      const pt = toScene(s.pose.slice(0, 3)).add(new THREE.Vector3(0, 3, 0));
      const last = this.seamPoints[this.seamPoints.length - 1];
      // Arc strike samples sit on the same spot; duplicates break the tube frames.
      if (!last || last.distanceTo(pt) > 0.5) this.seamPoints.push(pt);
    }
    if (this.seamPoints.length > 1) {
      const curve = new THREE.CatmullRomCurve3(this.seamPoints, false, "centripetal");
      const tube = new THREE.TubeGeometry(curve, Math.min(this.seamPoints.length * 2, 800), 4.5, 8, false);
      // The planned bead stays visible as a dull strip, the finished part glows.
      this.seamPlanned = new THREE.Mesh(
        tube.clone(),
        new THREE.MeshStandardMaterial({ color: 0x8a5a2b, emissive: 0x5a2d08, emissiveIntensity: 0.5, roughness: 0.7 }),
      ) as unknown as THREE.Line;
      this.scene.add(this.seamPlanned);
      this.seamDone = new THREE.Mesh(
        tube,
        new THREE.MeshStandardMaterial({
          color: 0xff7a1a,
          emissive: 0xff5a00,
          emissiveIntensity: 1.4,
          metalness: 0.3,
          roughness: 0.5,
        }),
      );
      this.seamDone.geometry.setDrawRange(0, Infinity);
      this.scene.add(this.seamDone);
    }

    // Travel path as a thin line.
    const travel = samples.map((s) => toScene(s.pose.slice(0, 3)));
    if (travel.length > 1) {
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(travel),
        new THREE.LineBasicMaterial({ color: 0x3b82f6, transparent: true, opacity: 0.35 }),
      );
      this.markers.add(line);
    }

    waypoints.forEach((wp, i) => {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(6, 16, 12),
        new THREE.MeshBasicMaterial({ color: 0x93c5fd }),
      );
      m.position.copy(toScene(wp.pose.slice(0, 3)));
      m.userData.index = i;
      this.markers.add(m);
    });
  }

  setProgress(sample: Sample | null, weldFraction: number) {
    if (this.seamDone) {
      const geo = this.seamDone.geometry;
      const total = geo.index ? geo.index.count : 0;
      const radial = 8 + 1;
      const segs = Math.floor(total / (radial * 6));
      const shown = Math.floor(segs * weldFraction);
      geo.setDrawRange(0, shown * radial * 6);
    }
    this.arcOn = !!sample?.weld.arc_on;
  }

  private updateSparks(dt: number) {
    const pos = this.sparks.geometry.getAttribute("position") as THREE.BufferAttribute;
    const src = this.arcCore.position;
    for (let i = 0; i < this.sparkLife.length; i++) {
      this.sparkLife[i] -= dt;
      if (this.sparkLife[i] <= 0) {
        if (this.arcOn && Math.random() < 0.6) {
          pos.setXYZ(i, src.x, src.y, src.z);
          const a = Math.random() * Math.PI * 2;
          const sp = 120 + Math.random() * 260;
          this.sparkVel[i * 3] = Math.cos(a) * sp * 0.6;
          this.sparkVel[i * 3 + 1] = 80 + Math.random() * 200;
          this.sparkVel[i * 3 + 2] = Math.sin(a) * sp * 0.6;
          this.sparkLife[i] = 0.25 + Math.random() * 0.45;
        } else {
          pos.setXYZ(i, 0, -5000, 0);
        }
        continue;
      }
      this.sparkVel[i * 3 + 1] -= 900 * dt;
      pos.setXYZ(
        i,
        pos.getX(i) + this.sparkVel[i * 3] * dt,
        pos.getY(i) + this.sparkVel[i * 3 + 1] * dt,
        pos.getZ(i) + this.sparkVel[i * 3 + 2] * dt,
      );
    }
    pos.needsUpdate = true;
  }

  resize() {
    const w = this.canvas.clientWidth || 1;
    const h = this.canvas.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setView(view: "iso" | "top" | "front") {
    if (view === "top") this.camera.position.set(-420, 2100, 120);
    else if (view === "front") this.camera.position.set(-1900, 420, 60);
    else this.camera.position.set(-1280, 640, -820);
    this.controls.target.set(-380, 170, 80);
  }

  private loop = () => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    const dt = Math.min((now - this.lastTime) / 1000, 0.1);
    this.lastTime = now;

    const flicker = this.arcOn ? 0.75 + Math.random() * 0.25 : 0;
    const coreMat = this.arcCore.material as THREE.MeshBasicMaterial;
    coreMat.opacity += ((this.arcOn ? flicker : 0) - coreMat.opacity) * 0.4;
    this.arcCore.scale.setScalar(this.arcOn ? 0.9 + Math.random() * 0.5 : 0.01);
    this.arcLight.intensity += ((this.arcOn ? 6 * flicker : 0) - this.arcLight.intensity) * 0.3;
    if (this.seamDone) {
      const m = this.seamDone.material as THREE.MeshStandardMaterial;
      m.emissiveIntensity = 1.2 + Math.sin(now / 300) * 0.25;
    }
    this.updateSparks(dt);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.controls.dispose();
    this.renderer.dispose();
  }
}
