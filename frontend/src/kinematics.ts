// Same DH model as the backend, used for drawing the arm between trajectory
// samples without a round trip to the server.

export type Vec3 = [number, number, number];
export type Mat4 = number[]; // row-major 4x4

const D2R = Math.PI / 180;

const DH: [number, number, number][] = [
  [0.0, Math.PI / 2, 89.2],
  [-425.0, 0.0, 0.0],
  [-392.2, 0.0, 0.0],
  [0.0, Math.PI / 2, 109.3],
  [0.0, -Math.PI / 2, 94.75],
  [0.0, 0.0, 82.5],
];

export const TORCH_LENGTH = 150;
export const JOINT_LIMITS: [number, number][] = [
  [-360, 360],
  [-360, 360],
  [-180, 180],
  [-360, 360],
  [-360, 360],
  [-360, 360],
];

function dh(a: number, alpha: number, d: number, theta: number): Mat4 {
  const ct = Math.cos(theta), st = Math.sin(theta);
  const ca = Math.cos(alpha), sa = Math.sin(alpha);
  return [
    ct, -st * ca, st * sa, a * ct,
    st, ct * ca, -ct * sa, a * st,
    0, sa, ca, d,
    0, 0, 0, 1,
  ];
}

export function mul(a: Mat4, b: Mat4): Mat4 {
  const out = new Array(16).fill(0);
  for (let r = 0; r < 4; r++)
    for (let c = 0; c < 4; c++)
      for (let k = 0; k < 4; k++) out[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
  return out;
}

export function linkFrames(joints: number[]): Mat4[] {
  const frames: Mat4[] = [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]];
  let t = frames[0];
  for (let i = 0; i < 6; i++) {
    const [a, alpha, d] = DH[i];
    t = mul(t, dh(a, alpha, d, joints[i] * D2R));
    frames.push(t);
  }
  return frames;
}

export function origin(m: Mat4): Vec3 {
  return [m[3], m[7], m[11]];
}

export function axis(m: Mat4, col: 0 | 1 | 2): Vec3 {
  return [m[col], m[4 + col], m[8 + col]];
}

export function tcpOf(joints: number[], torch = TORCH_LENGTH): Vec3 {
  const f = linkFrames(joints)[6];
  const z = axis(f, 2);
  const o = origin(f);
  return [o[0] + z[0] * torch, o[1] + z[1] * torch, o[2] + z[2] * torch];
}

export function rpyOf(m: Mat4): Vec3 {
  const r20 = m[8];
  const pitch = Math.atan2(-r20, Math.hypot(m[0], m[4]));
  let roll: number, yaw: number;
  if (Math.abs(Math.cos(pitch)) < 1e-9) {
    roll = Math.atan2(-m[6], m[5]);
    yaw = 0;
  } else {
    roll = Math.atan2(m[9], m[10]);
    yaw = Math.atan2(m[4], m[0]);
  }
  return [roll / D2R, pitch / D2R, yaw / D2R];
}

export function limitViolations(joints: number[]): number[] {
  const out: number[] = [];
  joints.forEach((q, i) => {
    if (q < JOINT_LIMITS[i][0] || q > JOINT_LIMITS[i][1]) out.push(i + 1);
  });
  return out;
}

export function wristSingular(joints: number[]): boolean {
  return Math.abs(Math.sin(joints[4] * D2R)) < Math.sin(5 * D2R);
}
