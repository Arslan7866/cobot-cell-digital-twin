export interface WeldSchedule {
  arc_on: boolean;
  current_a: number;
  voltage_v: number;
  wire_feed_m_min: number;
}

export type Motion = "joint" | "linear" | "circular";

export interface Waypoint {
  name: string;
  pose: number[];
  motion: Motion;
  speed: number;
  via?: number[] | null;
  weld?: WeldSchedule;
  blend_mm?: number;
}

export interface Program {
  id?: string;
  name: string;
  description?: string;
  start_joints: number[];
  torch_mm: number;
  work_object: string;
  waypoints: Waypoint[];
}

export interface Sample {
  t: number;
  joints: number[];
  pose: number[];
  waypoint: number;
  segment_progress: number;
  weld: WeldSchedule;
  limit_violation: number[];
  singular: boolean;
  singularity_flags: string[];
  manipulability: number;
}

export interface Segment {
  index: number;
  name: string;
  motion: Motion;
  length_mm: number;
  duration_s: number;
  start_t: number;
  end_t: number;
  speed: number;
  arc_on: boolean;
  end_joints: number[];
}

export interface PlanIssue {
  t: number;
  waypoint: number;
  type: string;
  detail: string;
}

export interface Plan {
  program: string;
  samples: Sample[];
  segments: Segment[];
  issues: PlanIssue[];
  safe: boolean;
  cycle_time_s: number;
  weld_time_s: number;
  weld_length_mm: number;
  travel_length_mm: number;
  sample_count: number;
}

export interface PostProcessorInfo {
  name: string;
  label: string;
  extension: string;
  language: string;
  description: string;
}

export interface CellLayout {
  table: { center: number[]; size: number[] };
  fixture_plate: { center: number[]; size: number[] };
  base_plate: { origin: number[]; size: number[] };
  rib: {
    start: number[];
    corner: number[];
    end: number[];
    thickness: number;
    height: number;
    z: number;
    corner_radius: number;
  };
  clamps: { position: number[]; rotation: number }[];
  floor_z: number;
}
