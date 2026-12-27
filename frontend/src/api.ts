import type { CellLayout, Plan, PostProcessorInfo, Program } from "./types";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(await res.text());
  return res.json() as Promise<T>;
}

export const api = {
  robot: () => fetch("/api/robot").then((r) => json<{ cell: CellLayout; joint_limits_deg: number[][] }>(r)),
  programs: () => fetch("/api/programs").then((r) => json<{ id: string; name: string; description: string }[]>(r)),
  program: (id: string) => fetch("/api/programs/" + id).then((r) => json<Program>(r)),
  plan: (program: Program) =>
    fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ program }),
    }).then((r) => json<Plan>(r)),
  processors: () => fetch("/api/postprocessors").then((r) => json<PostProcessorInfo[]>(r)),
  export: (program: Program, processor: string) =>
    fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ program, processor }),
    }).then((r) => json<{ filename: string; content: string; lines: number; issues: unknown[] }>(r)),
};
