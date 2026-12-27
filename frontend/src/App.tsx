import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";
import { JOINT_LIMITS, limitViolations, linkFrames, rpyOf, tcpOf, wristSingular } from "./kinematics";
import { CellScene } from "./scene";
import type { Plan, PostProcessorInfo, Program, Sample, Waypoint } from "./types";

type Tab = "waypoints" | "segments" | "export";

const SPEEDS = [0.5, 1, 2, 4, 8];

function fmtTime(s: number) {
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return m + ":" + r.toFixed(1).padStart(4, "0");
}

function sampleAt(samples: Sample[], t: number): { s: Sample; joints: number[]; pose: number[] } {
  if (t <= samples[0].t) return { s: samples[0], joints: samples[0].joints, pose: samples[0].pose };
  let lo = 0, hi = samples.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= t) lo = mid; else hi = mid;
  }
  const a = samples[lo], b = samples[hi];
  const span = b.t - a.t;
  const f = span > 0 ? Math.min(Math.max((t - a.t) / span, 0), 1) : 0;
  return {
    s: f < 0.5 ? a : b,
    joints: a.joints.map((v, i) => v + (b.joints[i] - v) * f),
    pose: a.pose.map((v, i) => v + (b.pose[i] - v) * f),
  };
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<CellScene | null>(null);
  const [programs, setPrograms] = useState<{ id: string; name: string; description: string }[]>([]);
  const [programId, setProgramId] = useState("bracket-fillet");
  const [program, setProgram] = useState<Program | null>(null);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);

  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4);
  const [time, setTime] = useState(0);
  const timeRef = useRef(0);
  const [mode, setMode] = useState<"sim" | "jog">("sim");
  const [jog, setJog] = useState<number[]>([0, -90, 90, -90, -90, 0]);
  const displayJoints = useRef<number[]>([0, -90, 90, -90, -90, 0]);

  const [tab, setTab] = useState<Tab>("waypoints");
  const [selectedWp, setSelectedWp] = useState<number | null>(null);
  const [processors, setProcessors] = useState<PostProcessorInfo[]>([]);
  const [processor, setProcessor] = useState("drl");
  const [exportText, setExportText] = useState("");
  const [exportName, setExportName] = useState("");
  const [frames, setFrames] = useState(false);
  const [dirty, setDirty] = useState(false);

  // Scene setup
  useEffect(() => {
    if (!canvasRef.current) return;
    const scene = new CellScene(canvasRef.current);
    sceneRef.current = scene;
    const onResize = () => scene.resize();
    window.addEventListener("resize", onResize);
    const ro = new ResizeObserver(onResize);
    ro.observe(canvasRef.current);
    api.robot().then((r) => { scene.buildCell(r.cell); setConnected(true); }).catch((e) => setError(String(e)));
    api.programs().then(setPrograms).catch(() => undefined);
    api.processors().then(setProcessors).catch(() => undefined);
    return () => {
      window.removeEventListener("resize", onResize);
      ro.disconnect();
      scene.dispose();
    };
  }, []);

  const runPlan = useCallback(async (p: Program) => {
    try {
      const result = await api.plan(p);
      setPlan(result);
      setError(null);
      timeRef.current = 0;
      setTime(0);
      sceneRef.current?.setSeam(result.samples, p.waypoints);
      return result;
    } catch (e) {
      setError(String(e));
      return null;
    }
  }, []);

  useEffect(() => {
    api.program(programId).then((p) => {
      setProgram(p);
      setDirty(false);
      setSelectedWp(null);
      setPlaying(false);
      runPlan(p);
    }).catch((e) => setError(String(e)));
  }, [programId, runPlan]);

  // Playback clock
  useEffect(() => {
    if (!playing || !plan) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      timeRef.current += dt * speed;
      if (timeRef.current >= plan.cycle_time_s) {
        timeRef.current = plan.cycle_time_s;
        setPlaying(false);
      }
      setTime(timeRef.current);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, plan]);

  const current = useMemo(() => {
    if (!plan || plan.samples.length === 0) return null;
    return sampleAt(plan.samples, time);
  }, [plan, time]);

  const targetJoints = mode === "jog" ? jog : current?.joints ?? jog;

  // Smooth joint motion: the drawn pose eases toward the target every frame.
  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    const step = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      const k = mode === "jog" ? 1 - Math.exp(-dt * 12) : 1;
      const d = displayJoints.current;
      for (let i = 0; i < 6; i++) d[i] += (targetJoints[i] - d[i]) * k;
      sceneRef.current?.setJoints(d);
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [targetJoints, mode]);

  // Weld progress for the glowing bead
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !plan) return;
    const weldSamples = plan.samples.filter((s) => s.weld.arc_on);
    let done = 0;
    for (const s of weldSamples) if (s.t <= time) done++;
    const frac = weldSamples.length > 1 ? Math.max(0, done - 1) / (weldSamples.length - 1) : 0;
    scene.setProgress(mode === "sim" ? current?.s ?? null : null, frac);
  }, [plan, time, current, mode]);

  useEffect(() => { sceneRef.current?.setFrameAxes(frames); }, [frames]);

  useEffect(() => {
    if (tab !== "export" || !program) return;
    api.export(program, processor).then((r) => {
      setExportText(r.content);
      setExportName(r.filename);
    }).catch((e) => setError(String(e)));
  }, [tab, processor, program]);

  const shownJoints = targetJoints;
  const tcp = useMemo(() => {
    const p = tcpOf(shownJoints);
    const f = linkFrames(shownJoints)[6];
    return [...p, ...rpyOf(f)];
  }, [shownJoints]);
  const violations = limitViolations(shownJoints);
  const sing = current && mode === "sim" ? current.s.singular : wristSingular(shownJoints);
  const weld = mode === "sim" && current ? current.s.weld : null;
  const activeWp = current?.s.waypoint ?? -1;

  const seek = (t: number) => {
    timeRef.current = t;
    setTime(t);
    setMode("sim");
  };

  const stepSample = (dir: 1 | -1) => {
    if (!plan) return;
    setPlaying(false);
    const s = plan.samples;
    let idx = s.findIndex((x) => x.t >= timeRef.current - 1e-6);
    if (idx < 0) idx = s.length - 1;
    idx = Math.min(Math.max(idx + dir, 0), s.length - 1);
    seek(s[idx].t);
  };

  const updateWaypoint = (i: number, patch: Partial<Waypoint>) => {
    if (!program) return;
    const wps = program.waypoints.map((w, k) => (k === i ? { ...w, ...patch } : w));
    setProgram({ ...program, waypoints: wps });
    setDirty(true);
  };

  const updatePose = (i: number, axis: number, value: number) => {
    if (!program) return;
    const pose = [...program.waypoints[i].pose];
    pose[axis] = value;
    updateWaypoint(i, { pose });
  };

  const download = () => {
    const blob = new Blob([exportText], { type: "text/plain" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = exportName || "program.txt";
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const cycle = plan?.cycle_time_s ?? 0;

  return (
    <div className="flex h-full flex-col text-[13px]">
      <header className="flex h-12 shrink-0 items-center gap-4 border-b border-line bg-panel px-4">
        <div className="flex items-center gap-2">
          <div className="h-5 w-5 border-2 border-accent" style={{ clipPath: "polygon(50% 0,100% 25%,100% 75%,50% 100%,0 75%,0 25%)" }} />
          <span className="text-[15px] font-semibold tracking-wide">Weld Cell Twin</span>
          <span className="num text-[11px] text-muted">6-axis / cell 02</span>
        </div>
        <div className="mx-2 h-6 w-px bg-line" />
        <label className="flex items-center gap-2 text-muted">
          Program
          <select
            className="rounded border border-line bg-panel-2 px-2 py-1 text-[#d6dde6] outline-none transition-colors hover:border-[#3a4656]"
            value={programId}
            onChange={(e) => setProgramId(e.target.value)}
          >
            {programs.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </label>
        <button
          className={"btn rounded border px-3 py-1 " + (dirty ? "border-accent bg-accent/15 text-accent" : "border-line text-muted")}
          onClick={() => program && runPlan(program).then(() => setDirty(false))}
        >
          {dirty ? "Re-plan *" : "Plan"}
        </button>
        <div className="ml-auto flex items-center gap-5 num text-[12px]">
          <Status label="Controller" ok={connected} text={connected ? "linked" : "offline"} />
          <Status label="Plan" ok={!!plan?.safe} text={plan ? (plan.safe ? "safe" : plan.issues.length + " issues") : "-"} />
          <Status label="Arc" ok={!weld?.arc_on} warn={!!weld?.arc_on} text={weld?.arc_on ? "on" : "off"} />
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <aside className="flex w-[250px] shrink-0 flex-col border-r border-line bg-panel">
          <PanelTitle right={
            <div className="flex rounded border border-line text-[11px]">
              {(["sim", "jog"] as const).map((m) => (
                <button key={m} onClick={() => { setMode(m); if (m === "jog") { setJog([...displayJoints.current.map((v) => +v.toFixed(2))]); setPlaying(false); } }}
                  className={"btn px-2 py-0.5 uppercase " + (mode === m ? "bg-[#26303c] text-white" : "text-muted")}>{m}</button>
              ))}
            </div>
          }>Joints</PanelTitle>
          <div className="space-y-3 px-3 py-2">
            {shownJoints.map((v, i) => {
              const [lo, hi] = JOINT_LIMITS[i];
              const bad = violations.includes(i + 1);
              return (
                <div key={i}>
                  <div className="mb-1 flex items-baseline justify-between">
                    <span className="num text-[12px] text-muted">J{i + 1}</span>
                    <span className={"num text-[13px] " + (bad ? "text-red-400" : "")}>{v.toFixed(2)}°</span>
                  </div>
                  <input type="range" className="w-full" min={lo} max={hi} step={0.1} value={v}
                    disabled={mode !== "jog"}
                    onChange={(e) => setJog((j) => j.map((x, k) => (k === i ? Number(e.target.value) : x)))} />
                </div>
              );
            })}
          </div>
          <div className="mx-3 mt-1 border-t border-line pt-3">
            <div className="mb-2 text-[11px] uppercase tracking-wider text-muted">Joint safety</div>
            <div className="grid grid-cols-6 gap-1">
              {[0, 1, 2, 3, 4, 5].map((i) => {
                const q = shownJoints[i];
                const [lo, hi] = JOINT_LIMITS[i];
                const margin = Math.min(q - lo, hi - q);
                const color = violations.includes(i + 1) ? "bg-red-500" : margin < 15 ? "bg-amber-400" : "bg-emerald-500";
                return (
                  <div key={i} className="text-center">
                    <div className="h-10 rounded-sm bg-[#1b222b] p-[2px] flex items-end">
                      <div className={"w-full rounded-[1px] transition-all duration-200 " + color}
                        style={{ height: Math.max(6, Math.min(100, (margin / 180) * 100)) + "%" }} />
                    </div>
                    <div className="num mt-1 text-[10px] text-muted">J{i + 1}</div>
                  </div>
                );
              })}
            </div>
            <div className={"mt-3 rounded border px-2 py-1.5 text-[12px] transition-colors " + (sing ? "border-red-500/50 bg-red-500/10 text-red-300" : "border-emerald-500/30 bg-emerald-500/5 text-emerald-300")}>
              {sing ? "Near singularity" : "Singularity margin OK"}
              {current && mode === "sim" && (
                <span className="num float-right text-muted">w {current.s.manipulability.toFixed(3)}</span>
              )}
            </div>
          </div>
          <div className="mt-auto border-t border-line p-3 text-[11px] text-muted">
            <label className="flex cursor-pointer items-center gap-2">
              <input type="checkbox" checked={frames} onChange={(e) => setFrames(e.target.checked)} />
              Show joint frames
            </label>
          </div>
        </aside>

        <main className="relative min-w-0 flex-1">
          <canvas ref={canvasRef} className="block h-full w-full" />
          <div className="pointer-events-none absolute left-3 top-3 rounded border border-line bg-[#0d1117]/80 px-2.5 py-1.5 num text-[11px] leading-5 backdrop-blur">
            <div className="text-muted">TCP <span className="text-[#d6dde6]">tool0 + torch 150 mm</span></div>
            <div>
              {["X", "Y", "Z"].map((a, i) => (
                <span key={a} className="mr-3"><span className="text-muted">{a}</span> {tcp[i].toFixed(1)}</span>
              ))}
            </div>
            <div>
              {["Rx", "Ry", "Rz"].map((a, i) => (
                <span key={a} className="mr-3"><span className="text-muted">{a}</span> {tcp[i + 3].toFixed(1)}</span>
              ))}
            </div>
          </div>
          <div className="absolute right-3 top-3 flex gap-1">
            {(["iso", "top", "front"] as const).map((v) => (
              <button key={v} onClick={() => sceneRef.current?.setView(v)}
                className="btn rounded border border-line bg-[#0d1117]/80 px-2 py-1 text-[11px] uppercase text-muted hover:text-white">{v}</button>
            ))}
          </div>
          {weld?.arc_on && (
            <div className="fade-in pointer-events-none absolute left-3 bottom-16 flex items-center gap-2 rounded border border-orange-500/40 bg-orange-500/10 px-2.5 py-1 num text-[12px] text-orange-300">
              <span className="led inline-block h-2 w-2 rounded-full bg-orange-400 text-orange-400" />
              ARC {weld.current_a.toFixed(0)} A · {weld.voltage_v.toFixed(1)} V
            </div>
          )}
          {error && <div className="absolute bottom-16 left-1/2 -translate-x-1/2 rounded border border-red-500/40 bg-red-950/80 px-3 py-1 text-red-200">{error}</div>}

          <div className="absolute inset-x-3 bottom-3 flex items-center gap-3 rounded border border-line bg-[#0d1117]/85 px-3 py-2 backdrop-blur">
            <button className="btn rounded border border-line px-2 py-1 text-muted hover:text-white" onClick={() => seek(0)} title="Rewind">|◀</button>
            <button className="btn rounded border border-line px-2 py-1 text-muted hover:text-white" onClick={() => stepSample(-1)}>◀</button>
            <button
              className="btn w-[72px] rounded bg-accent px-3 py-1 font-semibold text-[#0d1117] hover:bg-[#f0b83a]"
              onClick={() => {
                setMode("sim");
                if (plan && timeRef.current >= plan.cycle_time_s - 1e-6) seek(0);
                setPlaying((p) => !p);
              }}
            >{playing ? "Pause" : "Play"}</button>
            <button className="btn rounded border border-line px-2 py-1 text-muted hover:text-white" onClick={() => stepSample(1)}>▶</button>
            <div className="relative flex-1">
              <input type="range" className="w-full" min={0} max={cycle || 1} step={0.01} value={time}
                onChange={(e) => { setPlaying(false); seek(Number(e.target.value)); }} />
              {plan && cycle > 0 && plan.segments.filter((s) => s.arc_on).map((s) => (
                <div key={s.index} className="pointer-events-none absolute -top-1.5 h-1 rounded bg-orange-500/70"
                  style={{ left: (s.start_t / cycle) * 100 + "%", width: ((s.end_t - s.start_t) / cycle) * 100 + "%" }} />
              ))}
            </div>
            <span className="num w-[110px] text-right text-[12px]">{fmtTime(time)} / {fmtTime(cycle)}</span>
            <div className="flex rounded border border-line text-[11px]">
              {SPEEDS.map((s) => (
                <button key={s} onClick={() => setSpeed(s)}
                  className={"btn num px-1.5 py-0.5 " + (speed === s ? "bg-[#26303c] text-white" : "text-muted hover:text-white")}>{s}x</button>
              ))}
            </div>
          </div>
        </main>

        <aside className="flex w-[290px] shrink-0 flex-col border-l border-line bg-panel">
          <PanelTitle>Telemetry</PanelTitle>
          <div className="scanline px-3 py-2">
            <div className="grid grid-cols-3 gap-1.5">
              {["X", "Y", "Z", "Rx", "Ry", "Rz"].map((a, i) => (
                <div key={a} className="rounded border border-line bg-panel-2 px-2 py-1">
                  <div className="text-[10px] uppercase text-muted">{a}</div>
                  <div className="num text-[14px]">{tcp[i].toFixed(i < 3 ? 1 : 2)}<span className="ml-0.5 text-[10px] text-muted">{i < 3 ? "mm" : "°"}</span></div>
                </div>
              ))}
            </div>
          </div>
          <div className="px-3 pt-2">
            <div className="mb-1.5 text-[11px] uppercase tracking-wider text-muted">Weld schedule</div>
            <div className="grid grid-cols-3 gap-1.5">
              <Metric label="Current" value={weld?.arc_on ? weld.current_a.toFixed(0) : "0"} unit="A" hot={!!weld?.arc_on} />
              <Metric label="Voltage" value={weld?.arc_on ? weld.voltage_v.toFixed(1) : "0.0"} unit="V" hot={!!weld?.arc_on} />
              <Metric label="Wire" value={weld?.arc_on ? weld.wire_feed_m_min.toFixed(1) : "0.0"} unit="m/min" hot={!!weld?.arc_on} />
            </div>
          </div>
          <div className="px-3 pt-3">
            <div className="mb-1.5 text-[11px] uppercase tracking-wider text-muted">Cycle</div>
            <Row k="Cycle time" v={plan ? plan.cycle_time_s.toFixed(2) + " s" : "-"} />
            <Row k="Arc time" v={plan ? plan.weld_time_s.toFixed(2) + " s" : "-"} />
            <Row k="Weld length" v={plan ? plan.weld_length_mm.toFixed(1) + " mm" : "-"} />
            <Row k="Air travel" v={plan ? plan.travel_length_mm.toFixed(1) + " mm" : "-"} />
            <Row k="Samples" v={plan ? String(plan.sample_count) : "-"} />
            <Row k="Active move" v={activeWp >= 0 && program ? program.waypoints[activeWp]?.name ?? "-" : "start"} />
          </div>
          <div className="mt-3 min-h-0 flex-1 overflow-auto px-3 pb-3">
            <div className="mb-1.5 text-[11px] uppercase tracking-wider text-muted">Checks</div>
            {plan && plan.issues.length === 0 && (
              <div className="fade-in rounded border border-emerald-500/30 bg-emerald-500/5 px-2 py-1.5 text-[12px] text-emerald-300">
                No joint limit or singularity violations
              </div>
            )}
            {plan?.issues.map((it, i) => (
              <div key={i} className="fade-in mb-1 rounded border border-red-500/40 bg-red-500/10 px-2 py-1 text-[12px] text-red-300">
                <span className="num text-red-400">{it.t.toFixed(2)}s</span> {it.detail}
              </div>
            ))}
          </div>
        </aside>
      </div>

      <section className="flex h-[270px] shrink-0 flex-col border-t border-line bg-panel">
        <div className="flex h-9 shrink-0 items-center gap-1 border-b border-line px-3">
          {([["waypoints", "Weld path"], ["segments", "Segments"], ["export", "Program export"]] as [Tab, string][]).map(([id, label]) => (
            <button key={id} onClick={() => setTab(id)}
              className={"btn relative px-3 py-1.5 text-[12px] " + (tab === id ? "text-white" : "text-muted hover:text-[#d6dde6]")}>
              {label}
              <span className={"absolute inset-x-2 -bottom-[1px] h-[2px] bg-accent transition-transform duration-200 " + (tab === id ? "scale-x-100" : "scale-x-0")} />
            </button>
          ))}
          <span className="ml-auto num text-[11px] text-muted">{program?.name} · {program?.waypoints.length ?? 0} waypoints</span>
        </div>
        <div className="min-h-0 flex-1 overflow-auto">
          {tab === "waypoints" && program && (
            <table className="fade-in w-full border-collapse text-[12px]">
              <thead className="sticky top-0 bg-panel-2 text-[11px] uppercase tracking-wider text-muted">
                <tr>
                  {["#", "Name", "Motion", "X", "Y", "Z", "Rx", "Ry", "Rz", "Speed", "Arc", "A", "V", "Wire"].map((h) => (
                    <th key={h} className="border-b border-line px-2 py-1.5 text-left font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {program.waypoints.map((wp, i) => (
                  <tr key={i} onClick={() => setSelectedWp(i)}
                    className={"cursor-pointer border-b border-line/60 transition-colors " +
                      (activeWp === i && mode === "sim" ? "bg-accent/10" : selectedWp === i ? "bg-[#1b232d]" : "hover:bg-[#161d25]")}>
                    <td className="num px-2 py-1 text-muted">{i + 1}</td>
                    <td className="px-2 py-1">
                      {wp.name}
                      {wp.motion === "circular" && wp.via && <span className="num ml-2 text-[10px] text-muted">via {wp.via.slice(0, 3).map((v) => v.toFixed(0)).join(", ")}</span>}
                    </td>
                    <td className="px-2 py-1">
                      <select className="rounded border border-line bg-panel-2 px-1 py-0.5" value={wp.motion}
                        onChange={(e) => updateWaypoint(i, { motion: e.target.value as Waypoint["motion"] })}>
                        <option value="joint">joint</option>
                        <option value="linear">linear</option>
                        <option value="circular">circular</option>
                      </select>
                    </td>
                    {wp.pose.map((v, k) => (
                      <td key={k} className="px-1 py-1">
                        <input type="number" step={k < 3 ? 1 : 0.5} value={Number(v.toFixed(2))}
                          onChange={(e) => updatePose(i, k, Number(e.target.value))}
                          className="num w-[68px] rounded border border-transparent bg-transparent px-1 py-0.5 outline-none transition-colors hover:border-line focus:border-accent focus:bg-panel-2" />
                      </td>
                    ))}
                    <td className="px-1 py-1">
                      <input type="number" step={1} value={wp.speed}
                        onChange={(e) => updateWaypoint(i, { speed: Number(e.target.value) })}
                        className="num w-[52px] rounded border border-transparent bg-transparent px-1 py-0.5 outline-none hover:border-line focus:border-accent" />
                      <span className="text-[10px] text-muted">{wp.motion === "joint" ? "°/s" : "mm/s"}</span>
                    </td>
                    <td className="px-2 py-1">
                      <button onClick={() => updateWaypoint(i, { weld: { ...(wp.weld ?? { current_a: 180, voltage_v: 22, wire_feed_m_min: 8 }), arc_on: !wp.weld?.arc_on } })}
                        className={"btn rounded px-2 py-0.5 text-[11px] " + (wp.weld?.arc_on ? "bg-orange-500/20 text-orange-300" : "bg-[#1b222b] text-muted")}>
                        {wp.weld?.arc_on ? "on" : "off"}
                      </button>
                    </td>
                    <td className="num px-2 py-1">{wp.weld?.arc_on ? wp.weld.current_a : "-"}</td>
                    <td className="num px-2 py-1">{wp.weld?.arc_on ? wp.weld.voltage_v : "-"}</td>
                    <td className="num px-2 py-1">{wp.weld?.arc_on ? wp.weld.wire_feed_m_min : "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {tab === "segments" && plan && (
            <table className="fade-in w-full text-[12px]">
              <thead className="sticky top-0 bg-panel-2 text-[11px] uppercase tracking-wider text-muted">
                <tr>{["#", "Move", "Motion", "Length mm", "Speed", "Start s", "End s", "Duration s", "Arc", "End joints"].map((h) => (
                  <th key={h} className="border-b border-line px-2 py-1.5 text-left font-medium">{h}</th>))}</tr>
              </thead>
              <tbody>
                {plan.segments.map((s) => (
                  <tr key={s.index} className="cursor-pointer border-b border-line/60 hover:bg-[#161d25]" onClick={() => seek(s.start_t)}>
                    <td className="num px-2 py-1 text-muted">{s.index + 1}</td>
                    <td className="px-2 py-1">{s.name}</td>
                    <td className="px-2 py-1">{s.motion}</td>
                    <td className="num px-2 py-1">{s.length_mm.toFixed(1)}</td>
                    <td className="num px-2 py-1">{s.speed}</td>
                    <td className="num px-2 py-1">{s.start_t.toFixed(2)}</td>
                    <td className="num px-2 py-1">{s.end_t.toFixed(2)}</td>
                    <td className="num px-2 py-1">{s.duration_s.toFixed(2)}</td>
                    <td className={"px-2 py-1 " + (s.arc_on ? "text-orange-300" : "text-muted")}>{s.arc_on ? "on" : "off"}</td>
                    <td className="num px-2 py-1 text-muted">{s.end_joints.map((j) => j.toFixed(1)).join("  ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {tab === "export" && (
            <div className="fade-in flex h-full">
              <div className="w-[230px] shrink-0 space-y-1 border-r border-line p-2">
                {processors.map((p) => (
                  <button key={p.name} onClick={() => setProcessor(p.name)}
                    className={"btn block w-full rounded border px-2 py-1.5 text-left " + (processor === p.name ? "border-accent/60 bg-accent/10" : "border-transparent hover:bg-[#161d25]")}>
                    <div className="text-[12px]">{p.label}</div>
                    <div className="truncate text-[10px] text-muted">{p.description}</div>
                  </button>
                ))}
              </div>
              <div className="flex min-w-0 flex-1 flex-col">
                <div className="flex items-center gap-2 border-b border-line px-3 py-1 text-[11px] text-muted">
                  <span className="num">{exportName}</span>
                  <span className="num">{exportText ? exportText.split("\n").length + " lines" : ""}</span>
                  <button onClick={download} className="btn ml-auto rounded border border-line px-2 py-0.5 hover:text-white">Download</button>
                  <button onClick={() => navigator.clipboard?.writeText(exportText)} className="btn rounded border border-line px-2 py-0.5 hover:text-white">Copy</button>
                </div>
                <pre className="num m-0 flex-1 overflow-auto px-3 py-2 text-[12px] leading-[18px] text-[#c9d3df]">
                  {exportText.split("\n").map((line, i) => (
                    <div key={i} className="flex">
                      <span className="mr-3 w-6 shrink-0 select-none text-right text-[#46525f]">{i + 1}</span>
                      <span className={/^\s*(#|!|\()/.test(line) ? "text-[#6b7a8a]" : ""}>{line || " "}</span>
                    </div>
                  ))}
                </pre>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}

function PanelTitle({ children, right }: { children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <div className="flex h-9 shrink-0 items-center justify-between border-b border-line px-3 text-[11px] uppercase tracking-wider text-muted">
      <span>{children}</span>{right}
    </div>
  );
}

function Status({ label, ok, warn, text }: { label: string; ok: boolean; warn?: boolean; text: string }) {
  const color = warn ? "text-orange-400" : ok ? "text-emerald-400" : "text-red-400";
  return (
    <span className="flex items-center gap-1.5">
      <span className="text-muted">{label}</span>
      <span className={"led inline-block h-2 w-2 rounded-full bg-current transition-colors " + color} />
      <span className={color}>{text}</span>
    </span>
  );
}

function Metric({ label, value, unit, hot }: { label: string; value: string; unit: string; hot?: boolean }) {
  return (
    <div className={"rounded border px-2 py-1 transition-colors duration-300 " + (hot ? "border-orange-500/40 bg-orange-500/10" : "border-line bg-panel-2")}>
      <div className="text-[10px] uppercase text-muted">{label}</div>
      <div className={"num text-[15px] transition-colors " + (hot ? "text-orange-300" : "")}>{value}<span className="ml-0.5 text-[10px] text-muted">{unit}</span></div>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex justify-between border-b border-line/50 py-1 text-[12px]">
      <span className="text-muted">{k}</span>
      <span className="num">{v}</span>
    </div>
  );
}
