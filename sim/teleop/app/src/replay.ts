// Playback of a saved episode (?replay=<episode_id>): the file replay_view.py writes to public/replays/, played
// through the same scene/frame/status handlers as the live game. No socket is opened, so nothing is ever sent.
import type { Frame, Status } from "./state";

interface Replay { meta: Record<string, any>; scene: any; frames: Frame[] }
interface Handlers { scene: (m: any) => void; frame: (f: Frame) => void; status: (m: Status) => void }

const fmt = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

export async function startReplay(id: string, h: Handlers, toast: (s: string, k?: "" | "ok" | "warn") => void) {
  const bar = document.createElement("div");
  bar.id = "replayBar"; bar.className = "glass";
  bar.innerHTML = `<button id="rpPlay" class="btn" aria-label="Play or pause">Pause</button>
    <span class="k">Replay</span><span id="rpTime" class="mono">0:00</span>
    <input id="rpSeek" type="range" min="0" max="1" step="1" value="0" aria-label="Seek">
    <span id="rpEnd" class="mono muted">0:00</span>
    <select id="rpSpeed" aria-label="Speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option>
      <option value="2">2×</option><option value="4">4×</option></select>`;
  document.body.appendChild(bar); document.body.classList.add("replay");
  const r = await fetch(`/replays/${encodeURIComponent(id)}.json`);
  if (!r.ok) { toast(`No replay ${id}: run sim/teleop/replay_view.py on the episode first`, "warn"); return; }
  const rp: Replay = await r.json();
  const fr = rp.frames, end = fr[fr.length - 1].t, m = rp.meta;
  h.scene(rp.scene);
  h.status({ text: `replay of ${m.episode_id}`, task: m.task, seed: m.seed, id: m.episode_id, running: true,
             tasks: { [m.task]: m.task_text } } as Status);
  const $ = (s: string) => document.getElementById(s) as any;
  const seek = $("rpSeek") as HTMLInputElement;
  seek.max = String(fr.length - 1); $("rpEnd").textContent = fmt(end);
  let i = 0, t = 0, playing = true, speed = 1, last = performance.now();
  const show = (k: number) => { i = Math.max(0, Math.min(fr.length - 1, k)); t = fr[i].t; h.frame(fr[i]); seek.value = String(i); $("rpTime").textContent = fmt(t); };
  const setPlaying = (p: boolean) => { playing = p; if (p && i >= fr.length - 1) show(0); $("rpPlay").textContent = p ? "Pause" : "Play"; };
  const jump = (dt: number) => { let k = i; const goal = t + dt; while (k < fr.length - 1 && fr[k].t < goal) k++; while (k > 0 && fr[k].t > goal) k--; show(k); };
  $("rpPlay").onclick = () => setPlaying(!playing);
  seek.oninput = () => show(+seek.value);
  $("rpSpeed").onchange = (e: Event) => { speed = +(e.target as HTMLSelectElement).value; };
  // the replay's own keys first (capture): Space plays/pauses, arrows step 5 s (frame by frame with Shift)
  addEventListener("keydown", (e) => {
    const k = e.key;
    if (k === " " || k === " ") setPlaying(!playing);
    else if (k === "ArrowRight") { setPlaying(false); e.shiftKey ? show(i + 1) : jump(5); }
    else if (k === "ArrowLeft") { setPlaying(false); e.shiftKey ? show(i - 1) : jump(-5); }
    else if (k === "Home") show(0);
    else return;
    e.preventDefault(); e.stopImmediatePropagation();
  }, { capture: true });
  const loop = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (playing) {
      t += dt * speed; let k = i; while (k < fr.length - 1 && fr[k + 1].t <= t) k++;
      if (k !== i) { const keep = t; show(k); t = keep; }
      if (i >= fr.length - 1) setPlaying(false);
    }
    requestAnimationFrame(loop);
  };
  show(0);
  toast(`Replay · ${m.task_text}${m.success ? " · success" : ""}`, m.success ? "ok" : "");
  requestAnimationFrame(loop);
}
