// Feeds recorded states (tools/floor_motions/check_roll.py --record) to the decoded firmware driver for the lie-down slot (702).
//   cd sim/mujoco-web && bun scripts/replay_slot.ts ../../tools/floor_motions/out roll_left ../../tools/floor_motions/out/roll_rec.json
import { readFileSync } from "fs";
import yaml from "js-yaml";
import * as ort from "onnxruntime-web";
import { R1TrackDriver } from "../src/core/drivers/r1_fw";
import { R1_AIR } from "../src/robots/r1_air";
const [out, name, ...recs] = process.argv.slice(2);
const cfg = yaml.load(readFileSync("registry/r1/tangxia/tangxia_air.yaml", "utf8")) as any;
const lines = readFileSync(`${out}/${name}.csv`, "utf8").split("\n").filter((l) => l.trim());
const nCols = lines[0].split(",").length, data = new Float32Array(lines.length * nCols);
lines.forEach((l, i) => l.split(",").forEach((v, c) => { data[i * nCols + c] = Number(v); }));
ort.env.wasm.numThreads = 1;
const sess = await ort.InferenceSession.create(readFileSync(`${out}/${name}.onnx`), { executionProviders: ["wasm"] });
const net = { run: async (f: any) => (await sess.run({ obs: new ort.Tensor("float32", f.obs.data, f.obs.dims) }))[sess.outputNames[0]].data as Float32Array };
console.log("slot", cfg.r1.fsm_id, "window", cfg.r1.segments[0].start, "-", cfg.r1.segments[0].end, "s | csv", lines.length, "x", nCols, "| net in/out", sess.inputNames, sess.outputNames);
for (const file of recs) {
  const R = JSON.parse(readFileSync(file, "utf8"));
  const by = Object.fromEntries(R.hinges.map((h: any) => [h[0], h]));
  const eng: any = { qpos: Float64Array.from(R.states[0][0]), qvel: Float64Array.from(R.states[0][1]),
    jointQposAdr: (n: string) => n === "floating_base_joint" ? R.base[0] : by[n][1],
    jointDofAdr: (n: string) => n === "floating_base_joint" ? R.base[1] : by[n][2],
    hinges: () => ({ names: R.hinges.map((h: any) => h[0]), qadr: R.hinges.map((h: any) => h[1]), vadr: R.hinges.map((h: any) => h[2]) }),
    actuatorLim: () => 60, bodyId: () => 1, model: { nbody: 1 } };
  const d: any = new R1TrackDriver(cfg, R1_AIR, eng, net as any, {}, { motion: { data, nRows: lines.length, nCols } });
  let eo = 0, ea = 0, damped = -1;
  for (let k = 0; k < R.states.length; k++) {
    eng.qpos.set(R.states[k][0]); eng.qvel.set(R.states[k][1]);
    await d.step([0, 0, 0]);
    if (d.damped && damped < 0) damped = k;
    for (let i = 0; i < 106; i++) eo = Math.max(eo, Math.abs(d.lastFrame[i] - R.rec[k].obs[i]));
    for (let i = 0; i < 20; i++) ea = Math.max(ea, Math.abs(d.lastAction[i] - R.rec[k].act[i]));
  }
  console.log(file.split("/").pop(), "ticks", R.states.length, "| max input diff", eo.toExponential(1), "| max action diff", ea.toExponential(1), "| goes to damping at tick", damped);
}
