import Foundation
import simd

/// Can this robot get a hand to a chore's first thing from where the chore starts, without the person stepping: tried in the simulator, not estimated.
/// tools/task_reach.py's estimate is geometry (arm + hand from the shoulder); this is the robot itself, its arms copying a person's hand the way the app does.
/// bundle_assets.py runs it and task_reach.py lets it overrule the estimate for what's picked up, so the menu goes by what the robot can actually do.
///
/// Each robot stands at the chore's spawn as SimLoop starts a task (reset, stand, settle, arms eased in), walk mode Follow, balance help on, the person's head still.
/// The hand on the thing's side starts where ScriptedPerson's does (at the person's side, PersonHands), goes up and is aimed as ScriptedPerson's reaching stage
/// aims it: the thing's near edge, from 28 cm above, lowering after 2 s; 10 s. Twice: facing as the spawn faces, and turned to face the thing. Reached: WorldHands.gap under ScriptedPerson's pinch distance (8.5 cm)
/// in any run. Runs are jittered ±1 cm, ±0.03 rad from a fixed seed: the stack is chaotic, and one run proves little either way.
///
///     g1sim-check reach <assets> <world> <out.json> --robots g1=<stamp>,t1=<stamp> [--runs 5]
/// The stamp is bundle_assets.py's: what the robot and its model in this world were when tried, written back as given so a stale result is known stale.
func reachCheck(assets: URL, world: String, out: String, robots: [(id: String, stamp: String)], runs: Int) throws {
    let library = AssetLibrary(root: assets)
    var result: [String: Any] = ["format": 1, "pinch_m": ReachTrial.pinch, "runs_per_pose": runs, "poses": ["as_spawned", "facing_it"], "robots": [:], "tasks": [:]]
    var tasks: [String: [String: Any]] = [:]
    var stamps: [String: String] = [:]
    for (robot, stamp) in robots {
        guard library.model(robot: robot, world: world) != nil else { continue }
        let (sim, info) = try openWorld(library, world: world, robot: robot)
        stamps[robot] = stamp
        for task in info.tasks {
            guard let target = task.needs.first else { continue }
            let trial = ReachTrial(sim: sim, info: info, task: task, target: target)
            var gaps: [Double] = [], falls = 0
            var rng = SplitMix(seed: stableSeed(world + "/" + task.id + "/" + robot))
            for facing in [false, true] {
                for k in 0..<runs {
                    let j = k == 0 ? (0.0, 0.0, 0.0) : (rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), rng.uniform(-0.03, 0.03))
                    let (gap, fell) = trial.run(facing: facing, jitter: j)
                    gaps.append(gap)
                    if fell { falls += 1 }
                }
            }
            let passes = gaps.filter { $0 < ReachTrial.pinch }.count
            var row = tasks[task.id] ?? [:]
            row[robot] = ["thing": target, "passes": passes, "runs": gaps.count, "median_gap_m": (gaps.sorted()[gaps.count / 2] * 1000).rounded() / 1000,
                         "min_gap_m": ((gaps.min() ?? 9) * 1000).rounded() / 1000, "falls": falls]
            tasks[task.id] = row
            print(String(format: "%@/%@ %@: %d of %d reached the %@, median gap %.3f m, %d falls", world, task.id, robot, passes, gaps.count, target, gaps.sorted()[gaps.count / 2], falls))
        }
    }
    result["robots"] = stamps
    result["tasks"] = tasks
    let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: URL(fileURLWithPath: out), options: .atomic)
}

/// One robot reaching for one thing from a chore's spawn: the measurement reachCheck repeats.
struct ReachTrial {
    static let pinch = 0.085, seconds = 10.0
    let sim: WorldSim
    let info: WorldInfo
    let task: WorldTask
    let target: String

    func run(facing: Bool, jitter: (Double, Double, Double)) -> (gap: Double, fell: Bool) {
        let s = task.spawn.flatMap { n in info.spawns.first { $0.id == n } } ?? info.spawns.first!
        sim.reset()
        var yaw = s.yaw
        if facing {
            let p = SimTaskState(sim).position(target)
            yaw = atan2(p.y - s.y, p.x - s.x)
        }
        sim.stand(x: s.x + jitter.0, y: s.y + jitter.1, yaw: yaw + jitter.2, floor: s.floor.map { info.floors[$0].z } ?? 0)
        sim.settle(seconds: 0.5)
        sim.easeArmsIn()
        let state = SimTaskState(sim)
        let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
        var c = ControlState(copyArms: true, mode: .follow, view: .inside)
        c.assist = true
        sim.prepareTick(head: head, hands: [ScriptedPerson.none, ScriptedPerson.none], controls: c)
        sim.placeHere(head: head)
        let b0 = state.position(target), base0 = V2(sim.basePosition().x, sim.basePosition().y)
        let ry = sim.robot.yaw(sim.d)
        let grip = -sin(ry) * (b0.x - base0.x) + cos(ry) * (b0.y - base0.y) > 0 ? 0 : 1
        // ScriptedPerson's: the hand starts at rest (at the person's side, unless SCRIPTED_HANDS=ahead) and goes up before it goes out. The head's at the origin, facing -z.
        let side: Double = grip == 1 ? 1 : -1
        let r = PersonHands.rest(side), i = PersonHands.idle(-side)
        var wrist = V3(r.across, r.up, -r.forward)
        let idleWrist = V3(i.across, i.up, -i.forward), idleAlong = PersonHands.ahead ? V3(0, 0, -1) : PersonHands.restPointing(forward: V3(0, 0, -1))
        var best = 9.0, t = 0.0, descend = 0.0
        while t < Self.seconds {
            let at = state.position(target)
            let base2 = V2(sim.basePosition().x, sim.basePosition().y)
            let toRobot = simd_normalize(base2 - V2(at.x, at.y))
            let half = sim.hands.reach(of: target, along: toRobot)
            if t > 2 { descend = min(descend + 0.0015, 0.26) }
            let edge = at + V3(toRobot.x, toRobot.y, 0) * (half + 0.04) + V3(0, 0, 0.28 - descend)
            let want = sim.frame.map { AR2R.transpose * ($0.origin + rotz($0.yaw) * edge) } ?? wrist
            let point = sim.frame.map { AR2R.transpose * ($0.origin + rotz($0.yaw) * at) } ?? wrist
            wrist += simd_clamp(PersonHands.raise(from: wrist, to: want) - wrist, V3(repeating: -0.012), V3(repeating: 0.012))
            let working = spHand(side: grip, wrist: wrist, along: simd_normalize(point - want + V3(0, -0.05, 0)), pinch: false)
            let idle = spHand(side: 1 - grip, wrist: idleWrist, along: idleAlong, pinch: false)
            sim.prepareTick(head: head, hands: grip == 1 ? [idle, working] : [working, idle], controls: c)
            for _ in 0..<sim.substeps { sim.substep() }
            sim.finishTick()
            best = min(best, sim.hands.gap(sim.d, side: grip, to: target))
            if sim.fell { return (best, true) }
            t += Humanoid.stepDt
        }
        return (best, false)
    }
}

private struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform(_ lo: Double, _ hi: Double) -> Double { lo + (hi - lo) * Double(next() >> 11) / Double(1 << 53) }
}

private func stableSeed(_ s: String) -> UInt64 { s.utf8.reduce(1469598103934665603) { ($0 ^ UInt64($1)) &* 1099511628211 } }
