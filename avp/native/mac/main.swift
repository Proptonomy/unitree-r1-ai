import Foundation
import simd

/// The port's proof, on the Mac with the same Swift and the same engine sources the headset runs. tools/reference.py makes the reference.
///
///     g1sim-check version
///     g1sim-check policy <assets> <parity dir>              each network against onnxruntime on recorded inputs
///     g1sim-check replay <assets> <parity dir> <tracks.avp> [--arm m] [--seconds s]     the take through the whole stack, compared to Python's
///     g1sim-check timing <assets> [ticks]
///     g1sim-check render <assets> <out dir> <world> <robot> [--task id] [--scene wave|face] [--at s]    what the app draws, offscreen
///     g1sim-check world <assets> <world> <robot> [--task id] [--recordings dir] [--seconds s]     the vertical slice: a task from the world's json, a scripted person, the live score, a recording; WORLD_SEED=n jitters the spawn, for batches over seeds
///     g1sim-check session <assets> <world> <robot> <dir>  the real-time thread through a whole session by its controls: task, teleport, shove, pause, reset
///     g1sim-check worlds <assets> [world ...]             every world with every robot: stands at every spawn? tick cost, a walk by itself, tasks that don't solve themselves
///     g1sim-check robot <assets> <id> [--arms]            a robot's network against onnxruntime, and a run against Python's, tick by tick; --arms: its second net (the R1 AIR's 831)
///     g1sim-check armswitch <assets> [robot] [--assist] [--blend steps]   a two-net robot's arms copied on and off, standing, walking, turning: falls on the switch
///     g1sim-check tasks <checks.json>                     the task checks against avp/training's fixtures
///     g1sim-check walk <assets>                           a scripted person walking about, through every walking mode: lag, falls, how far stance feet slide
///     g1sim-check shove <assets> [newtons]                how often it stays up
///     g1sim-check fall <assets> <file.avp> [follow]      a fall the headset recorded (Documents/falls), run again here second by second
///     g1sim-check loop <assets> <seconds> [tracks.avp]    the app's real-time thread, paced by the clock, standing or replaying a take
let args = CommandLine.arguments
func die(_ s: String) -> Never { print(s); exit(1) }

/// G1 on the empty floor, from <assets>/robots. arm: the person's, for the Python comparisons.
func makeSim(_ assets: URL, robot: String = "g1", arm: Double? = nil) throws -> WorldSim {
    let library = AssetLibrary(root: assets)
    guard let model = library.model(robot: robot, world: AssetLibrary.yourRoomID) else { die("no \(robot) in \(assets.path)/robots: run tools/robots.py") }
    let sim = try WorldSim(model: model, robotFolder: library.robotFolder(robot))
    if let arm { sim.map.g.humanArmM = arm }
    if let a = ProcessInfo.processInfo.environment["ARM_ACCEL"].flatMap({ Double($0) }) { sim.armAccelLimit = a }
    contactFromEnv(sim)
    return sim
}

/// GRIP_CONE=elliptic GRIP_IMPRATIO=10 GRIP_NOSLIP=3: a contact model to try, in any check.
func contactFromEnv(_ sim: WorldSim) {
    let env = ProcessInfo.processInfo.environment
    if let near = env["HANDS_NEAR"].flatMap({ Double($0) }) { WorldSim.handsNearM = near; WorldSim.handsFarM = near + 0.2 }     // 99: the old rule, hands always in the world
    if let k = env["CATCH_TICKS"].flatMap({ Int($0) }) { WorldHands.catchTicks = k }
    if let mu = env["GRIP_MU"].flatMap({ Double($0) }) { sim.setFootFriction(mu) }
    if let tc = env["GRIP_SOLREF"].flatMap({ Double($0) }) {
        for g in 0..<Int(sim.m.pointee.ngeom) { sim.m.pointee.geom_solref[2 * g] = tc }
    }
    if let tc = env["FOOT_SOLREF"].flatMap({ Double($0) }) { sim.setFootContact(timeconst: tc) }
    guard env["GRIP_CONE"] != nil || env["GRIP_IMPRATIO"] != nil || env["GRIP_NOSLIP"] != nil else { return }
    sim.setContactModel(elliptic: env["GRIP_CONE"] == "elliptic", impratio: env["GRIP_IMPRATIO"].flatMap { Double($0) } ?? 1, noslip: env["GRIP_NOSLIP"].flatMap { Int($0) } ?? 0)
}

func readFloats(_ path: String) throws -> [Float] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

func percentile(_ v: [Double], _ p: Double) -> Double {
    guard !v.isEmpty else { return .nan }
    let s = v.sorted()
    let at = p / 100 * Double(s.count - 1)
    let lo = Int(at), hi = min(lo + 1, s.count - 1)
    return s[lo] + (s[hi] - s[lo]) * (at - Double(lo))
}

func checkPolicy(assets: URL, parity: String) throws {
    for name in ["balance", "walk"] {
        let net = try Policy(contentsOf: assets.appendingPathComponent("policy_\(name).bin"))
        let cases = try readFloats("\(parity)/policy_\(name).bin")
        let row = Policy.inputSize + Policy.outputSize
        let n = cases.count / row
        var worst: Float = 0, worstRel: Float = 0, sum: Float = 0
        var out = [Float](repeating: 0, count: Policy.outputSize)
        let t0 = Date()
        cases.withUnsafeBufferPointer { c in
            for i in 0..<n {
                net.run(c.baseAddress! + i * row, &out)
                for k in 0..<Policy.outputSize {
                    let want = c[i * row + Policy.inputSize + k]
                    let e = abs(out[k] - want)
                    worst = max(worst, e)
                    worstRel = max(worstRel, e / max(abs(want), 1e-3))
                    sum += e
                }
            }
        }
        let us = Date().timeIntervalSince(t0) / Double(n) * 1e6
        print("policy \(name): \(n) recorded inputs, max |swift - onnxruntime| \(worst), mean \(sum / Float(n * Policy.outputSize)), max relative \(worstRel), \(String(format: "%.0f", us)) us each")
        if worst > 2e-4 { die("FAIL: over tolerance 2e-4") }
    }
    print("policy: PASS")
}

func replay(assets: URL, parity: String, tracks: String, arm: Double?, seconds: Double, walk: Bool) throws {
    let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(parity)/meta.json"))) as! [String: Any]
    var g = Geometry()
    g.humanArmM = arm ?? (meta["human_arm_m"] as! Double)
    let take = try Take(path: tracks)
    let mirror = try makeSim(assets, arm: g.humanArmM)
    mirror.settle()
        let controls = ControlState(copyArms: true, mode: walk ? .follow : .off)
    let settled = meta["settled_qpos"] as! [Double]
    var settleDiff = 0.0
    for i in 0..<settled.count { settleDiff = max(settleDiff, abs(settled[i] - mirror.d.pointee.qpos[i])) }
    let nq = Int(mirror.m.pointee.nq)
    let row = meta["row"] as! Int
    let trace = try Data(contentsOf: URL(fileURLWithPath: "\(parity)/trace.bin")).withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
    let ticks = trace.count / row
    var errors: [[Double]] = [[], []]
    var seenTicks = [0, 0]
    var total = 0
    var maxBase = 0.0, armDiff: [Double] = [], baseDiff: [Double] = [], firstDiverge: Int? = nil
    let duration = min(take.duration, seconds > 0 ? seconds : take.duration)
    let t0 = Date()
    while mirror.time < duration && !mirror.fell {
        let (head, hands) = take.at(mirror.time)
        mirror.prepareTick(head: head, hands: hands, controls: controls)
        for _ in 0..<mirror.substeps { mirror.substep() }
        mirror.finishTick()
        for s in 0..<2 where mirror.lastTracked[s] {
            errors[s].append(mirror.wristError(s))
            seenTicks[s] += 1
        }
        if total < ticks {
            let q = mirror.d.pointee.qpos!
            var bd = 0.0
            for i in 0..<2 { bd = max(bd, abs(q[i] - trace[total * row + i])) }
            maxBase = max(maxBase, bd)
            baseDiff.append(bd)
            var ad = 0.0
            for i in 0..<14 { ad = max(ad, abs(mirror.armQ[i / 7][i % 7] - trace[total * row + nq + i])) }
            armDiff.append(ad)
            if firstDiverge == nil, ad > 1e-6 { firstDiverge = total }
        }
        total += 1
    }
    let wall = Date().timeIntervalSince(t0)
    let drift = mirror.base0.map { simd_distance(SIMD2($0.x, $0.y), SIMD2(mirror.basePosition().x, mirror.basePosition().y)) } ?? 0
    func side(_ s: Int) -> String {
        String(format: "median %.3f p95 %.3f seen %.3f", percentile(errors[s], 50), percentile(errors[s], 95), Double(seenTicks[s]) / Double(max(1, total)))
    }
    print("swift: \(String(format: "%.2f", mirror.time)) s, fell \(mirror.fell), max tilt \(String(format: "%.1f", mirror.maxTilt)) deg, drift \(String(format: "%.3f", drift)) m")
    print("swift wrist error left:  \(side(0))")
    print("swift wrist error right: \(side(1))")
    print("python report: \(meta["report"]!)")
    print("settled qpos max diff \(settleDiff)")
    print("against Python, per tick: arm target max diff median \(String(format: "%.5f", percentile(armDiff, 50))) p99 \(String(format: "%.4f", percentile(armDiff, 99))) max \(String(format: "%.3f", armDiff.max() ?? 0)) rad; first > 1e-6 at tick \(firstDiverge.map(String.init) ?? "never"); base xy max \(String(format: "%.4f", maxBase)) m")
    print("realtime factor \(String(format: "%.1f", mirror.time / wall)), \(String(format: "%.2f", wall / Double(total) * 1e3)) ms per tick")
}

func timing(assets: URL, ticks: Int) throws {
    let report = try Bench.run(library: AssetLibrary(root: assets), ticks: ticks)
    print(report.text)
}

func paced(assets: URL, seconds: Double, tracks: String?, resetAt: Double? = nil, recordTo: URL? = nil) throws {
    let mirror = try makeSim(assets)
    mirror.setFootFriction(1.2)
    let loop = SimLoop(mirror: mirror)
    if let tracks {
        loop.controls.change { $0.copyArms = true; $0.mode = .off }
        let take = try Take(path: tracks)
        let start = Date()
        loop.input = {
            let (head, hands) = take.at(Date().timeIntervalSince(start))
            return TickInput(head: head, hands: hands)
        }
    }
    loop.recordTo = recordTo
    loop.start()
    if let resetAt {
        DispatchQueue.global().asyncAfter(deadline: .now() + resetAt) { loop.requestReset() }
    }
    var worstRealtime = 1.0
    var poses = [Float](), previous = [Float](), seq: UInt64 = 0, updates = 0, polls = 0
    var seen = Set<[Float]>()
    let end = Date().addingTimeInterval(seconds)
    while Date() < end {
        Thread.sleep(forTimeInterval: 1.0 / 90)     // as the render thread would
        polls += 1
        let now = loop.currentStats
        if now.simTime > 0, now.stalls == 0 { worstRealtime = min(worstRealtime, now.realtime) }
        if loop.copyPoses(into: &poses, previous: &previous, since: &seq) {
            updates += 1
            seen.insert(Array(poses[(7 * 2)..<(7 * 2 + 3)]))
        }
    }
    loop.stop()
    let s = loop.currentStats
    print(String(format: "real time %.3f, tick %.2f ms (max %.2f), prepare %.2f ms, substep %.3f ms, late ticks %d, dropped %.3f s, falls %d, sim %.1f s", s.realtime, s.tickComputeMs, s.tickComputeMaxMs, s.prepareMs, s.substepMs, s.lateTicks, s.droppedSeconds, s.falls, s.simTime))
    print("pacing: \(s.pacing), tier \(s.tier)")
    print(String(format: "stalls %d, %.1f s; lowest real time reported outside a stall %.3f", s.stalls, s.stalledSeconds, worstRealtime))
    print("a 90 Hz reader got a new pose on \(updates) of \(polls) frames, \(seen.count) different")
}

guard args.count >= 2 else { die("usage: see main.swift") }
switch args[1] {
case "version":
    print("mujoco \(String(cString: mj_versionString())), mj_version \(mj_version())")
case "policy":
    try checkPolicy(assets: URL(fileURLWithPath: args[2]), parity: args[3])
case "replay":
    var arm: Double?, seconds = 0.0, walk = false
    var i = 5
    while i < args.count {
        if args[i] == "--arm" { arm = Double(args[i + 1]) }
        if args[i] == "--seconds" { seconds = Double(args[i + 1]) ?? 0 }
        if args[i] == "--walk" { walk = true; i -= 1 }
        i += 2
    }
    try replay(assets: URL(fileURLWithPath: args[2]), parity: args[3], tracks: args[4], arm: arm, seconds: seconds, walk: walk)
case "timing":
    try timing(assets: URL(fileURLWithPath: args[2]), ticks: args.count > 3 ? Int(args[3]) ?? 1500 : 1500)
case "loop":
    let flags = Array(args.dropFirst(4))
    let resetAt = flags.firstIndex(of: "--reset-at").flatMap { Double(flags[$0 + 1]) }
    let take = flags.first.flatMap { $0.hasPrefix("--") ? nil : $0 }
    try paced(assets: URL(fileURLWithPath: args[2]), seconds: Double(args[3]) ?? 10, tracks: take, resetAt: resetAt)
case "fall":
    try fallReplay(assets: URL(fileURLWithPath: args[2]), path: args[3], follow: args.contains("follow"))
case "recorder":
    try recorderCheck(assets: URL(fileURLWithPath: args[2]), out: URL(fileURLWithPath: args[3]))
case "frames":
    let sem = DispatchSemaphore(value: 0)
    Task { @MainActor in
        do { try await framesCheck(assets: URL(fileURLWithPath: args[2]), world: args[3], robot: args[4], seconds: args.count > 5 ? Double(args[5]) ?? 10 : 10) } catch { print("frames failed: \(error)") }
        sem.signal()
    }
    while sem.wait(timeout: .now()) == .timedOut { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
case "again":
    try againCheck(assets: URL(fileURLWithPath: args[2]), world: args[3], robot: args[4], taskID: args[5], times: args.count > 6 ? Int(args[6]) ?? 3 : 3, fresh: args.contains("--fresh"))
case "behind":
    try behindCheck(assets: URL(fileURLWithPath: args[2]), only: Array(args.dropFirst(3)))
case "panel":
    panelCheck()
case "crown":
    crownCheck()
case "merge":
    let sem = DispatchSemaphore(value: 0)
    Task { @MainActor in
        do { try await mergeCheck(assets: URL(fileURLWithPath: args[2]), out: args[3], world: args[4], robots: args[5].split(separator: ",").map(String.init)) } catch { print("merge failed: \(error)") }
        sem.signal()
    }
    while sem.wait(timeout: .now()) == .timedOut { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
case "hotel":
    try hotelCheck(assets: URL(fileURLWithPath: args[2]), world: args[3], robot: args[4])
case "gate":
    try gateCheck(assets: URL(fileURLWithPath: args[2]), world: args[3], robot: args[4])
case "spawns":
    let rest = Array(args.dropFirst(3))
    var worlds = [String](), robots = ["g1"]
    var i = 0
    while i < rest.count {
        if rest[i] == "--robot" { robots = rest[i + 1].split(separator: ",").map(String.init); i += 2 } else { worlds.append(rest[i]); i += 1 }
    }
    try spawnsCheck(assets: URL(fileURLWithPath: args[2]), only: worlds, robots: robots)
case "session":
    try sessionCheck(assets: URL(fileURLWithPath: args[2]), world: args[3], robot: args[4], recordings: URL(fileURLWithPath: args[5]))
case "worlds":
    try worldsCheck(assets: URL(fileURLWithPath: args[2]), only: Array(args.dropFirst(3)))
case "world":
    let rest = Array(args.dropFirst(5))
    func flag(_ n: String) -> String? { rest.firstIndex(of: n).map { rest[$0 + 1] } }
    try worldCheck(assets: URL(fileURLWithPath: args[2]), world: args[3], robot: args[4], taskID: flag("--task"), recordings: flag("--recordings").map { URL(fileURLWithPath: $0) }, seconds: Double(flag("--seconds") ?? "") ?? 0, traceFrom: flag("--trace").flatMap { Double($0) }, assist: !rest.contains("--no-assist"))
case "robot":
    try robotCheck(assets: URL(fileURLWithPath: args[2]), id: args[3], arms: args.contains("--arms"))
case "armswitch":
    if let i = args.firstIndex(of: "--blend"), let n = Int(args[i + 1]) { Humanoid.switchBlendSteps = n }
    try armSwitchCheck(assets: URL(fileURLWithPath: args[2]), robot: args.count > 3 && !args[3].hasPrefix("--") ? args[3] : "r1_air", assist: args.contains("--assist"), hold: args.contains("--hold"))
case "tasks":
    try tasksCheck(path: args[2])
case "walk":
    try walkCheck(assets: URL(fileURLWithPath: args[2]))
    try waveCheck(assets: URL(fileURLWithPath: args[2]))
case "stress":
    try stressCheck(assets: URL(fileURLWithPath: args[2]))
case "fuzz":
    try fuzzCheck(assets: URL(fileURLWithPath: args[2]), trials: args.count > 3 ? Int(args[3]) ?? 200 : 200, seed: args.count > 4 ? UInt64(args[4]) ?? 1 : 1, facing: args.contains("facing"), wild: args.contains("wild"), mode: args.contains("follow") ? .follow : .stay,
                  robot: args.firstIndex(of: "--robot").map { args[$0 + 1] } ?? "g1", assist: args.contains("--assist"), world: args.firstIndex(of: "--world").map { args[$0 + 1] }, inside: args.contains("--inside"))
case "swing":
    let rest = Array(args.dropFirst(3))
    func opt(_ n: String) -> Double? { rest.firstIndex(of: n).flatMap { Double(rest[$0 + 1]) } }
    try swingCheck(assets: URL(fileURLWithPath: args[2]), robot: rest.firstIndex(of: "--robot").map { rest[$0 + 1] } ?? "g1", assist: rest.contains("--assist"), jointSpeed: opt("--speed"), accel: opt("--accel"), inside: rest.contains("--inside"), spring: !rest.contains("--no-spring"))
case "shove":
    try shoveCheck(assets: URL(fileURLWithPath: args[2]), newtons: args.count > 3 ? args[3].split(separator: ",").compactMap { Double($0) } : [120, 200, 300, 400], robot: ["r1", "r1_air", "h1", "h1_2", "t1", "x1", "bhl"].first { args.contains($0) } ?? "g1", assist: args.contains("assist"))
case "render":
    let a = URL(fileURLWithPath: args[2]), o = args[3], w = args[4], r = args[5]
    let rest = Array(args.dropFirst(6))
    func opt(_ n: String) -> String? { rest.firstIndex(of: n).map { rest[$0 + 1] } }
    try FileManager.default.createDirectory(atPath: o, withIntermediateDirectories: true)
    let sem = DispatchSemaphore(value: 0)
    Task { @MainActor in
        do { try await renderCheck(assets: a, out: o, world: w, robot: r, task: opt("--task"), tracks: opt("--tracks"), at: Double(opt("--at") ?? "") ?? 0, scene: opt("--scene")) } catch { print("render failed: \(error)"); exit(1) }
        sem.signal()
    }
    while sem.wait(timeout: .now() + 0.01) == .timedOut { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
case "video":
    let a = URL(fileURLWithPath: args[2]), o = args[3], w = args[4], r = args[5]
    let rest = Array(args.dropFirst(6))
    func opt(_ n: String) -> String? { rest.firstIndex(of: n).map { rest[$0 + 1] } }
    try FileManager.default.createDirectory(atPath: o, withIntermediateDirectories: true)
    let sem = DispatchSemaphore(value: 0)
    Task { @MainActor in
        do {
            try await videoCheck(assets: a, out: o, world: w, robot: r, tracks: opt("--tracks") ?? "", from: Double(opt("--from") ?? "") ?? 20,
                                 rooms: Int(opt("--rooms") ?? "") ?? 3, seconds: Double(opt("--seconds") ?? "") ?? 6)
        } catch { print("video failed: \(error)") }
        sem.signal()
    }
    while sem.wait(timeout: .now() + 0.01) == .timedOut { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
case "game":
    let a = URL(fileURLWithPath: args[2]), o = args[3], w = args[4], r = args[5]
    let rest = Array(args.dropFirst(6))
    func opt(_ n: String) -> String? { rest.firstIndex(of: n).map { rest[$0 + 1] } }
    try FileManager.default.createDirectory(atPath: o, withIntermediateDirectories: true)
    let sem = DispatchSemaphore(value: 0)
    Task { @MainActor in
        do {
            try await gameCheck(assets: a, out: o, world: w, robot: r, chores: opt("--chores").map { $0.split(separator: ",").map(String.init) }, level: ShiftLevel(rawValue: Int(opt("--level") ?? "") ?? 0) ?? .standard,
                                recordings: opt("--recordings").map { URL(fileURLWithPath: $0) }, fps: Double(opt("--fps") ?? "") ?? 5, video: !rest.contains("--no-video"), tutorial: rest.contains("--tutorial"))
        } catch { print("game failed: \(error)"); exit(1) }
        sem.signal()
    }
    while sem.wait(timeout: .now() + 0.01) == .timedOut { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
case "reach":
    // g1sim-check reach <assets> <world> <out.json> --robots g1=<stamp>,t1=<stamp> [--runs 5]
    let rest = Array(args.dropFirst(5))
    func opt(_ n: String) -> String? { rest.firstIndex(of: n).map { rest[$0 + 1] } }
    let robots = (opt("--robots") ?? "g1=").split(separator: ",").map { r -> (id: String, stamp: String) in
        let kv = r.split(separator: "=", maxSplits: 1).map(String.init)
        return (kv[0], kv.count > 1 ? kv[1] : "")
    }
    try MainActor.assumeIsolated {
        try reachCheck(assets: URL(fileURLWithPath: args[2]), world: args[3], out: args[4], robots: robots, runs: Int(opt("--runs") ?? "") ?? 5)
    }
case "game-logic":
    gameLogicCheck()
default:
    die("unknown \(args[1])")
}
