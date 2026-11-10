import Foundation
import simd

/// A scripted person, in ARKit's frame: position on the floor and heading over time. Heading 0 looks along -z.
struct Leg { let seconds: Double; let speed: Double; let turnRate: Double }

private func head(x: Double, z: Double, heading: Double, height: Double = 1.6) -> [Double] {
    // a rotation about +y by -heading: heading is measured to the person's left of -z... ARKit's y up, so turning left is +y
    let h = heading / 2
    return [x, height, z, 0, sin(h), 0, cos(h)]
}

/// Do its feet slide? What matters is the sole against the floor, not the ankle, which moves as a planted foot rolls heel to toe. So: for every contact between a foot and the floor, the speed
/// over the floor of the point of the foot at that contact.
final class FootWatch {
    let mirror: WorldSim
    let feet: [Int]
    var floor: Int32
    var speeds: [Double] = []
    var slid = 0.0
    var loaded: [Double] = []       // the same, only while that foot carries at least a third of the robot's weight: standing on it, not lifting off or landing
    var slidLoaded = 0.0

    init(_ mirror: WorldSim) {
        self.mirror = mirror
        let names: [String] = ["left_ankle_roll_link", "right_ankle_roll_link", "left_ankle_link", "right_ankle_link"]
        let model = mirror.m
        feet = names.map { (n: String) -> Int in Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), n)) }.filter { $0 >= 0 }      // the H1's feet are its ankle links
        floor = mj_name2id(mirror.m, Int32(mjOBJ_GEOM.rawValue), "floor")
    }

    func sample() {
        let d = mirror.d, m = mirror.m
        let dt = m.pointee.opt.timestep
        for s in 0..<2 {
            var worst = -1.0
            var load = 0.0
            var velocity = [mjtNum](repeating: 0, count: 6)
            mj_objectVelocity(m, d, Int32(mjOBJ_BODY.rawValue), Int32(feet[s]), &velocity, 0)
            let omega = V3(velocity[0], velocity[1], velocity[2]), linear = V3(velocity[3], velocity[4], velocity[5])
            let com = V3(d.pointee.xipos[3 * feet[s]], d.pointee.xipos[3 * feet[s] + 1], d.pointee.xipos[3 * feet[s] + 2])
            for i in 0..<Int(d.pointee.ncon) {
                let c = d.pointee.contact[i]
                let g1 = c.geom.0, g2 = c.geom.1
                guard g1 == floor || g2 == floor, Int(m.pointee.geom_bodyid[Int(g1 == floor ? g2 : g1)]) == feet[s] else { continue }
                let r = V3(c.pos.0, c.pos.1, c.pos.2) - com
                let v = linear + simd_cross(omega, r)
                let speed = simd_length(SIMD2(v.x, v.y))
                worst = max(worst, speed)
                var wrench = [mjtNum](repeating: 0, count: 6)
                mj_contactForce(m, d, Int32(i), &wrench)
                load += abs(wrench[0])
            }
            if worst >= 0 {
                speeds.append(worst)
                slid += worst * dt
                if load > 115 {         // a third of 35 kg
                    loaded.append(worst)
                    slidLoaded += worst * dt
                }
            }
        }
    }
}

private func stats(_ v: [Double]) -> String {
    String(format: "median %.2f p95 %.2f max %.2f", percentile(v, 50), percentile(v, 95), v.max() ?? 0)
}

/// One person's route through one mode. Prints what a person would notice.
private func route(assets: URL, name: String, legs: [Leg], controls: ControlState, events: [(Double, (inout ControlState) -> Void)] = []) throws {
    let mirror = try makeSim(assets, robot: ProcessInfo.processInfo.environment["WALK_ROBOT"] ?? "g1")
    mirror.setFootFriction(Double(ProcessInfo.processInfo.environment["G1_FOOT_FRICTION"] ?? "") ?? 1.2)      // as the app
    mirror.settle()
    let watch = FootWatch(mirror)
    var x = 0.0, z = 0.0, heading = 0.0
    var c = controls
    if ProcessInfo.processInfo.environment["WALK_ARMS"] != nil { c.copyArms = true }       // nobody's hands in view: the arms at the mapper's waiting pose, on a two-net robot its arms net
    var t = 0.0
    var ahead = [Double](), gaps = [Double](), tilts = [Double](), walked = 0.0, lastBase = mirror.basePosition(), walkTicks = 0, steps = 0
    var pending = events
    let none = HandInput(pose: nil, tracked: false)
    var fell = false
    for leg in legs {
        for _ in 0..<Int(leg.seconds / Humanoid.stepDt) {
            heading += leg.turnRate * Humanoid.stepDt
            x += -sin(heading) * leg.speed * Humanoid.stepDt     // forward is -z at heading 0, turning left leads to -x
            z += -cos(heading) * leg.speed * Humanoid.stepDt
            var tick = c
            while let e = pending.first, e.0 <= t {
                e.1(&tick)
                c.mode = tick.mode; c.facing = tick.facing
                pending.removeFirst()
            }
            let h = head(x: x, z: z, heading: heading)
            mirror.prepareTick(head: h, hands: [none, none], controls: tick)
            for _ in 0..<mirror.substeps {
                mirror.substep()
                watch.sample()
            }
            mirror.finishTick()
            t += Humanoid.stepDt
            let b = mirror.basePosition()
            walked += simd_length(SIMD2(b.x - lastBase.x, b.y - lastBase.y))
            lastBase = b
            if mirror.robot.walkingPolicy { walkTicks += 1 }
            steps += 1
            tilts.append(mirror.tilt())
            if ProcessInfo.processInfo.environment["WALK_TRACE"] == name { print(String(format: "TRACE t %.2f cmd %.2f %.2f %.2f tilt %.1f z %.3f", t, mirror.robot.cmd.x, mirror.robot.cmd.y, mirror.robot.cmd.z, mirror.tilt(), mirror.basePosition().z)) }
            if let f = mirror.frame {
                let p = f.fromARKit(V3(x, 1.6, z))
                let to = SIMD2(b.x - p.x, b.y - p.y)
                gaps.append(simd_length(to))
                let forward = rotz(wrapAngle(heading - f.yaw)) * V3(1, 0, 0)
                ahead.append(simd_dot(to, SIMD2(forward.x, forward.y)))
            }
            if mirror.fell { fell = true; break }
        }
        if fell { break }
    }
    print("\(name): \(String(format: "%.1f", t)) s, robot walked \(String(format: "%.2f", walked)) m (on the Walk policy \(walkTicks * 100 / max(steps, 1))% of the time), fell \(fell), peak tilt \(String(format: "%.1f", tilts.max() ?? 0)) deg")
    print("  distance to the person m: \(stats(gaps)); in front of them m: \(stats(ahead)), min \(String(format: "%.2f", ahead.min() ?? 0)), at the end \(String(format: "%.2f", ahead.last ?? 0))")
    let moving = watch.speeds.filter { $0 > 0.03 }.count * 100 / max(watch.speeds.count, 1)
    print("  carrying weight, sole speed cm/s: \(stats(watch.loaded.map { $0 * 100 })); slid \(String(format: "%.2f", watch.slidLoaded)) m")
    print("  sole on the floor, fastest contact point cm/s: \(stats(watch.speeds.map { $0 * 100 })); over 3 cm/s \(moving)% of the time; total slid \(String(format: "%.2f", watch.slid)) m of \(String(format: "%.2f", walked)) walked")
}

func walkCheck(assets: URL) throws {
    let stand = Leg(seconds: 2, speed: 0, turnRate: 0)
    func follow(_ facing: Bool = false) -> ControlState { ControlState(copyArms: false, mode: .follow, facing: facing) }
    try route(assets: assets, name: "standing, for the slide with no walking", legs: [Leg(seconds: 8, speed: 0, turnRate: 0)], controls: follow())
    try route(assets: assets, name: "slow walk ahead 3 m", legs: [stand, Leg(seconds: 6, speed: 0.5, turnRate: 0), stand, stand], controls: follow())
    try route(assets: assets, name: "normal walk 5 m", legs: [stand, Leg(seconds: 5, speed: 1.0, turnRate: 0), stand, stand, stand], controls: follow())
    try route(assets: assets, name: "turn on the spot 90 deg", legs: [stand, Leg(seconds: 2, speed: 0, turnRate: .pi / 4), stand, stand, stand, stand], controls: follow())
    try route(assets: assets, name: "walk, turn left, walk, back up", legs: [stand, Leg(seconds: 4, speed: 0.6, turnRate: 0), Leg(seconds: 2, speed: 0.3, turnRate: .pi / 4), Leg(seconds: 4, speed: 0.6, turnRate: 0), stand, Leg(seconds: 3, speed: -0.3, turnRate: 0), stand, stand], controls: follow())
    try route(assets: assets, name: "tracking jumps 0.3 m while it stands", legs: [stand, stand, Leg(seconds: 0.02, speed: 15, turnRate: 0), stand, stand, stand], controls: follow())
    var wander = [Leg]()
    for i in 0..<15 {
        let speed: Double = 0.5 + 0.1 * Double(i % 4)
        let turn: Double = i % 2 == 0 ? 0.5 : -0.4
        let pause: Double = i % 3 == 0 ? 1.0 : 0
        wander.append(Leg(seconds: 2, speed: speed, turnRate: turn))
        wander.append(Leg(seconds: 1, speed: 0, turnRate: pause))
        wander.append(Leg(seconds: 1, speed: 0.3, turnRate: 0))
    }
    try route(assets: assets, name: "a room's worth of wandering, 60 s", legs: wander, controls: follow())
    try route(assets: assets, name: "facing me, walking at it", legs: [stand, stand, Leg(seconds: 4, speed: 0.4, turnRate: 0), stand, stand], controls: follow(true))
    try route(assets: assets, name: "stay, facing me, walking round it", legs: [stand, Leg(seconds: 10, speed: 0.5, turnRate: -0.5), stand, stand], controls: ControlState(copyArms: false, mode: .stay, facing: true))
    try route(assets: assets, name: "send it 3 m off to the left", legs: [stand, Leg(seconds: 10, speed: 0, turnRate: 0)], controls: ControlState(copyArms: false, mode: .send),
              events: [(1.0, { $0.sendTo = V3(-3, 0, -1.1) })])
    try route(assets: assets, name: "come here, after being sent away", legs: [stand, Leg(seconds: 8, speed: 0, turnRate: 0), Leg(seconds: 8, speed: 0, turnRate: 0)], controls: ControlState(copyArms: false, mode: .send),
              events: [(1.0, { $0.sendTo = V3(2, 0, -2.5) }), (9.0, { $0.comeHere = true })])
}

/// Wave with nobody's arms to copy: up, and down again afterwards.
func waveCheck(assets: URL) throws {
    let none = HandInput(pose: nil, tracked: false)
    let h = head(x: 0, z: 0, heading: 0)
    let mirror = try makeSim(assets)
    mirror.settle()
    let wrist = mirror.wristBody[1]
    var c = ControlState(copyArms: false, mode: .stay)
    var top = 0.0
    for k in 0..<400 {
        c.wave = k == 25
        mirror.prepareTick(head: h, hands: [none, none], controls: c)
        for _ in 0..<mirror.substeps { mirror.substep() }
        mirror.finishTick()
        top = max(top, mirror.d.pointee.xpos[3 * wrist + 2])
    }
    let end = mirror.d.pointee.xpos[3 * wrist + 2]
    print(String(format: "wave: right wrist rose to %.2f m and ended at %.2f m, fell %@", top, end, mirror.fell ? "yes" : "no"))
    if end > 1.0 || top < 1.05 { die("FAIL: the arm should go up and come down") }
}

/// A fall the headset recorded, run again here with the app's settings.
func fallReplay(assets: URL, path: String, follow: Bool) throws {
    let take = try Take(path: path)
    // its .json says which robot, world, view and controls; without them, the G1 in your room as before
    let report = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path.replacingOccurrences(of: ".avp", with: ".json"))))) as? [String: Any] ?? [:]
    let robot = report["robot"] as? String ?? "g1", world = report["world"] as? String ?? AssetLibrary.yourRoomID
    var offset = 0.0
    let mirror: WorldSim
    if world != AssetLibrary.yourRoomID {
        let (sim, info) = try openWorld(AssetLibrary(root: assets), world: world, robot: robot)
        if let start = report["start"] as? [String: Any], let q = start["qpos"] as? [Double], q.count == Int(sim.m.pointee.nq) {
            for i in q.indices { sim.d.pointee.qpos[i] = q[i] }
            if let v = start["qvel"] as? [Double], v.count == Int(sim.m.pointee.nv) { for i in v.indices { sim.d.pointee.qvel[i] = v[i] } }
            mj_forward(sim.m, sim.d)
            if let f = start["frame"] as? [Double], f.count == 4 { sim.setFrame(RoomFrame(origin: V3(f[0], f[1], f[2]), yaw: f[3])) }
            if let t = start["t"] as? Double { offset = t - (report["take_t0"] as? Double ?? t) }
            print(String(format: "from the robot's own state %.1f s into the take", offset))
        } else if let s = info.spawns.first {
            sim.stand(x: s.x, y: s.y, yaw: s.yaw)       // where it really stood isn't in the record: only the person's moves are replayed, from a spawn
        }
        mirror = sim
    } else {
        mirror = try makeSim(assets, robot: robot)
        mirror.setFootFriction(1.2)
    }
    if offset == 0 { mirror.settle() }
    var c = ControlState(copyArms: report["copy_arms"] as? Bool ?? true, mode: follow || report["mode"] as? String == "follow" ? .follow : .stay)
    c.view = report["view"] as? String == "inside" ? .inside : .behind
    c.assist = report["assist"] as? Bool ?? false
    print("replaying \(robot) in \(world), view \(c.view), mode \(c.mode), assist \(c.assist)")
    print(String(format: "%.1f s of take", take.duration))
    var nextPrint = 0.0
    let startTime = mirror.time
    while mirror.time - startTime + offset < take.duration && !mirror.fell {
        let (head, hands) = take.at(mirror.time - startTime + offset)
        mirror.prepareTick(head: head, hands: hands, controls: c)
        for _ in 0..<mirror.substeps { mirror.substep() }
        mirror.finishTick()
        if mirror.time >= nextPrint {
            nextPrint += 1
            print(String(format: "%5.1f s tilt %5.1f pelvis %.2f wrist err %4.1f/%4.1f cm seen %d%d crouch %.2f  ", mirror.time, mirror.tilt(), mirror.basePosition().z, mirror.wristError(0) * 100, mirror.wristError(1) * 100,
                         mirror.lastTracked[0] ? 1 : 0, mirror.lastTracked[1] ? 1 : 0, mirror.robot.height) + mirror.contactPairs().joined(separator: ", "))
        }
    }
    print(String(format: "ended at %.1f s, fell %@, peak tilt %.1f", mirror.time, mirror.fell ? "yes" : "no", mirror.maxTilt))
}

/// The recorder on a real fall and the guard on a fall loop, through the app's own thread: hard shoves until it falls, and back with what it recorded.
func recorderCheck(assets: URL, out: URL) throws {
    let mirror = try makeSim(assets)
    mirror.setFootFriction(1.2)
    mirror.shoveNewtons = 900
    let loop = SimLoop(mirror: mirror)
    loop.recordTo = out
    let h = head(x: 0, z: 0, heading: 0)
    loop.input = { TickInput(head: h, hands: [HandInput(pose: nil, tracked: false), HandInput(pose: nil, tracked: false)]) }
    loop.controls.change { $0.copyArms = true; $0.mode = .stay }
    loop.start()
    let start = Date()
    while Date().timeIntervalSince(start) < 13 {
        Thread.sleep(forTimeInterval: 0.2)
        loop.controls.change { $0.shove = true }
    }
    loop.stop()
    let s = loop.currentStats
    print("after 13 s of shoves: falls \(s.falls), arm copying stopped \(s.armsStopped)")
    Thread.sleep(forTimeInterval: 0.5)
    let dir = out.appendingPathComponent("falls")
    let files = (try? FileManager.default.contentsOfDirectory(atPath: dir.path).sorted()) ?? []
    print(files.joined(separator: "\n"))
}

func shoveCheck(assets: URL, newtons: [Double], robot: String = "g1", assist: Bool = false) throws {
    let none = HandInput(pose: nil, tracked: false)
    let h = head(x: 0, z: 0, heading: 0)
    for n in newtons {
        var falls = 0, tiltPeak = 0.0
        let trials = 16
        for k in 0..<trials {
            let mirror = try makeSim(assets, robot: robot)
            mirror.setFootFriction(1.2)
            mirror.settle()
            var c = ControlState(copyArms: false, mode: .stay)
            c.assist = assist
            for i in 0..<250 {
                let a = Double(k) / Double(trials) * 2 * .pi     // every direction, the same each run
                c.shoveWith = i == 25 ? V3(n * cos(a), n * sin(a), 0) : nil
                mirror.prepareTick(head: h, hands: [none, none], controls: c)
                for _ in 0..<mirror.substeps { mirror.substep() }
                mirror.finishTick()
                if mirror.fell { falls += 1; break }
            }
            tiltPeak = max(tiltPeak, mirror.maxTilt)
        }
        print(String(format: "\(robot) shove %.0f N for 0.20 s%@: fell %d of %d, peak tilt %.0f deg", n, assist ? " with assist" : "", falls, trials, tiltPeak))
    }
}

/// A robot other than the one everything else was proven on: its network against onnxruntime on recorded inputs, then the same commands as Python's run, tick by tick.
/// arms: a robot's second net (`locomotion_arms`, the R1 AIR's 831) against its own reference, parity/robot_<id>_arms. R1AI_PARITY: another parity folder.
func robotCheck(assets: URL, id: String, arms: Bool = false) throws {
    let root = ProcessInfo.processInfo.environment["R1AI_PARITY"].map { Foundation.URL(fileURLWithPath: $0) }
        ?? Foundation.URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".cache/r1ai/avp_native/parity")
    let parity = root.appendingPathComponent("robot_\(id)" + (arms ? "_arms" : ""))
    let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: parity.appendingPathComponent("meta.json"))) as! [String: Any]
    let library = AssetLibrary(root: assets)
    let def = try RobotDefinition.load(library.robotFolder(id))
    guard !arms || def.locomotionArms != nil else { die("\(id) has one net: no --arms") }
    let spec = arms ? def.locomotionArms! : def.locomotion
    let inputs = meta["inputs"] as! Int, outputs = meta["outputs"] as! Int
    let cases = try readFloats(parity.appendingPathComponent("policy.bin").path)
    let row = inputs + outputs
    var worst: Float = 0
    var out = [Float](repeating: 0, count: outputs)
    let policyFile = library.robotFolder(id).appendingPathComponent(spec.policy ?? "")
    if spec.type == "lstm_phase" {
        let net = try LSTMPolicy(contentsOf: policyFile, inputs: inputs, hidden: spec.lstmHidden ?? 0, layers: spec.layers ?? [])
        cases.withUnsafeBufferPointer { c in
            for i in 0..<(cases.count / row) {       // in order: it has a memory
                net.run(c.baseAddress! + i * row, &out)
                for k in 0..<outputs { worst = max(worst, abs(out[k] - c[i * row + inputs + k])) }
            }
        }
    } else if spec.type == "x1_dh" {
        let net = try X1Net(contentsOf: policyFile, frames: spec.history ?? 66, features: spec.frame ?? 47)
        cases.withUnsafeBufferPointer { c in
            for i in 0..<(cases.count / row) {
                net.run(c.baseAddress! + i * row, &out)
                for k in 0..<outputs { worst = max(worst, abs(out[k] - c[i * row + inputs + k])) }
            }
        }
    } else {
        let net = try MLP(contentsOf: policyFile, shapes: spec.layers ?? [])
        cases.withUnsafeBufferPointer { c in
            for i in 0..<(cases.count / row) {
                net.run(c.baseAddress! + i * row, &out)
                for k in 0..<outputs { worst = max(worst, abs(out[k] - c[i * row + inputs + k])) }
            }
        }
    }
    print("\(id)\(arms ? " arms net" : "") policy: \(cases.count / row) recorded inputs, max |swift - reference| \(worst)")
    if worst > 2e-4 { die("FAIL: over tolerance 2e-4") }

    let sim = try makeSim(assets, robot: id)
    if arms { sim.robot.useArmsNet(true, sim.d, blend: false) }
    let trace = try Data(contentsOf: parity.appendingPathComponent("trace.bin")).withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
    let width = meta["row"] as! Int
    var at = 0
    var baseWorst = 0.0, jointWorst = 0.0, firstOff: Int?
    let legs = meta["legs"] as! [[Any]]
    for leg in legs {
        let c = leg[0] as! [Double], seconds = (leg[1] as! NSNumber).doubleValue
        sim.robot.cmd = SIMD3(c[0], c[1], c[2])
        for _ in 0..<Int(seconds / Humanoid.stepDt) {
            sim.robot.policyStep(sim.d)
            for _ in 0..<sim.substeps { sim.substep() }
            sim.finishTick()
            let t = at * width
            let root = sim.robot.rootQ
            for k in 0..<2 { baseWorst = max(baseWorst, abs(sim.d.pointee.qpos[root + k] - trace[t + root + k])) }
            for (i, q) in sim.robot.qadr.enumerated() {
                let e = abs(sim.d.pointee.qpos[q] - trace[t + root + 7 + i])
                jointWorst = max(jointWorst, e)
                if firstOff == nil, e > 1e-6 { firstOff = at }
            }
            at += 1
        }
    }
    let b = sim.basePosition()
    print(String(format: "\(id) run: %d ticks, Swift ended at (%.3f, %.3f, %.3f), Python at \(meta["end"]!); base max diff %.4f m, joints max diff %.4f rad, first > 1e-6 at tick \(firstOff.map(String.init) ?? "never"); fell \(sim.fell), peak tilt %.1f", at, b.x, b.y, b.z, baseWorst, jointWorst, sim.maxTilt))
}

/// avp/training/fixtures/checks.json: tasks.check's own answers.
func tasksCheck(path: String) throws {
    struct Case: Decodable {
        struct Body: Decodable { var pos: [Double]; var speed: Double?; var held: Bool? }
        var name: String?
        var success: TaskSuccess
        var bodies: [String: Body]
        var pass: Bool
        var counted: Int
        var needed: Int
        var total: Int
    }
    struct Fixed: TaskState {
        let s: [String: Case.Body]
        func position(_ b: String) -> V3 { let p = s[b]!.pos; return V3(p[0], p[1], p[2]) }
        func speed(_ b: String) -> Double { s[b]?.speed ?? 0 }
        func held(_ b: String) -> Bool { s[b]?.held ?? false }
    }
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let top = try JSONSerialization.jsonObject(with: data)
    let list: Data
    if let d = top as? [String: Any], let c = d["cases"] { list = try JSONSerialization.data(withJSONObject: c) } else { list = data }
    let cases = try JSONDecoder().decode([Case].self, from: list)
    var bad = 0
    for (i, c) in cases.enumerated() {
        let got = TaskCheck.check(c.success, Fixed(s: c.bodies))
        if got.pass != c.pass || got.counted != c.counted || got.needed != c.needed || got.total != c.total {
            bad += 1
            print("case \(i) \(c.name ?? ""): got \(got), expected pass \(c.pass) \(c.counted)/\(c.needed)/\(c.total)")
        }
    }
    print("tasks: \(cases.count) fixtures, \(bad) wrong")
    if bad > 0 { die("FAIL") }
}
