import Foundation
import simd

/// Open a world the way the app does.
func openWorld(_ library: AssetLibrary, world id: String, robot: String) throws -> (WorldSim, WorldInfo) {
    let info = try JSONDecoder().decode(WorldInfo.self, from: Data(contentsOf: library.worldFolder(id).appendingPathComponent("world.json")))
    guard let model = library.model(robot: robot, world: id) else { die("\(robot) in \(id) hasn't been built: tools/build_world_physics.py \(id) \(robot)") }
    let clearance = try? Clearance(data: Data(contentsOf: library.worldFolder(id).appendingPathComponent("physics/clearance.bin")))
    let sim = try WorldSim(model: model, robotFolder: library.robotFolder(robot), world: info, clearance: clearance)
    sim.setFootFriction(1.2)
    if ProcessInfo.processInfo.environment["NO_SPRING"] != nil { sim.holdSpring = false }
    sim.armAccelLimit = ProcessInfo.processInfo.environment["ARM_ACCEL"].flatMap({ Double($0) }) ?? WorldSim.gentleArmAccel      // as the app
    contactFromEnv(sim)
    return (sim, info)
}

/// A flat open hand at a wrist position, along a direction: what Mapper reads.
private func scriptedHand(side: Int, wrist: V3, along: V3, pinch: Bool) -> HandInput {
    var j = [Double](repeating: 0, count: 27 * 7)
    let across = simd_normalize(simd_cross(along, V3(0, 1, 0))) * (side == 0 ? 1.0 : -1.0)
    func set(_ i: Int, _ p: V3) { j[7 * i] = p.x; j[7 * i + 1] = p.y; j[7 * i + 2] = p.z; j[7 * i + 6] = 1 }
    set(0, wrist)
    for k in 0..<4 { set(1 + k, wrist + along * (0.03 + (pinch ? 0.03 : 0.025) * Double(k)) + across * (pinch ? 0.01 : 0.04)) }
    let spread = [0.03, 0.01, -0.01, -0.03]
    for (f, first) in [5, 10, 15, 20].enumerated() {
        for k in 0..<5 {
            let dist: Double = k == 0 ? 0.03 : 0.08 + (pinch ? 0.01 : 0.03) * Double(k)
            set(first + k, wrist + along * dist + across * spread[f])
        }
    }
    if pinch { for k in 0..<3 { j[7 * 9 + k] = j[7 * 4 + k] } }       // index tip on the thumb tip
    set(25, wrist); set(26, wrist)
    return HandInput(pose: HandPose(joints: j), tracked: true)
}

/// The vertical slice, no headset: a world, a robot, a task from its world.json, a scripted person, a live score, a recording on disk.
///     g1sim-check world <assets> <world> <robot> [--task id] [--recordings dir] [--seconds s]
func worldCheck(assets: URL, world: String, robot: String, taskID: String?, recordings: URL?, seconds: Double, traceFrom: Double? = nil, assist: Bool = true) throws {
    let library = AssetLibrary(root: assets)
    let (sim, info) = try openWorld(library, world: world, robot: robot)
    let task = taskID.flatMap { id in info.tasks.first { $0.id == id } } ?? info.tasks.first
    // A task that solves itself, or starts solved, isn't one. Nobody touching it, its robot at its spawn, 6 s.
    // WORLD_SEED=n: the task's spawn jittered as reach's runs are (±1 cm, ±0.03 rad), for batches over seeds: one run is one chaotic draw (an IK constant
    // declared `static var` instead of `let`, same value, moved the G1's rubbish from 17 to 3 of 56). A seeded run skips this left-alone pass (run once
    // without), and a robot that falls left alone is still tried.
    let seed = ProcessInfo.processInfo.environment["WORLD_SEED"].flatMap { UInt64($0) }
    for t in info.tasks where seed == nil {
        let (idle, _) = try openWorld(library, world: world, robot: robot)
        let s = t.spawn.flatMap { n in info.spawns.first { $0.id == n } } ?? info.spawns[0]
        idle.stand(x: s.x, y: s.y, yaw: s.yaw)
        var a = TaskAttempt(task: t)
        let st = SimTaskState(idle)
        for _ in 0..<300 {
            idle.prepareIdleTick()
            for _ in 0..<idle.substeps { idle.substep() }
            idle.finishTick()
            a.step(state: st, fell: idle.fell, dt: Humanoid.stepDt)
        }
        let clearance = idle.walker.clear.at(V2(s.x, s.y))
        print(String(format: "  %@: left alone 6 s: %@, score %d, robot %@, %.2f m clear of anything at its spawn", t.id, "\(a.phase)", a.score, idle.fell ? "FELL" : "stands", clearance))
        if a.phase == .succeeded || a.score > 0 && !isCleared(t) { die("FAIL: \(t.id) solves itself") }
        if idle.fell { die("FAIL: the robot falls at \(t.id)'s spawn") }
    }
    print("\(info.name): \(info.rooms.count) rooms, \(info.spawns.count) spawns, \(info.tasks.count) tasks. \(sim.robot.def.name): \(sim.robot.def.balance). Grippable: \(sim.hands.names)")
    guard let task else { die("no task") }
    let spawn = task.spawn.flatMap { s in info.spawns.first { $0.id == s } } ?? info.spawns[0]
    var jitter = (0.0, 0.0, 0.0)
    if let seed {
        var z = seed &* 0x9E3779B97F4A7C15
        func next() -> Double {      // SplitMix64
            z = z &+ 0x9E3779B97F4A7C15
            var x = z
            x = (x ^ (x >> 30)) &* 0xBF58476D1CE4E5B9
            x = (x ^ (x >> 27)) &* 0x94D049BB133111EB
            return Double((x ^ (x >> 31)) >> 11) / Double(1 << 53)
        }
        jitter = ((next() * 2 - 1) * 0.01, (next() * 2 - 1) * 0.01, (next() * 2 - 1) * 0.03)
    }
    sim.stand(x: spawn.x + jitter.0, y: spawn.y + jitter.1, yaw: spawn.yaw + jitter.2)
    sim.settle()
    print(String(format: "task %@: %@, from %@ (%.2f, %.2f)", task.id, task.title, spawn.id, spawn.x, spawn.y))
    print("  the card says: \(task.progressWords(counted: 0, needed: TaskCheck.check(task.success, SimTaskState(sim)).needed))")
    let state = SimTaskState(sim)
    var attempt = TaskAttempt(task: task)
    var recorder: PlayRecorder?
    if let recordings {
        recorder = try PlayRecorder(in: recordings, world: info.id, task: task, taskJSON: library.rawTask(world: info.id, id: task.id), robot: robot, modelHash: library.modelHash(robot: robot, world: info.id), person: "scripted", source: 1, sim: sim)
    }
    // A person: walks up, turns to face it, reaches its near edge, pinches, carries it held in front of them, turns to face where it goes, lets go.
    var headYaw = 0.0, roomX = 0.0, roomZ = 0.0
    func headPose() -> [Double] { [roomX, 1.6, roomZ, 0, sin(headYaw / 2), 0, cos(headYaw / 2)] }
    /// Walks, in the room, towards a point in the world: following its person is how a robot gets closer.
    func stepTowards(_ p: V3, speed: Double = 0.25) {
        guard let f = sim.frame else { return }
        let room = AR2R.transpose * (f.origin + rotz(f.yaw) * p)
        let d = V2(room.x - roomX, room.z - roomZ)
        let n = simd_length(d)
        guard n > 0.01 else { return }
        roomX += d.x / n * speed * Humanoid.stepDt
        roomZ += d.y / n * speed * Humanoid.stepDt
    }
    /// Turns the head towards a point in the world, a little each tick. Turning the head is what turns a robot that's with its person.
    func face(_ p: V3) -> Double {
        guard let f = sim.frame else { return 0 }
        let room = AR2R.transpose * (f.origin + rotz(f.yaw) * p)
        let want = atan2(-(room.x - roomX), -(room.z - roomZ))
        let e = wrapAngle(want - headYaw)
        headYaw += min(max(e, -1.2 * Humanoid.stepDt), 1.2 * Humanoid.stepDt)
        return e
    }
    func inFront(_ forward: Double, _ across: Double, _ up: Double) -> V3 {
        V3(roomX - sin(headYaw) * forward + cos(headYaw) * across, up, roomZ - cos(headYaw) * forward - sin(headYaw) * across)
    }
    let none = HandInput(pose: nil, tracked: false)
    var controls = ControlState(copyArms: true, mode: .send, view: .inside)
    controls.assist = assist
    print(assist ? "assist on, as in the app" : "assist off")
    sim.prepareTick(head: headPose(), hands: [none, none], controls: controls)
    let target = task.needs.first ?? ""
    let goal = taskGoal(task)
    var ticks: [Double] = []
    var phaseNote = ""
    var t = 0.0
    var fellOnce = false
    var bodyAt = state.position(target)
    var wrist = inFront(0.22, 0.2, 1.3)
    var closed = false
    var stage = 0
    var stageAt = 0.0
    var heldEver = false
    var closestGap = Double.infinity, pinchGap = Double.infinity
    var grip = 1
    var descend = 0.0
    var restSet = false
    let endAt = seconds > 0 ? seconds : task.seconds
    func next(_ note: String) { stage += 1; stageAt = t; phaseNote = note }
    print(String(format: "at the start: base (%.2f, %.2f), the %@ at (%.2f, %.2f, %.2f), %@", sim.basePosition().x, sim.basePosition().y, target, bodyAt.x, bodyAt.y, bodyAt.z, "\(TaskCheck.check(task.success, state))"))
    while t < endAt && attempt.phase == .running {
        bodyAt = state.position(target)
        let base2 = V2(sim.basePosition().x, sim.basePosition().y)
        // the hand on the side it's on, as anyone would: until it's taken hold
        if stage <= 2 {
            let y = sim.robot.yaw(sim.d)
            grip = -sin(y) * (bodyAt.x - base2.x) + cos(y) * (bodyAt.y - base2.y) > 0 ? 0 : 1
        }
        let side: Double = grip == 1 ? 1 : -1, carryAcross = grip == 1 ? 0.1 : -0.1
        let r = PersonHands.rest(side), restWant = inFront(r.forward, r.across, r.up)
        if !restSet { restSet = true; if !PersonHands.ahead { wrist = restWant } }
        if !target.isEmpty, !sim.hands.isHeld(target) { closestGap = min(closestGap, sim.hands.gap(sim.d, side: grip, to: target)) }
        var want = restWant
        var pointing = simd_normalize(inFront(1, 0, 1.6) - V3(roomX, 1.6, roomZ) + V3(0, 0.1, 0))
        func roomOf(_ p: V3) -> V3 { sim.frame.map { AR2R.transpose * ($0.origin + rotz($0.yaw) * p) } ?? want }
        switch stage {
        case 0:
            if t > 0.5, simd_length(base2 - V2(bodyAt.x, bodyAt.y)) < 0.62 {
                // a chore's spawn is where it's done from: no need to walk anywhere
                print(String(format: "%5.1f s already within reach of the %@, %.2f m", t, target, simd_length(base2 - V2(bodyAt.x, bodyAt.y))))
                sim.placeHere(head: headPose())
                controls.mode = .follow
                stage = 2
                stageAt = t
                phaseNote = "turning to it"
            } else if t > 0.5 {
                let spot = standingSpot(sim, near: V2(bodyAt.x, bodyAt.y))
                print(String(format: "%5.1f s to the %@: stand at (%.2f, %.2f), %.2f m clear; route %@", t, target, spot.x, spot.y, sim.walker.clear.at(spot), sim.send(to: spot) ? "found" : "REFUSED"))
                next("walking to it")
            }
        case 1:
            if sim.arrived || t - stageAt > 30 {
                print(String(format: "%5.1f s there: (%.2f, %.2f), %.2f m from the %@", t, base2.x, base2.y, simd_length(base2 - V2(bodyAt.x, bodyAt.y)), target))
                sim.placeHere(head: headPose())
                controls.mode = .follow
                next("turning to it")
            }
        case 2:
            let e = face(bodyAt)
            if abs(e) < 0.05 && abs(wrapAngle(sim.robot.yaw(sim.d) - atan2(bodyAt.y - base2.y, bodyAt.x - base2.x))) < 0.3 || t - stageAt > 6 { next("reaching") }
        case 3:
            _ = face(bodyAt)
            // over its near edge: the pinch closes about 16 cm past the wrist
            let toRobot = unitOf(base2 - V2(bodyAt.x, bodyAt.y))
            let half = sim.hands.reach(of: target, along: toRobot)
            // from above, or the forearm pushes it across the bed before the hand gets there; then down until the pinch would close on it, as a person's eyes would have them do
            if t - stageAt > 2 { descend = min(descend + 0.0015, 0.26) }
            // still out of reach once there: a step closer, as far as the furniture lets it
            if sim.wristError(grip) > 0.12, t - stageAt > 2.5 { stepTowards(bodyAt, speed: 0.15) }
            let edge = bodyAt + V3(toRobot.x, toRobot.y, 0) * (half + 0.04) + V3(0, 0, 0.28 - descend)
            want = roomOf(edge)
            let fwd = roomOf(bodyAt) - want
            pointing = simd_normalize(fwd + V3(0, -0.05, 0))
            if sim.hands.gap(sim.d, side: grip, to: target) < 0.085 || t - stageAt > 14 {
                closed = true
                next("pinching")
            }
        case 4:
            _ = face(bodyAt)
            let toRobot = unitOf(base2 - V2(bodyAt.x, bodyAt.y))
            let half = sim.hands.reach(of: target, along: toRobot)
            want = roomOf(bodyAt + V3(toRobot.x, toRobot.y, 0) * (half + 0.04) + V3(0, 0, 0.28 - descend))
            if t - stageAt > 0.5 {
                heldEver = sim.hands.isHeld(target)
                pinchGap = sim.hands.gap(sim.d, side: grip, to: target)
                print(String(format: "%5.1f s pinch: hand %d holds %@, wrist %.1f cm from where it was asked, site %.0f cm from the %@", t, grip, sim.hands.heldName(grip) ?? "nothing", sim.wristError(grip) * 100, sim.hands.gap(sim.d, side: grip, to: target) * 100, target))
                if !heldEver { closed = false }
                next("lifting")
            }
        case 5:
            want = inFront(0.33, carryAcross, 1.25)
            if t - stageAt > 1.5 {
                let spot = standingSpot(sim, near: nearestInRegion(task, to: base2))
                controls.mode = .send
                print(String(format: "%5.1f s to the goal: stand at (%.2f, %.2f); route %@", t, spot.x, spot.y, sim.send(to: spot) ? "found" : "REFUSED"))
                next("carrying")
            }
        case 6:
            want = inFront(0.33, carryAcross, 1.25)
            if sim.arrived || t - stageAt > 30 {
                print(String(format: "%5.1f s at the goal: (%.2f, %.2f), goal (%.2f, %.2f); still holding %@, it's at (%.2f, %.2f, %.2f)", t, base2.x, base2.y, goal.x, goal.y, sim.hands.heldName(grip) ?? "nothing", bodyAt.x, bodyAt.y, bodyAt.z))
                sim.placeHere(head: headPose())
                controls.mode = .follow
                next("turning to the goal")
            }
        case 7:
            want = inFront(0.33, carryAcross, 1.25)
            let e = face(goal)
            if abs(e) < 0.05 && abs(wrapAngle(sim.robot.yaw(sim.d) - atan2(goal.y - base2.y, goal.x - base2.x))) < 0.3 || t - stageAt > 6 { next("over the goal") }
        case 8:
            _ = face(goal)
            // over the nearest of where it may go, as far as an arm reaches: a person doesn't need the middle of the bed
            if isCleared(task), let r = regionOf(task) {
                // Wiping: lanes across the region, each dragged towards the person and off its near edge, the thing in the hand kept on the surface by eye.
                let c = V2(r.center[0], r.center[1])
                let toMe = unitOf(base2 - c), across = V2(-toMe.y, toMe.x)
                let along = abs(toMe.x) * r.half[0] + abs(toMe.y) * r.half[1], wide = abs(across.x) * r.half[0] + abs(across.y) * r.half[1]
                let lanes = max(1, Int(2 * wide / 0.07))
                let run = (t - stageAt) / 2.5
                let lane = Int(run) % lanes
                let phase = run - run.rounded(.down)
                let off = -wide + (Double(lane) + 0.5) * 2 * wide / Double(lanes)
                func inReach(_ p: V2) -> V2 {
                    let v = p - base2, n = simd_length(v)
                    return n > 0.55 ? base2 + v / n * 0.55 : p
                }
                let from = inReach(c - toMe * along + across * off), to = inReach(c + toMe * (along + 0.1) + across * off)
                let drag = max(0, min(1, (phase - 0.3) / 0.6))
                let at = from + (to - from) * drag
                let onSurface = phase > 0.2 && phase < 0.92
                let top = r.center[2] + r.half[2]
                let held = bodyAt
                let wristNow = sim.wristWorld(grip)
                let lift = onSurface ? 0.0 : 0.08
                let aim = V3(at.x, at.y, top + 0.035 + lift)
                want = roomOf(aim + (wristNow - held))
                pointing = simd_normalize(roomOf(V3(at.x, at.y, top)) - roomOf(V3(base2.x, base2.y, top)) + V3(0, -0.3, 0))
                if simd_length(c - base2) > 0.5, t - stageAt > 2 { stepTowards(V3(c.x, c.y, 0), speed: 0.1) }
                break
            }
            let g = nearestInRegion(task, to: base2, inset: 0.12)
            let dir = unitOf(g - base2)
            let reach = min(simd_length(g - base2), 0.5)
            let over = V3(base2.x, base2.y, max(goal.z + 0.3, sim.robot.def.geometry.shoulderZ - 0.1)) + V3(dir.x, dir.y, 0) * reach
            want = roomOf(over)
            let inRegionXY = simd_length(g - V2(bodyAt.x, bodyAt.y)) < 0.03
            if !inRegionXY, t - stageAt > 2, simd_length(g - base2) > 0.45 { stepTowards(V3(g.x, g.y, 0), speed: 0.15) }
            if inRegionXY && t - stageAt > 1.5 || t - stageAt > 12 {
                closed = false
                next("letting go")
            }
        default:
            want = restWant
        }
        let restPoint = PersonHands.restPointing(forward: inFront(1, 0, 0) - V3(roomX, 0, roomZ))
        if want == restWant, !PersonHands.ahead { pointing = restPoint }
        wrist += simd_clamp(PersonHands.raise(from: wrist, to: want) - wrist, V3(repeating: -0.012), V3(repeating: 0.012))
        let i = PersonHands.idle(-side)
        let idle = scriptedHand(side: 1 - grip, wrist: inFront(i.forward, i.across, i.up), along: PersonHands.ahead ? pointing : restPoint, pinch: false), working = scriptedHand(side: grip, wrist: wrist, along: pointing, pinch: closed)
        let hands = grip == 1 ? [idle, working] : [working, idle]
        let start = Date()
        let head = headPose()
        recorder?.add(t: t, sim: sim, head: head, hands: hands)
        sim.prepareTick(head: head, hands: hands, controls: controls)
        for _ in 0..<sim.substeps { sim.substep() }
        sim.finishTick()
        ticks.append(Date().timeIntervalSince(start) * 1000)
        attempt.step(state: state, fell: sim.fell, dt: Humanoid.stepDt)
        if sim.fell, !fellOnce { fellOnce = true; attempt.noteFall(); print(String(format: "%5.1f s FELL, tilt %.0f, %@", t, sim.tilt(), sim.contactPairs().joined(separator: ", "))) }
        t += Humanoid.stepDt
        if let from = traceFrom, t >= from, Int(t * 50) % 5 == 0 {
            let b = sim.basePosition()
            let contacts = sim.contactPairs().filter { !$0.hasPrefix("crumb") && !$0.hasPrefix("dirt") && !$0.contains("sponge") }
            let x = sim.d.pointee.xfrc_applied! + 6 * sim.robot.pelvis
            print(String(format: "  %5.2f tilt %5.1f base (%.2f %.2f %.2f) yaw %5.2f cmd (%.2f %.2f %.2f) %@ err %.0f/%.0f xfrc (%.0f %.0f %.0f) arm0 %.2f  ", t, sim.tilt(), b.x, b.y, b.z, sim.robot.yaw(sim.d), sim.robot.cmd.x, sim.robot.cmd.y, sim.robot.cmd.z, sim.robot.walkingPolicy ? "walk" : "bal ", sim.wristError(0) * 100, sim.wristError(grip) * 100, x[0], x[1], x[5], sim.armQ[1][0]) + contacts.joined(separator: ", "))
        }
        if Int(t * 50) % 500 == 0 {
            print(String(format: "%5.1f s %@: score %d, %d of %d, tilt %.0f, %@ at (%.2f, %.2f, %.2f)", t, phaseNote, attempt.score, attempt.count.counted, attempt.count.needed, sim.tilt(), target, bodyAt.x, bodyAt.y, bodyAt.z))
        }
        if sim.fell { break }
    }
    recorder?.finish(success: attempt.phase == .succeeded, seconds: attempt.elapsed, score: attempt.score, falls: attempt.falls, assistSeconds: sim.assistSeconds, outcome: "\(attempt.phase)", count: attempt.count)
    ticks.sort()
    let mean = ticks.reduce(0, +) / Double(max(ticks.count, 1))
    let missed = regionOf(task).map { r -> Double in
        let p = state.position(target)
        let c = simd_max(simd_abs(p - V3(r.center[0], r.center[1], r.center[2])) - V3(r.half[0], r.half[1], r.half[2]), .zero)
        return simd_length(c)
    } ?? 0
    print(String(format: "RESULT %@ / %@ / %@: phase %@, score %d, %.1f s, held it %@, fell %@. Tick mean %.2f ms, p99 %.2f, max %.2f of 20", info.id, robot, task.id, "\(attempt.phase)", attempt.score, attempt.elapsed, heldEver ? "yes" : "no", fellOnce ? "yes" : "no", mean, ticks[Int(Double(ticks.count) * 0.99)], ticks.last ?? 0))
    print(String(format: "DETAIL %@ %@ %@ closest_gap_cm %.1f pinch_gap_cm %.1f end_outside_region_cm %.1f counted %d/%d assist_s %.1f of %.1f slips %d lost %d caught %d missed %@", info.id, robot, task.id, closestGap * 100, pinchGap * 100, missed * 100, attempt.count.counted, attempt.count.needed, sim.assistSeconds, t, sim.hands.slips, sim.hands.lost, sim.hands.caught, sim.hands.missed.map { String(format: "%.0fcm", $0.gap * 100) }.joined(separator: ",")))
    if let f = recorder?.folder { print("recorded in \(f.path)") }
}

/// RoomSession's frame on the Mac: WorldGate, with the real simulation thread, a walking person and a room made up to order. Does the world come up, and does it ever move in view?
///     g1sim-check gate <assets> <world> <robot>
func gateCheck(assets: URL, world: String, robot: String) throws {
    let library = AssetLibrary(root: assets)
    var failures = [String]()
    func expect(_ ok: Bool, _ what: String) { print((ok ? "ok    " : "FAIL  ") + what); if !ok { failures.append(what) } }
    func floorHits(_ half: Float) -> [CellHit] {
        var hits = [CellHit]()
        var x = -half
        while x < half {
            var z = -half
            while z < half {
                if let i = ObstacleGrid.index(x: x, z: z), let b = ObstacleGrid.bit(y: 0.02) { hits.append(CellHit(index: Int32(i), mask: b)) }
                z += ObstacleGrid.cell
            }
            x += ObstacleGrid.cell
        }
        return hits
    }
    func wall(atX wx: Float) -> [CellHit] {
        var hits = [CellHit]()
        var z: Float = -3
        while z < 3 {
            for y in stride(from: Float(0.3), to: 2, by: 0.2) { if let i = ObstacleGrid.index(x: wx, z: z), let b = ObstacleGrid.bit(y: y) { hits.append(CellHit(index: Int32(i), mask: b)) } }
            z += ObstacleGrid.cell
        }
        return hits
    }
    var clear = ObstacleGrid()
    clear.add(floorHits(3))
    let floors = [FloorEstimate.Plane(y: 0, area: 20)]

    final class Person: @unchecked Sendable {
        let lock = NSLock()
        var head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
        func set(x: Double, z: Double, yaw: Double) {
            lock.lock(); head = [x, 1.6, z, 0, sin(yaw / 2), 0, cos(yaw / 2)]; lock.unlock()
        }
        var now: [Double] { lock.lock(); defer { lock.unlock() }; return head }
    }
    /// Frames at 90 Hz, real time, as RoomSession does them. Returns what was seen.
    func run(_ loop: SimLoop, _ person: Person, _ gate: inout WorldGate, grid: ObstacleGrid, watch: Bool, wants: Bool = false, seconds: Double, moved: inout Int, tooBright: inout Int, walk: ((Double) -> Void)? = nil) -> (opacity: Float, reason: RoomReason, peak: Float) {
        let start = Date()
        var last: (out: SafetyOutput, multiplier: Float, opacity: Float, moveNow: Bool)?
        var peak: Float = 0
        var shownOpacity: Float = 0
        while Date().timeIntervalSince(start) < seconds {
            let t = Date().timeIntervalSince(start), now = ProcessInfo.processInfo.systemUptime
            walk?(t)
            let h = person.now
            let forward = simd_quatd(ix: h[3], iy: h[4], iz: h[5], r: h[6]).act(V3(0, 0, -1))
            let r = RoomReading(head: SIMD3(Float(h[0]), Float(h[1]), Float(h[2])), forward: SIMD3(Float(forward.x), Float(forward.y), Float(forward.z)), tracked: true, running: true, denied: false, failed: false, grid: grid, floors: floors)
            let f = gate.step(r, wantsRoom: wants, watchRoom: watch, now: now)
            last = f
            let (frame, version) = loop.currentFrame
            if gate.mayApply(version: version, now: now), frame != nil, version != gate.appliedVersion {
                if gate.appliedVersion >= 0 {
                    moved += 1
                    if shownOpacity > 0.35 { tooBright += 1 }
                }
                gate.applied(version: version)
            }
            shownOpacity = f.opacity
            peak = max(peak, f.opacity)
            Thread.sleep(forTimeInterval: 1.0 / 90)
        }
        return (last?.opacity ?? -1, last?.out.reason ?? .none, peak)
    }

    let (sim, info) = try openWorld(library, world: world, robot: robot)
    let loop = SimLoop(mirror: sim)
    loop.worldID = world; loop.robotID = robot
    loop.taskJSON = { library.rawTask(world: world, id: $0) }
    let person = Person()
    let none = HandInput(pose: nil, tracked: false)
    loop.input = { TickInput(head: person.now, hands: [none, none]) }
    loop.controls.change { $0.copyArms = true; $0.mode = .follow; $0.view = .inside; $0.assist = true }
    loop.start()
    var gate = WorldGate()
    var moved = 0, bright = 0
    let walkAbout: (Double) -> Void = { t in person.set(x: 0.5 * sin(t * 0.8), z: 0.5 * cos(t * 0.8) - 0.5, yaw: t * 0.8) }

    // The look around first: three directions, in a room the headset has seen.
    var a = run(loop, person, &gate, grid: clear, watch: true, seconds: 3, moved: &moved, tooBright: &bright, walk: { t in person.set(x: 0, z: 0, yaw: t * 2.2) })
    print(String(format: "      after the look around: opacity %.2f, %@", a.opacity, "\(a.reason)"))
    a = run(loop, person, &gate, grid: clear, watch: true, seconds: 3, moved: &moved, tooBright: &bright, walk: walkAbout)
    expect(a.opacity > 0.99, String(format: "a clear room, walking: the world shows, opacity %.2f, reason %@", a.opacity, "\(a.reason)"))
    expect(gate.appliedVersion >= 0, "and the room's frame is applied")

    for (name, act): (String, () -> Void) in [
        ("a Reset", { loop.requestReset() }),
        ("a task", { if let t = info.tasks.first { loop.controls.change { $0.startTask = t.id } } }),
        ("a view change", { loop.controls.change { $0.view = .behind } }),
        ("back to inside", { loop.controls.change { $0.view = .inside } }),
    ] {
        let before = moved
        act()
        let r = run(loop, person, &gate, grid: clear, watch: true, seconds: 2.5, moved: &moved, tooBright: &bright, walk: walkAbout)
        expect(moved > before && r.opacity > 0.99, String(format: "%@: the world moved under a fade (%d), and came back, opacity %.2f", name, moved - before, r.opacity))
    }
    // A fall, inside: the world must stay where it is while the body goes down, and move (standing up again elsewhere) only under the fade.
    do {
        let before = moved, falls = loop.currentStats.falls
        // shoved where the room is: the clearest way from the robot (a wall leans it, it doesn't fell it)
        let b = sim.basePosition()
        let way = (0..<16).map { Double($0) * .pi / 8 }.max { a, c in sim.walker.clear.at(V2(b.x + cos(a) * 0.6, b.y + sin(a) * 0.6)) < sim.walker.clear.at(V2(b.x + cos(c) * 0.6, b.y + sin(c) * 0.6)) }!
        loop.controls.change { $0.assist = false; $0.shoveWith = V3(900 * cos(way), 900 * sin(way), 0) }
        let r = run(loop, person, &gate, grid: clear, watch: true, seconds: 6, moved: &moved, tooBright: &bright, walk: { _ in })
        expect(loop.currentStats.falls > falls, "a 900 N shove inside: it fell (\(loop.currentStats.falls - falls))")
        expect(moved > before && r.opacity > 0.99, String(format: "after the fall the world moved only under a fade (%d), and came back, opacity %.2f", moved - before, r.opacity))
        loop.controls.change { $0.assist = true }
    }
    expect(bright == 0, "the world never moved while it was showing: \(bright) in \(moved) moves")

    // What a real room can do to it.
    var near = clear
    near.add(wall(atX: 0.3))
    person.set(x: 0, z: 0, yaw: 0)
    let hold = run(loop, person, &gate, grid: near, watch: true, seconds: 1.5, moved: &moved, tooBright: &bright)
    expect(hold.opacity < 0.01 && hold.reason == .nearSomething, String(format: "something real 30 cm away: nothing shows, and it says why: opacity %.2f, %@", hold.opacity, "\(hold.reason)"))
    let off = run(loop, person, &gate, grid: near, watch: false, seconds: 2, moved: &moved, tooBright: &bright)
    expect(off.opacity > 0.99, String(format: "Fade near real objects off: it shows anyway, opacity %.2f", off.opacity))

    var fresh = WorldGate()
    var unseen = ObstacleGrid()
    unseen.add(floorHits(0.3))
    let scan = run(loop, person, &fresh, grid: unseen, watch: true, seconds: 2, moved: &moved, tooBright: &bright)
    expect(scan.peak < 0.01 && scan.reason == .scanning, String(format: "a headset that hasn't seen the room: nothing, and it asks for a look around: %@", "\(scan.reason)"))
    loop.stop()
    if !failures.isEmpty { die("FAILED: \(failures.joined(separator: "; "))") }
    print("gate: PASS")
}

/// A hotel room as ARKit would report it, through Robot World's frame logic (WorldGate) and G1 House's robot mode (RoomGuard, its floor locked at the first head), side by side.
/// What a person standing and walking there sees: opacity and why, second by second, and how much of the room's free floor lets a world show at all.
///     g1sim-check hotel <assets> <world> <robot>
/// G1SimApp's AppModel.smallRoomFade (the app file isn't built on the Mac): keep the two the same.
let AppModel_smallRoomFade: (start: Float, clear: Float) = (0.45, 0.25)

func hotelCheck(assets: URL, world: String, robot: String) throws {
    // ARKit's axes: x right, y up, z back. The person starts at the origin facing -z. Boxes: x0 x1, z0 z1, top.
    let walls: [(Float, Float, Float, Float, Float)] = [(-1.7, -1.6, -2.6, 2.0, 2.5), (1.9, 2.0, -2.6, 2.0, 2.5), (-1.7, 2.0, -2.6, -2.5, 2.5), (-1.7, 2.0, 1.9, 2.0, 2.5)]
    let furniture: [(String, Float, Float, Float, Float, Float)] = [
        ("bed", 0.3, 1.9, -1.4, 0.7, 0.55), ("desk", -1.6, -1.05, -2.5, -1.2, 0.75), ("chair", -1.0, -0.6, -1.9, -1.5, 0.9), ("wardrobe", -1.6, -1.0, 0.9, 1.9, 2.1),
        ("suitcase", 0.3, 0.8, 1.1, 1.5, 0.7), ("nightstand", 0.3, 0.75, -2.5, -1.9, 0.6)]
    var grid = ObstacleGrid()
    func box(_ x0: Float, _ x1: Float, _ z0: Float, _ z1: Float, _ top: Float, floorOnly: Bool = false) {
        var hits = [CellHit]()
        var x = x0
        while x <= x1 {
            var z = z0
            while z <= z1 {
                var mask: UInt64 = 0
                if floorOnly { mask = ObstacleGrid.bit(y: 0.01) ?? 0 } else { for y in stride(from: Float(0.01), through: top, by: 0.05) { mask |= ObstacleGrid.bit(y: y) ?? 0 } }
                if let i = ObstacleGrid.index(x: x, z: z) { hits.append(CellHit(index: Int32(i), mask: mask)) }
                z += ObstacleGrid.cell / 2
            }
            x += ObstacleGrid.cell / 2
        }
        grid.add(hits)
    }
    box(-1.6, 1.9, -2.5, 1.9, 0, floorOnly: true)
    for w in walls { box(w.0, w.1, w.2, w.3, w.4) }
    for f in furniture { box(f.1, f.2, f.3, f.4, f.5) }
    let planes = [FloorEstimate.Plane(y: 0, area: 9), FloorEstimate.Plane(y: 0.55, area: 3.2), FloorEstimate.Plane(y: 0.75, area: 0.7)]
    let low = BodyBand.low(floorY: 0), high = BodyBand.high(head: 1.65)
    let config = SafetyConfig()

    // Where it can show at all, standing still: the free floor by clearance, at the shared rule and at Robot World's small-room one.
    for (name, start, clear) in [("as shipped", config.fadeStart, config.clearAt), ("small room", AppModel_smallRoomFade.start, AppModel_smallRoomFade.clear)] {
        var free = 0, full = 0, some = 0
        var x: Float = -1.55
        while x < 1.85 {
            var z: Float = -2.45
            while z < 1.85 {
                let p = SIMD2(x, z)
                let inside = furniture.allSatisfy { !(x >= $0.1 && x <= $0.2 && z >= $0.3 && z <= $0.4) }
                if inside {
                    free += 1
                    let o = SafetyController.ramp(grid.clearance(at: p, low: low, high: high), start: start, clear: clear)
                    if o >= 0.99 { full += 1 } else if o > 0.01 { some += 1 }
                }
                z += 0.05
            }
            x += 0.05
        }
        print(String(format: "%@: free floor %.1f m²: the world shows fully on %.0f%%, partly on %.0f%%, not at all on %.0f%% (fade from %.2f m, gone at %.2f m)",
                     name, Float(free) * 0.0025, 100 * Float(full) / Float(free), 100 * Float(some) / Float(free), 100 * Float(free - full - some) / Float(free), start, clear))
    }

    // A person: looks around where they stand, then walks the room's free strip and back.
    let path: [(Double, SIMD2<Float>, Float)] = [(0, SIMD2(-0.3, -0.4), 0), (6, SIMD2(-0.3, -0.4), 6.3), (9, SIMD2(-0.3, 0.6), 0), (12, SIMD2(-0.3, -0.9), 0), (15, SIMD2(1.1, -2.0), 0.8), (18, SIMD2(-0.3, -0.4), 0)]
    func at(_ t: Double) -> (SIMD2<Float>, Float) {
        for k in 1..<path.count where t <= path[k].0 {
            let a = path[k - 1], b = path[k]
            let u = Float((t - a.0) / (b.0 - a.0))
            return (a.1 + (b.1 - a.1) * u, a.2 + (b.2 - a.2) * u)
        }
        return (path.last!.1, path.last!.2)
    }
    var gate = WorldGate()
    var house = RoomGuard()
    var shown = 0, houseShown = 0, frames = 0
    var reasons = [String: Int]()
    var t = 0.0
    let dt = 1.0 / 90
    var lastPrint = -1.0
    while t < 20 {
        let (p, yaw) = at(t)
        let head = SIMD3(p.x, 1.65, p.y), forward = SIMD3(-sin(yaw), 0, -cos(yaw))
        let r = RoomReading(head: head, forward: forward, tracked: true, running: true, denied: false, failed: false, grid: grid, floors: planes)
        let f = gate.step(r, wantsRoom: false, watchRoom: true, now: 1000 + t)
        let h = house.step(r, wantsRoom: false, watchRoom: true, now: 1000 + t)
        house.lockFloor()
        frames += 1
        if f.opacity > 0.9 { shown += 1 }
        if h.opacity > 0.9 { houseShown += 1 }
        reasons["\(f.out.reason)", default: 0] += 1
        if t - lastPrint >= 1 {
            lastPrint = t
            print(String(format: "  %4.1f s at (%5.2f, %5.2f): Robot World %.2f %-13@ G1 House %.2f %-13@ floor %.2f/%.2f  %@", t, p.x, p.y, f.opacity, "\(f.out.reason)" as NSString, h.opacity, "\(h.reason)" as NSString, gate.roomGuard.floorY, house.floorY, gate.roomGuard.nearestWords(r) ?? ""))
        }
        t += dt
    }
    print(String(format: "shown (opacity > 0.9): Robot World %.0f%% of the time, G1 House's robot mode %.0f%%. Reasons in Robot World: %@", 100 * Double(shown) / Double(frames), 100 * Double(houseShown) / Double(frames), reasons.sorted { $0.value > $1.value }.map { "\($0.key) \(100 * $0.value / frames)%" }.joined(separator: ", ")))
}

/// Nobody's touched anything: does a robot stood at a task's spawn leave the task's things where they were? The robot, its arms and its settling are all it takes to knock them off.
///     g1sim-check spawns <assets> [world...] [--robot id]     a person there, hands out of sight, as the app starts
func spawnsCheck(assets: URL, only: [String], robots: [String]) throws {
    let library = AssetLibrary(root: assets)
    var bad = 0, total = 0
    for info in library.worlds where only.isEmpty || only.contains(info.id) {
        for robot in robots where library.model(robot: robot, world: info.id) != nil {
            for task in info.tasks {
                let (sim, _) = try openWorld(library, world: info.id, robot: robot)
                let bodies = task.needs + info.movables.filter { !task.needs.contains($0) } + (info.loose ?? [])
                let state = SimTaskState(sim)
                mj_forward(sim.m, sim.d)
                let before = bodies.map { state.position($0) }
                let s = task.spawn.flatMap { n in info.spawns.first { $0.id == n } } ?? info.spawns[0]
                sim.stand(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { info.floors[$0].z } ?? 0)
                sim.settle()
                var a = TaskAttempt(task: task)
                var c = ControlState(copyArms: true, mode: .follow, view: .inside)
                c.assist = true
                let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
                let none = HandInput(pose: nil, tracked: false)
                var tilt = 0.0
                for _ in 0..<150 {
                    sim.prepareTick(head: head, hands: [none, none], controls: c)
                    for _ in 0..<sim.substeps { sim.substep() }
                    sim.finishTick()
                    a.step(state: state, fell: sim.fell, dt: Humanoid.stepDt)
                    tilt = max(tilt, sim.tilt())
                }
                var moved: [String] = []
                for (n, b) in bodies.enumerated() {
                    let d = simd_length(state.position(b) - before[n])
                    if d > 0.03 { moved.append(String(format: "%@ %.0f cm", b, d * 100)) }
                }
                let needsMoved = moved.filter { m in task.needs.contains { m.hasPrefix($0 + " ") } }
                let broken = !needsMoved.isEmpty || sim.fell || a.phase == .succeeded
                total += 1
                if broken { bad += 1 }
                print(String(format: "%@ %-13@ %-6@ %-18@ tilt %2.0f, score %3d, wrist off %2.0f/%2.0f cm%@%@", broken ? "BAD" : "ok ", info.id as NSString, robot as NSString, task.id as NSString, tilt, a.score, sim.wristError(0) * 100, sim.wristError(1) * 100, sim.fell ? ", FELL" : "", moved.isEmpty ? "" : ", moved: " + moved.prefix(6).joined(separator: ", ")))
            }
        }
    }
    print("spawns: \(bad) of \(total) bad")
}

/// Where a person would stand to reach this: the nearest spot with room for a body, that a route actually gets to: the nearest by air may be through a wall.
/// Every world with every robot: does it stand at every spawn, what does a tick cost there, and how far does it get walking a route. What the menu can honestly offer.
func worldsCheck(assets: URL, only: [String]) throws {
    let library = AssetLibrary(root: assets)
    let none = HandInput(pose: nil, tracked: false)
    let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
    print("world            robot  spawns stood  tick mean  p99    walked route(s)                 falls  tasks not self-solving")
    for info in library.worlds where only.isEmpty || only.contains(info.id) {
        for def in library.robots where library.model(robot: def.id, world: info.id) != nil {
            var standing = 0, falls = 0
            var ticks: [Double] = []
            var routeNote = ""
            let (sim, _) = try openWorld(library, world: info.id, robot: def.id)
            let c = ControlState(copyArms: true, mode: .stay, view: .behind)
            for s in info.spawns {
                sim.stand(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { info.floors[$0].z } ?? 0)
                sim.settle(seconds: 0.5)
                var ok = true
                for _ in 0..<100 {
                    let t0 = Date()
                    sim.prepareTick(head: head, hands: [none, none], controls: c)
                    for _ in 0..<sim.substeps { sim.substep() }
                    sim.finishTick()
                    ticks.append(Date().timeIntervalSince(t0) * 1000)
                    if sim.fell { ok = false; break }
                }
                if ok { standing += 1 } else { falls += 1 }
            }
            // from the first spawn to the furthest other one, through the doors, by itself
            if let a = info.spawns.first, let b = info.spawns.dropFirst().max(by: { simd_length(V2($0.x - a.x, $0.y - a.y)) < simd_length(V2($1.x - a.x, $1.y - a.y)) }) {
                sim.stand(x: a.x, y: a.y, yaw: a.yaw, floor: 0)
                sim.settle(seconds: 0.5)
                let ctl = ControlState(copyArms: false, mode: .send, view: .behind)
                sim.prepareTick(head: head, hands: [none, none], controls: ctl)
                if sim.send(to: V2(b.x, b.y)) {
                    var t = 0.0
                    while t < 50 && !sim.arrived && !sim.fell {
                        sim.prepareTick(head: head, hands: [none, none], controls: ctl)
                        for _ in 0..<sim.substeps { sim.substep() }
                        sim.finishTick()
                        t += Humanoid.stepDt
                    }
                    let e = sim.basePosition()
                    routeNote = sim.fell ? String(format: "FELL at %.0f s", t) : String(format: "%.1f m in %.0f s, %.2f off", simd_length(V2(b.x - a.x, b.y - a.y)), t, simd_length(V2(e.x - b.x, e.y - b.y)))
                    if sim.fell { falls += 1 }
                } else {
                    routeNote = "no route"
                }
            }
            var clean = 0
            for t in info.tasks {
                if case .succeeded = solveItself(library, info, def.id, t) {} else { clean += 1 }
            }
            ticks.sort()
            print(String(format: "%-16@ %-6@ %3d/%-3d  %6.2f ms %6.2f  %-30@ %3d    %d/%d", info.id as NSString, def.id as NSString, standing, info.spawns.count, ticks.reduce(0, +) / Double(max(ticks.count, 1)), ticks.isEmpty ? 0 : ticks[Int(Double(ticks.count) * 0.99)], routeNote as NSString, falls, clean, info.tasks.count))
        }
    }
}

private func solveItself(_ library: AssetLibrary, _ info: WorldInfo, _ robot: String, _ t: WorldTask) -> TaskAttempt.Phase {
    guard let (idle, _) = try? openWorld(library, world: info.id, robot: robot) else { return .abandoned }
    let s = t.spawn.flatMap { n in info.spawns.first { $0.id == n } } ?? info.spawns[0]
    idle.stand(x: s.x, y: s.y, yaw: s.yaw)
    var a = TaskAttempt(task: t)
    let st = SimTaskState(idle)
    for _ in 0..<150 {
        idle.prepareIdleTick()
        for _ in 0..<idle.substeps { idle.substep() }
        idle.finishTick()
        a.step(state: st, fell: idle.fell, dt: Humanoid.stepDt)
    }
    return a.phase
}

private func standingSpot(_ sim: WorldSim, near p: V2) -> V2 {
    let from = V2(sim.basePosition().x, sim.basePosition().y)
    for r in stride(from: 0.45, through: 1.4, by: 0.05) {
        var candidates: [V2] = []
        for k in 0..<32 {
            let a = Double(k) * .pi / 16
            let q = p + V2(cos(a), sin(a)) * r
            if sim.walker.clear.at(q) >= HouseWalker.routeLineM - 0.02 { candidates.append(q) }
        }
        candidates.sort { simd_length($0 - from) < simd_length($1 - from) }
        for q in candidates where sim.walker.clear.route(from: from, to: q) != nil { return q }
    }
    return p
}

private func regionOf(_ t: WorldTask) -> TaskRegion? {
    func region(_ s: TaskSuccess) -> TaskRegion? {
        switch s {
        case .leaf(_, _, let r, _): return r
        case .all(let parts): return parts.first.flatMap(region)
        }
    }
    return region(t.success)
}

/// "cleared" counts what's already outside its region, so some score at the start is normal there.
private func isCleared(_ t: WorldTask) -> Bool {
    if case .leaf(let type, _, _, _) = t.success { return type == "cleared" }
    return false
}

private func unitOf(_ v: V2) -> V2 {
    let n = simd_length(v)
    return n > 1e-6 ? v / n : V2(1, 0)
}

/// The point of the task's region nearest a place, on the floor plan.
private func nearestInRegion(_ t: WorldTask, to p: V2, inset: Double = 0) -> V2 {
    func region(_ s: TaskSuccess) -> TaskRegion? {
        switch s {
        case .leaf(_, _, let r, _): return r
        case .all(let parts): return parts.first.flatMap(region)
        }
    }
    guard let r = region(t.success) else { return p }
    let hx = max(r.half[0] * 0.8 - inset, 0), hy = max(r.half[1] * 0.8 - inset, 0)
    return V2(min(max(p.x, r.center[0] - hx), r.center[0] + hx), min(max(p.y, r.center[1] - hy), r.center[1] + hy))
}

/// Where the task wants things: its region's centre.
private func taskGoal(_ t: WorldTask) -> V3 {
    func center(_ s: TaskSuccess) -> V3? {
        switch s {
        case .leaf(_, _, let r, _): return V3(r.center[0], r.center[1], r.center[2])
        case .all(let parts): return parts.first.flatMap(center)
        }
    }
    return center(t.success) ?? .zero
}

/// The app's real-time thread with a whole session driven through its controls, as the panel would: a world, a task started from the menu, a pinch, a teleport, a reset, the recording. Everything SimLoop does that the scripted checks above do by hand.
func sessionCheck(assets: URL, world: String, robot: String, recordings: URL) throws {
    let library = AssetLibrary(root: assets)
    let (sim, info) = try openWorld(library, world: world, robot: robot)
    let loop = SimLoop(mirror: sim)
    loop.worldID = world
    loop.robotID = robot
    loop.modelHash = library.modelHash(robot: robot, world: world)
    loop.person = "scripted"
    loop.recordTo = recordings
    loop.recordingsTo = recordings
    loop.taskJSON = { id in library.rawTask(world: world, id: id) }
    loop.pacingTrialSeconds = 1.5
    final class Person: @unchecked Sendable {
        let lock = NSLock()
        var head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
        var wrist = V3(0.2, 1.2, -0.25)
        var pinch = false
        func input() -> TickInput {
            lock.lock(); defer { lock.unlock() }
            let along = simd_normalize(V3(0, 0.1, -1))
            return TickInput(head: head, hands: [hand(side: 0, wrist: V3(-0.2, 1.2, -0.2), along: along), hand(side: 1, wrist: wrist, along: along, pinch: pinch)])
        }
    }
    let person = Person()
    loop.input = { person.input() }
    loop.controls.change { $0.copyArms = true; $0.mode = .follow; $0.view = .inside; $0.assist = true; $0.touch = true }
    loop.start()
    var failures = [String]()
    func wait(_ s: Double) { Thread.sleep(forTimeInterval: s) }
    func expect(_ ok: Bool, _ what: String) { print((ok ? "ok    " : "FAIL  ") + what); if !ok { failures.append(what) } }

    wait(2)
    var s = loop.currentStats
    expect(loop.currentFrame.frame != nil, "the person has a place in the world after 2 s")
    expect(abs(s.realtime - 1) < 0.1, String(format: "real time %.2f", s.realtime))

    guard let task = info.tasks.first(where: { $0.needs.count == 1 }) ?? info.tasks.first else { die("no task") }
    loop.controls.change { $0.startTask = task.id }
    wait(1.5)
    s = loop.currentStats
    expect(s.taskID == task.id && s.taskPhase == .running && s.taskElapsed > 0.2, "the task starts from the panel: \(task.title), \(String(format: "%.1f", s.taskElapsed)) s in")
    let spawn = task.spawn.flatMap { n in info.spawns.first { $0.id == n } } ?? info.spawns[0]
    let at = sim.basePosition()     // read across threads: a check's liberty, and only near enough to say where it stands
    expect(simd_length(V2(at.x - spawn.x, at.y - spawn.y)) < 0.6, String(format: "and the robot's at its spawn: %.2f m off", simd_length(V2(at.x - spawn.x, at.y - spawn.y))))

    if let other = info.spawns.last, other.id != spawn.id {
        loop.controls.change { $0.jump = (other.x, other.y, .nan, 0) }
        wait(1.2)
        let b = sim.basePosition()
        expect(simd_length(V2(b.x - other.x, b.y - other.y)) < 0.6, String(format: "a teleport to %@: %.2f m off", other.id, simd_length(V2(b.x - other.x, b.y - other.y))))
    }
    loop.controls.change { $0.shove = true }
    wait(1.5)
    s = loop.currentStats
    expect(!s.fell, "a shove and it's standing, assist \(String(format: "%.1f", s.assistSeconds)) s so far")
    loop.controls.change { $0.wave = true }
    wait(1)
    expect(loop.currentStats.waving, "waving")
    loop.setPaused(true)
    let t0 = loop.currentStats.simTime
    wait(1)
    let t1 = sim.time
    wait(0.5)
    expect(abs(sim.time - t1) < 0.001, String(format: "paused: the clock stops at %.1f s", t1))
    loop.setPaused(false)
    wait(0.7)
    expect(sim.time > t1, "and starts again")
    _ = t0
    loop.controls.change { $0.stopTask = true }
    wait(0.7)
    s = loop.currentStats
    expect(s.taskPhase == .abandoned, "stopped: \(s.taskPhase)")
    let folder = s.recordingFolder
    expect(folder != nil, "and its recording is on disk: \(folder ?? "none")")

    loop.controls.change { $0.startTask = task.id }
    wait(1)
    loop.requestReset()
    wait(2)
    s = loop.currentStats
    expect(s.realtime > 0.5 && s.realtime < 1.5, String(format: "a Reset, and real time reads %.2f, not something negative", s.realtime))
    expect(s.taskID == nil, "the task ends with a Reset")
    // Comfort, inside: walking about and moving the arms leaves the room's frame alone. The robot moves; the world mustn't, except under a fade (RoomSession), which only a jump, Reset, task, fall or view change asks for.
    let frameBefore = loop.currentFrame.version
    for k in 0..<40 {
        person.lock.lock()
        person.head[0] = 0.02 * Double(k); person.head[2] = -0.015 * Double(k)
        person.wrist = V3(0.2 + 0.1 * sin(Double(k) * 0.4), 1.2, -0.25)
        person.lock.unlock()
        wait(0.1)
    }
    expect(loop.currentFrame.version == frameBefore, "4 s of walking inside leaves the room's frame alone")
    loop.stop()
    wait(0.3)
    print(String(format: "pacing %@, tier %d, tick %.2f ms, stalls %d, falls %d", s.pacing, s.tier, s.tickComputeMs, s.stalls, s.falls))
    if !failures.isEmpty { die("FAILED: \(failures.joined(separator: "; "))") }
    print("session: PASS")
}
