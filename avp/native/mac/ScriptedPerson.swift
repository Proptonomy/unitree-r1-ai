import Foundation
import simd

/// worldCheck's scripted person as an object, so something else (the game's check) can have it do several chores in a row in one simulation:
/// walks up, turns to face the thing, reaches its near edge, pinches, carries it held in front of them, turns to face where it goes, lets go. Wiping: lanes across the region.
/// The same steps and numbers as worldCheck's loop. Each chore gets a new one, standing at the room's origin, as the robot is stood at the chore's spawn.
final class ScriptedPerson {
    let sim: WorldSim
    let task: WorldTask
    private(set) var controls: ControlState
    private(set) var phaseNote = ""
    private(set) var heldEver = false
    private(set) var t = 0.0
    var log: (String) -> Void = { print($0) }
    private var headYaw = 0.0, roomX = 0.0, roomZ = 0.0
    private let target: String
    private let goal: V3
    private var wrist: V3 = .zero
    private var closed = false
    private var stage = 0
    private var stageAt = 0.0
    private var grip = 1
    private var descend = 0.0
    private var restSet = false

    init(sim: WorldSim, task: WorldTask, assist: Bool = true) {
        self.sim = sim
        self.task = task
        target = task.needs.first ?? ""
        goal = spGoal(task)
        controls = ControlState(copyArms: true, mode: .send, view: .inside)
        controls.assist = assist
        wrist = inFront(0.22, 0.2, 1.3)
    }

    var head: [Double] { [roomX, 1.6, roomZ, 0, sin(headYaw / 2), 0, cos(headYaw / 2)] }
    static let none = HandInput(pose: nil, tracked: false)

    private func stepTowards(_ p: V3, speed: Double = 0.25) {
        guard let f = sim.frame else { return }
        let room = AR2R.transpose * (f.origin + rotz(f.yaw) * p)
        let d = V2(room.x - roomX, room.z - roomZ)
        let n = simd_length(d)
        guard n > 0.01 else { return }
        roomX += d.x / n * speed * Humanoid.stepDt
        roomZ += d.y / n * speed * Humanoid.stepDt
    }

    private func face(_ p: V3) -> Double {
        guard let f = sim.frame else { return 0 }
        let room = AR2R.transpose * (f.origin + rotz(f.yaw) * p)
        let want = atan2(-(room.x - roomX), -(room.z - roomZ))
        let e = wrapAngle(want - headYaw)
        headYaw += min(max(e, -1.2 * Humanoid.stepDt), 1.2 * Humanoid.stepDt)
        return e
    }

    private func inFront(_ forward: Double, _ across: Double, _ up: Double) -> V3 {
        V3(roomX - sin(headYaw) * forward + cos(headYaw) * across, up, roomZ - cos(headYaw) * forward - sin(headYaw) * across)
    }

    private func next(_ note: String) { stage += 1; stageAt = t; phaseNote = note }

    /// Before the first tick: the person's first pose, so the world is anchored on them.
    func begin() {
        sim.prepareTick(head: head, hands: [Self.none, Self.none], controls: controls)
    }

    /// One 20 ms tick's input: head, both hands, the controls. Call before sim.prepareTick; advances its own clock.
    func tick() -> (head: [Double], hands: [HandInput], controls: ControlState) {
        let state = SimTaskState(sim)
        let bodyAt = state.position(target)
        let base2 = V2(sim.basePosition().x, sim.basePosition().y)
        if stage <= 2 {
            let y = sim.robot.yaw(sim.d)
            grip = -sin(y) * (bodyAt.x - base2.x) + cos(y) * (bodyAt.y - base2.y) > 0 ? 0 : 1
        }
        let side: Double = grip == 1 ? 1 : -1, carryAcross = grip == 1 ? 0.1 : -0.1
        let r = PersonHands.rest(side), restWant = inFront(r.forward, r.across, r.up)
        if !restSet { restSet = true; if !PersonHands.ahead { wrist = restWant } }
        var want = restWant
        var pointing = simd_normalize(inFront(1, 0, 1.6) - V3(roomX, 1.6, roomZ) + V3(0, 0.1, 0))
        func roomOf(_ p: V3) -> V3 { sim.frame.map { AR2R.transpose * ($0.origin + rotz($0.yaw) * p) } ?? want }
        switch stage {
        case 0:
            if t > 0.5, simd_length(base2 - V2(bodyAt.x, bodyAt.y)) < 0.62 {
                log(String(format: "%5.1f s already within reach of the %@, %.2f m", t, target, simd_length(base2 - V2(bodyAt.x, bodyAt.y))))
                sim.placeHere(head: head)
                controls.mode = .follow
                stage = 2
                stageAt = t
                phaseNote = "turning to it"
            } else if t > 0.5 {
                let spot = spStandingSpot(sim, near: V2(bodyAt.x, bodyAt.y))
                log(String(format: "%5.1f s to the %@: stand at (%.2f, %.2f), %.2f m clear; route %@", t, target, spot.x, spot.y, sim.walker.clear.at(spot), sim.send(to: spot) ? "found" : "REFUSED"))
                next("walking to it")
            }
        case 1:
            if sim.arrived || t - stageAt > 30 {
                sim.placeHere(head: head)
                controls.mode = .follow
                next("turning to it")
            }
        case 2:
            let e = face(bodyAt)
            if abs(e) < 0.05 && abs(wrapAngle(sim.robot.yaw(sim.d) - atan2(bodyAt.y - base2.y, bodyAt.x - base2.x))) < 0.3 || t - stageAt > 6 { next("reaching") }
        case 3:
            _ = face(bodyAt)
            let toRobot = spUnit(base2 - V2(bodyAt.x, bodyAt.y))
            let half = sim.hands.reach(of: target, along: toRobot)
            if t - stageAt > 2 { descend = min(descend + 0.0015, 0.26) }
            if sim.wristError(grip) > 0.12, t - stageAt > 2.5 { stepTowards(bodyAt, speed: 0.15) }
            let edge = bodyAt + V3(toRobot.x, toRobot.y, 0) * (half + 0.04) + V3(0, 0, 0.28 - descend)
            want = roomOf(edge)
            pointing = simd_normalize(roomOf(bodyAt) - want + V3(0, -0.05, 0))
            if sim.hands.gap(sim.d, side: grip, to: target) < 0.085 || t - stageAt > 14 {
                closed = true
                next("pinching")
            }
        case 4:
            _ = face(bodyAt)
            let toRobot = spUnit(base2 - V2(bodyAt.x, bodyAt.y))
            let half = sim.hands.reach(of: target, along: toRobot)
            want = roomOf(bodyAt + V3(toRobot.x, toRobot.y, 0) * (half + 0.04) + V3(0, 0, 0.28 - descend))
            if t - stageAt > 0.5 {
                heldEver = sim.hands.isHeld(target)
                log(String(format: "%5.1f s pinch: hand %d holds %@", t, grip, sim.hands.heldName(grip) ?? "nothing"))
                if !heldEver { closed = false }
                next("lifting")
            }
        case 5:
            want = inFront(0.33, carryAcross, 1.25)
            if t - stageAt > 1.5 {
                let spot = spStandingSpot(sim, near: spNearestInRegion(task, to: base2))
                controls.mode = .send
                log(String(format: "%5.1f s to the goal: stand at (%.2f, %.2f); route %@", t, spot.x, spot.y, sim.send(to: spot) ? "found" : "REFUSED"))
                next("carrying")
            }
        case 6:
            want = inFront(0.33, carryAcross, 1.25)
            if sim.arrived || t - stageAt > 30 {
                sim.placeHere(head: head)
                controls.mode = .follow
                next("turning to the goal")
            }
        case 7:
            want = inFront(0.33, carryAcross, 1.25)
            let e = face(goal)
            if abs(e) < 0.05 && abs(wrapAngle(sim.robot.yaw(sim.d) - atan2(goal.y - base2.y, goal.x - base2.x))) < 0.3 || t - stageAt > 6 { next("over the goal") }
        case 8:
            _ = face(goal)
            if spIsCleared(task), let r = spRegion(task) {
                let c = V2(r.center[0], r.center[1])
                let toMe = spUnit(base2 - c), across = V2(-toMe.y, toMe.x)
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
                let wristNow = sim.wristWorld(grip)
                let aim = V3(at.x, at.y, top + 0.035 + (onSurface ? 0.0 : 0.08))
                want = roomOf(aim + (wristNow - bodyAt))
                pointing = simd_normalize(roomOf(V3(at.x, at.y, top)) - roomOf(V3(base2.x, base2.y, top)) + V3(0, -0.3, 0))
                if simd_length(c - base2) > 0.5, t - stageAt > 2 { stepTowards(V3(c.x, c.y, 0), speed: 0.1) }
                break
            }
            let g = spNearestInRegion(task, to: base2, inset: 0.12)
            let dir = spUnit(g - base2)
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
        let idle = spHand(side: 1 - grip, wrist: inFront(i.forward, i.across, i.up), along: PersonHands.ahead ? pointing : restPoint, pinch: false)
        let working = spHand(side: grip, wrist: wrist, along: pointing, pinch: closed)
        t += Humanoid.stepDt
        return (head, grip == 1 ? [idle, working] : [working, idle], controls)
    }
}

/// Where the scripted person's hands are when they aren't reaching for anything. A person walks up to a counter with their hands relaxed at their sides,
/// by the hips, fingers down, and raises one to what they're after: so does this one, the hand going straight up beside the body to the thing's height
/// before it goes out to it. SCRIPTED_HANDS=ahead: the old start, 22 cm ahead at 1.3 m, which hit counter fronts as the robot stood and shoved it back
/// (robots, 2026-11-10: the G1's rubbish). The checks' own player only: nothing here is the robot's.
enum PersonHands {
    static let ahead = ProcessInfo.processInfo.environment["SCRIPTED_HANDS"] == "ahead"
    /// A resting wrist (forward, across, up) in the person's frame; side +1 or -1, as restAcross's sign.
    static func rest(_ side: Double) -> (forward: Double, across: Double, up: Double) { ahead ? (0.22, 0.2 * side, 1.3) : (0.03, 0.24 * side, 0.85) }
    static func idle(_ side: Double) -> (forward: Double, across: Double, up: Double) { ahead ? (0.2, 0.22 * side, 1.2) : (0.03, 0.24 * side, 0.85) }
    /// Fingers down and a little ahead, for a resting hand: forward is the person's ahead, in the room's frame.
    static func restPointing(forward: V3) -> V3 { simd_normalize(V3(0, -1, 0) + forward * 0.3) }
    /// Below where it's going, a hand goes straight up first, then out to it.
    static func raise(from wrist: V3, to want: V3) -> V3 { ahead || wrist.y >= want.y - 0.05 ? want : V3(wrist.x, want.y, wrist.z) }
}

// worldCheck's helpers, the same: they're private to WorldCheck.swift.

func spHand(side: Int, wrist: V3, along: V3, pinch: Bool) -> HandInput {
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
    if pinch { for k in 0..<3 { j[7 * 9 + k] = j[7 * 4 + k] } }
    set(25, wrist); set(26, wrist)
    return HandInput(pose: HandPose(joints: j), tracked: true)
}

private func spStandingSpot(_ sim: WorldSim, near p: V2) -> V2 {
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

private func spRegion(_ t: WorldTask) -> TaskRegion? {
    func region(_ s: TaskSuccess) -> TaskRegion? {
        switch s {
        case .leaf(_, _, let r, _): return r
        case .all(let parts): return parts.first.flatMap(region)
        }
    }
    return region(t.success)
}

private func spIsCleared(_ t: WorldTask) -> Bool {
    if case .leaf(let type, _, _, _) = t.success { return type == "cleared" }
    return false
}

private func spUnit(_ v: V2) -> V2 {
    let n = simd_length(v)
    return n > 1e-6 ? v / n : V2(1, 0)
}

private func spNearestInRegion(_ t: WorldTask, to p: V2, inset: Double = 0) -> V2 {
    guard let r = spRegion(t) else { return p }
    let hx = max(r.half[0] * 0.8 - inset, 0), hy = max(r.half[1] * 0.8 - inset, 0)
    return V2(min(max(p.x, r.center[0] - hx), r.center[0] + hx), min(max(p.y, r.center[1] - hy), r.center[1] + hy))
}

private func spGoal(_ t: WorldTask) -> V3 {
    spRegion(t).map { V3($0.center[0], $0.center[1], $0.center[2]) } ?? .zero
}
