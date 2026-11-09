import Foundation
import simd

/// A scripted person, in ARKit's frame: x right, y up, z back, starting looking along -z. The room they walk in is theirs; the house is put round them by the simulation's frame.
struct Person {
    var position = V3(0, 1.55, 0)          // the eyes
    var heading = 0.0                      // radians left of -z
    var pitch = 0.0                        // down is positive

    /// px py pz qx qy qz qw
    var head: [Double] {
        let h = simd_quatd(angle: heading, axis: V3(0, 1, 0)) * simd_quatd(angle: -pitch, axis: V3(1, 0, 0))
        return [position.x, position.y, position.z, h.imag.x, h.imag.y, h.imag.z, h.real]
    }

    /// A point in the person's own frame (x right, y up, -z ahead of them, from the eyes) in ARKit's world.
    func world(_ p: V3) -> V3 {
        position + simd_quatd(angle: heading, axis: V3(0, 1, 0)).act(p)
    }
}

/// A hand's 27 joints with the wrist at `wrist`, fingers along `along`, palm's thumb side `thumb`, in ARKit's world. Pinched or open by the gap between thumb and index tips. Enough to drive the
/// Mapper's own reading of it (handFrame, pinchClosed, fingerCurls); not a real hand's shape.
func makeHand(wrist: V3, along: V3, thumb: V3, closed: Bool) -> HandInput {
    let x = unit(along), z = unit(thumb - simd_dot(thumb, x) * x)
    var j = [Double](repeating: 0, count: J.count * 7)
    func set(_ i: Int, _ p: V3) {
        j[7 * i] = p.x; j[7 * i + 1] = p.y; j[7 * i + 2] = p.z; j[7 * i + 6] = 1
    }
    set(J.wrist, wrist)
    let knuckle = wrist + x * 0.09
    // the fingers side by side across the hand, thumb side first: index, middle, ring, little
    let across: [Double] = [0.03, 0.01, -0.01, -0.03]
    for (ids, offset) in zip([J.index, J.middle, J.ring, J.little], across) {
        let base = knuckle + z * offset
        set(ids[0] - 1, wrist + z * offset + x * 0.03)
        // straight when open, curled to the palm when not pinching... pinched: index meets the thumb
        for (k, id) in ids.enumerated() { set(id, base + x * (Double(k) * 0.03)) }
    }
    let thumbBase = wrist + x * 0.03 + z * 0.05
    for (k, id) in J.thumb.enumerated() { set(id, thumbBase + x * (Double(k) * 0.025) + z * (Double(k) * 0.01)) }
    if closed {
        // the thumb's tip on the index's: a pinch by the Mapper's measure, 2 cm or less
        let tip = V3(j[7 * J.indexTip], j[7 * J.indexTip + 1], j[7 * J.indexTip + 2])
        set(J.thumbTip, tip + z * 0.005)
    } else {
        let tip = V3(j[7 * J.indexTip], j[7 * J.indexTip + 1], j[7 * J.indexTip + 2])
        set(J.thumbTip, tip + z * 0.11)
    }
    set(J.forearmWrist, wrist)
    set(J.forearmArm, wrist)
    return HandInput(pose: HandPose(joints: j), tracked: true)
}

final class Script {
    let sim: HouseRobot
    let loop: RobotLoop
    var person = Person()
    var leftAt: V3? = nil, rightAt: V3? = nil       // MuJoCo world: where the person's hands are aimed in the house
    var closed = [false, false]
    var ticks = 0
    var computeMax = 0.0, computeSum = 0.0
    var falls = 0
    var minClear = Double.infinity

    init(assets: URL) throws {
        sim = try HouseRobot(assets: assets)
        loop = RobotLoop(sim: sim)
    }

    /// A MuJoCo point as the person's room sees it: the inverse of what the simulation does with their hand.
    func toRoom(_ p: V3) -> V3 {
        guard let f = sim.frame else { return p }
        return AR2R.transpose * (f.origin + rotz(f.yaw) * p)
    }

    func handInput() -> [HandInput] {
        var out = [HandInput]()
        for (s, target) in [leftAt, rightAt].enumerated() {
            guard let target else {
                // hanging at the person's side, in their own frame
                let w = person.world(V3(s == 0 ? -0.2 : 0.2, -0.55, -0.15))
                out.append(makeHand(wrist: w, along: person.world(V3(s == 0 ? -0.2 : 0.2, -0.7, -0.2)) - w, thumb: V3(0, 0, -1), closed: closed[s]))
                continue
            }
            // Fingers at the point, reaching from the shoulder, thumb up: how a hand goes to something. The robot grips between thumb and fingers, 15 cm out from its wrist.
            let point = toRoom(target)
            let shoulder = person.world(V3(s == 0 ? -0.18 : 0.18, -0.2, 0.05))
            let along = unit(point - shoulder)
            // the person's pinch at the point: 10 cm out from the wrist, 4 cm to the palm, 3 cm to the thumb (HouseRobot.gripOffset), in ARKit's axes here
            let up = unit(V3(0, 1, 0) - simd_dot(V3(0, 1, 0), along) * along)
            let palm = (s == 0 ? -1.0 : 1.0) * simd_cross(up, along)
            let wrist = point - along * 0.10 - palm * 0.04 - up * 0.03
            out.append(makeHand(wrist: wrist, along: along, thumb: V3(0, 1, 0), closed: closed[s]))
        }
        return out
    }

    func run(seconds: Double, moving: (Double) -> Void = { _ in }, controls: RobotControls = RobotControls()) {
        var c = controls
        let n = Int(seconds / G1Robot.stepDt)
        for i in 0..<n {
            moving(G1Robot.stepDt)
            let t0 = DispatchTime.now().uptimeNanoseconds
            loop.tick(given: RobotInput(head: person.head, hands: handInput()), controls: c)
            let cost = Double(DispatchTime.now().uptimeNanoseconds - t0) * 1e-6
            computeMax = max(computeMax, cost)
            computeSum += cost
            ticks += 1
            if i == 0 { c.jump = nil; c.walkTo = nil; c.reanchor = false; c.reset = false; c.cancelWalk = false }
            if sim.fell { falls += 1; sim.standUp(); sim.settle(seconds: 0.4) }
        }
    }

    /// Reach a point in the house at the rate a person's hand does, and wait for the arm.
    func reach(_ side: Int, to p: V3, seconds: Double = 1.2) {
        let from = sidePoint(side)
        let n = Int(seconds / G1Robot.stepDt)
        var i = 0
        run(seconds: seconds, moving: { _ in
            i += 1
            let t = min(1, Double(i) / Double(n))
            let s = t * t * (3 - 2 * t)
            self.setHand(side, from + (p - from) * s)
        })
    }

    func setHand(_ side: Int, _ p: V3?) { if side == 0 { leftAt = p } else { rightAt = p } }

    func sidePoint(_ side: Int) -> V3 {
        if let p = side == 0 ? leftAt : rightAt { return p }
        let b = sim.wristBody(side)
        return V3(sim.d.pointee.xpos[3 * b], sim.d.pointee.xpos[3 * b + 1], sim.d.pointee.xpos[3 * b + 2])
    }

    /// A person steps up to something before they reach for it.
    func stepUp(to p: V3, within: Double = 0.42) {
        var waited = 0.0
        while waited < 5 {
            let b = sim.basePosition()
            if simd_length(SIMD2(p.x - b.x, p.y - b.y)) < within || sim.separation > 0.3 { break }     // it won't go nearer: a person would see that, and stop
            let toward = unit(toRoom(V3(p.x, p.y, 0)) - person.position)
            run(seconds: 0.1, moving: { dt in self.person.position += V3(toward.x, 0, toward.z) * 0.4 * dt })
            waited += 0.1
        }
        run(seconds: 0.6)
    }

    func say(_ what: String) {
        let b = sim.basePosition()
        print(String(format: "%6.1f s  base %.2f %.2f %.2f tilt %2.0f  %@ | wrist err %.1f %.1f cm  hold %@ %@", sim.time, b.x, b.y, b.z, sim.tilt(), what, sim.wristError(0) * 100, sim.wristError(1) * 100,
                     sim.hands.holding[0] ?? "-", sim.hands.holding[1] ?? "-"))
    }
}

/// Where a body is in the house.
func bodyPos(_ s: HouseRobot, _ name: String) -> V3 {
    let b = Int(mj_name2id(s.m, Int32(mjOBJ_BODY.rawValue), name))
    return V3(s.d.pointee.xpos[3 * b], s.d.pointee.xpos[3 * b + 1], s.d.pointee.xpos[3 * b + 2])
}

let dir = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "avp/house_app/G1House/Generated/Robot")
var failed = 0
func expect(_ ok: Bool, _ what: String) {
    print((ok ? "PASS  " : "FAIL  ") + what)
    if !ok { failed += 1 }
}

if CommandLine.arguments.count > 3, CommandLine.arguments[2] == "render" {
    let out = URL(fileURLWithPath: CommandLine.arguments[3])
    Task { @MainActor in
        do { try await renderRun(dir: dir, houseFile: dir.deletingLastPathComponent().appendingPathComponent("house.g1h"), out: out) } catch { print("render failed: \(error)"); exit(1) }
        exit(0)
    }
    RunLoop.main.run()
}
if CommandLine.arguments.count > 3, CommandLine.arguments[2] == "debug" {
    try debugRun(CommandLine.arguments[3], dir: dir, take: CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : nil)
    exit(0)
}
var s = try Script(assets: dir)
var totalFalls = 0, totalTicks = 0, totalCompute = 0.0, worstCompute = 0.0
/// Each chore in a house as it first lay: they're chaotic together, a pillow left in the wrong place takes the next pinch.
func fresh(_ what: String) throws {
    totalFalls += s.falls; totalTicks += s.ticks; totalCompute += s.computeSum; worstCompute = max(worstCompute, s.computeMax)
    print("\n-- \(what)")
    s = try Script(assets: dir)
    s.sim.settle()
    s.run(seconds: 0.5)
}
s.sim.settle()
s.run(seconds: 2)
s.say("standing in the hall")
func dumpArm(_ side: Int) {
    let w = s.sim.wristBody(side)
    let at = V3(s.sim.d.pointee.xpos[3 * w], s.sim.d.pointee.xpos[3 * w + 1], s.sim.d.pointee.xpos[3 * w + 2])
    let shoulder = Int(mj_name2id(s.sim.m, Int32(mjOBJ_BODY.rawValue), side == 0 ? "left_shoulder_pitch_link" : "right_shoulder_pitch_link"))
    let sh = V3(s.sim.d.pointee.xpos[3 * shoulder], s.sim.d.pointee.xpos[3 * shoulder + 1], s.sim.d.pointee.xpos[3 * shoulder + 2])
    print(String(format: "  arm %d: wrist %.2f %.2f %.2f, goal %.2f %.2f %.2f, shoulder %.2f %.2f %.2f, goal from shoulder %.2f", side, at.x, at.y, at.z, s.sim.wristGoal[side].x, s.sim.wristGoal[side].y, s.sim.wristGoal[side].z, sh.x, sh.y, sh.z, simd_length(s.sim.wristGoal[side] - sh)))
}
dumpArm(0); dumpArm(1)
expect(!s.sim.fell && s.falls == 0, "stands")
expect(simd_length(SIMD2(s.sim.basePosition().x, s.sim.basePosition().y) - SIMD2(3.3, 0.9)) < 0.25, "stays where it is, nobody moving")

// Walk 1 m north from the hall towards the bedroom door, then 1.2 m on through it, at a person's pace
let walkHeading = s.person.heading
_ = walkHeading
let startY = s.sim.basePosition().y
let framesAtStart = s.sim.frameVersion
s.run(seconds: 3, moving: { dt in s.person.position.z -= 0.8 * dt })
s.run(seconds: 1.5)
s.say("walked 2.4 m through the bedroom door")
let walked = s.sim.basePosition().y - startY
expect(walked > 1.9, "follows a 2.4 m walk: \(String(format: "%.2f", walked)) m")
expect(s.falls == 0, "doesn't fall walking")

// Comfort: the person sees through their own head, and the world doesn't move for anything the robot does. Only a fade may move it.
expect(s.sim.frameVersion == framesAtStart, "walking 2.4 m moved the world \(s.sim.frameVersion - framesAtStart) times: no bob or lag can reach the eye")

// Keeps out of the wall: walk at the bedroom's east wall (x = 4) sideways
let beforeWall = s.sim.basePosition()
s.run(seconds: 3, moving: { dt in s.person.position.x += 0.5 * dt })
s.run(seconds: 2)
s.say("walked right, at the east wall")
let bedroomEastEdge = 3.95
expect(s.sim.basePosition().x < bedroomEastEdge - 0.05, "doesn't walk into the wall at x 3.95: \(String(format: "%.2f", s.sim.basePosition().x)), from \(String(format: "%.2f", beforeWall.x))")
expect(s.falls == 0, "doesn't fall at a wall")

try fresh("the pillow")
// Chore: the pillow into the basket. Stand at the bed's foot, as the Rooms menu does. A person steps up to what they want first.
let b0 = s.sim.meta.stations["bedroom"]!
s.person = Person()
s.run(seconds: 1.0, controls: { var c = RobotControls(); c.jump = (b0.x, b0.y, b0.yaw); return c }())
s.run(seconds: 0.5)
s.say("jumped to the bedroom station")
dumpArm(0); dumpArm(1)
var pillow = bodyPos(s.sim, "pillow")
print("pillow at \(pillow), base \(s.sim.basePosition())")
s.stepUp(to: pillow)
pillow = bodyPos(s.sim, "pillow")
s.reach(1, to: pillow + V3(0, 0, 0.02))
s.run(seconds: 0.4)
s.say("right hand over the pillow")
s.closed[1] = true
s.run(seconds: 0.2)
s.say("pinched")
expect(s.sim.hands.holding[1] == "pillow", "a pinch at the pillow takes the pillow, holding \(s.sim.hands.holding[1] ?? "nothing")")
let lifted = bodyPos(s.sim, "pillow").z
s.reach(1, to: pillow + V3(0, -0.15, 0.2))
s.say("lifted")
expect(bodyPos(s.sim, "pillow").z > lifted + 0.05, "the pillow comes up with the hand: \(String(format: "%.2f", bodyPos(s.sim, "pillow").z - lifted)) m")
expect(s.falls == 0, "doesn't fall lifting")
// Over to the basket: it's behind them and to the right (2.4, 4.45): walking there is the point
let basket = V3((s.sim.meta.basket[0] + s.sim.meta.basket[1]) / 2, (s.sim.meta.basket[2] + s.sim.meta.basket[3]) / 2, 0.6)
s.stepUp(to: basket, within: 0.5)
s.reach(1, to: basket, seconds: 1.5)
s.say("hand towards the basket")
print("wrist goal \(s.sim.wristGoal[1]) pillow \(bodyPos(s.sim, "pillow")) basket \(basket)")
s.closed[1] = false
s.run(seconds: 1.5)
s.say("let go")
print("pillow rests at \(bodyPos(s.sim, "pillow")), chores \(s.sim.chores())")
expect(s.sim.chores().pillowInBasket, "the pillow's in the basket")

try fresh("the sheet")
let meta = s.sim.meta
s.run(seconds: 1.0, controls: { var c = RobotControls(); c.jump = (1.25, 4.45, Double.pi / 2); return c }())
s.run(seconds: 0.5)
// Chore: the sheet off the bed. Right hand on the near hem, pinch, then backing away pulling it.
let grid = meta.sheetGrid
let flex = s.sim.d.pointee.flexvert_xpos!
func sheetPoint(near p: V3, above z: Double) -> V3 {
    var best = V3.zero, bestD = Double.infinity
    for k in 0..<s.sim.sheetCount {
        let q = V3(flex[3 * k], flex[3 * k + 1], flex[3 * k + 2])
        let dd = simd_length(SIMD2(q.x - p.x, q.y - p.y))
        if q.z > z, dd < bestD { bestD = dd; best = q }
    }
    return best
}
// The west half of the foot of the bed: the pillow's in the basket by the east half, and a pinch that near it takes the pillow.
s.leftAt = nil; s.rightAt = nil
s.run(seconds: 0.5)
var nearest = sheetPoint(near: V3(1.25, 4.9, 0), above: 0.6)
s.stepUp(to: nearest, within: 0.42)
nearest = sheetPoint(near: V3(1.25, 4.9, 0), above: 0.6)
let bb = s.sim.basePosition()
let h = nearest.x < bb.x ? 0 : 1     // the hand on that side
print("sheet \(grid.nx) x \(grid.ny); taking the point at \(nearest), base \(bb)")
s.reach(h, to: nearest + V3(0, 0, 0.03))
s.run(seconds: 0.3)
s.closed[h] = true
s.run(seconds: 0.2)
s.say("pinched the sheet")
expect(s.sim.hands.holding[h] == "sheet", "a pinch at the sheet takes the sheet, holding \(s.sim.hands.holding[h] ?? "nothing")")
let off0 = s.sim.chores().sheetOff
// A person pulls hand over hand, walking back: pull a metre, let go, step in, take another fold, pull again.
func pullOnce(metres: Double) {
    s.reach(h, to: s.sim.basePosition() + V3(0.2, 0.2, 0.25), seconds: 0.6)
    let pace = 0.35
    s.run(seconds: metres / pace, moving: { dt in
        s.person.position.z += pace * dt
        s.setHand(h, s.sidePoint(h) + V3(0, -pace * dt, 0))
    })
    s.run(seconds: 0.5)
}
pullOnce(metres: 1.0)
s.say("first pull")
print("sheet off \(s.sim.chores().sheetOff), was \(off0)")
s.closed[h] = false
s.run(seconds: 0.5)
s.say("let go")
// nearest bit of the sheet now, then a step towards it
var fold = sheetPoint(near: V3(1.25, s.sim.basePosition().y + 0.5, 0), above: 0.45)
s.stepUp(to: fold, within: 0.4)
fold = sheetPoint(near: V3(s.sim.basePosition().x + 0.1, s.sim.basePosition().y + 0.35, 0), above: 0.45)
print("next fold at \(fold), base \(s.sim.basePosition())")
s.reach(h, to: fold + V3(0, 0, 0.02), seconds: 0.8)
s.run(seconds: 0.3)
s.closed[h] = true
s.run(seconds: 0.2)
s.say("took another fold: holding \(s.sim.hands.holding[h] ?? "nothing")")
pullOnce(metres: 0.8)
s.say("second pull")
print("sheet off \(s.sim.chores().sheetOff), was \(off0)")
expect(s.sim.chores().sheetOff > off0 + 0.1, "the sheet comes off the bed: \(String(format: "%.2f", s.sim.chores().sheetOff))")
expect(s.falls == 0, "doesn't fall pulling the sheet")
s.closed[h] = false
s.run(seconds: 0.5)

// Walks a route by itself, through doors
try fresh("a route through the doors")
s.run(seconds: 1.0, controls: { var c = RobotControls(); c.jump = (1.7, 3.5, Double.pi / 2); return c }())
s.run(seconds: 0.5)
let bedroomHere = s.sim.basePosition()
s.run(seconds: 0.5, controls: { var c = RobotControls(); c.reanchor = true; c.walkTo = SIMD2(6.0, 2.5); return c }())
print("route from \(bedroomHere): going alone \(s.sim.goingAlone)")
var waited = 0.0
while s.sim.goingAlone && waited < 60 { s.run(seconds: 0.5); waited += 0.5 }
s.say("walked to the living room by itself in \(waited) s")
let dest = SIMD2(s.sim.basePosition().x, s.sim.basePosition().y)
expect(simd_length(dest - SIMD2(6.0, 2.5)) < 0.5, "gets through the doors to the living room: \(dest)")
expect(s.falls == 0, "doesn't fall on its own route")

try fresh("the sponge")
// Kitchen: the sponge, and the crumbs
let k0 = s.sim.meta.stations["kitchen"]!
s.leftAt = nil; s.rightAt = nil
s.person = Person()
s.run(seconds: 1, controls: { var c = RobotControls(); c.jump = (k0.x, k0.y, k0.yaw); return c }())
s.run(seconds: 0.5)
s.stepUp(to: bodyPos(s.sim, "sponge"), within: 0.45)
let sponge = bodyPos(s.sim, "sponge")
s.reach(1, to: sponge + V3(0, 0, 0.03))
s.run(seconds: 0.4)
s.closed[1] = true
s.run(seconds: 0.2)
s.say("pinched at the sponge at \(sponge)")
expect(s.sim.hands.holding[1] == "sponge", "a pinch at the sponge takes the sponge, holding \(s.sim.hands.holding[1] ?? "nothing")")
// Wipe: back and forth along the worktop, sponge pressed on it, through the crumbs
let top = s.sim.meta.counterTop
let crumbs0 = s.sim.chores().crumbsOff
let wipeY = sponge.y + 0.04
for x in [5.0, 5.55, 5.0, 5.55] {
    s.reach(1, to: V3(x, wipeY, top + 0.05), seconds: 1.0)
}
let crumbs1 = s.sim.chores().crumbsOff
print("crumbs moved: \(crumbs0) to \(crumbs1) of \(s.sim.meta.crumbs); sponge at \(bodyPos(s.sim, "sponge"))")
s.say("wiped")
expect(s.falls == 0, "doesn't fall wiping")
expect(crumbs1 > crumbs0, "wiping moves crumbs")
s.closed[1] = false
s.run(seconds: 0.5)

try fresh("the laundry")
// Stairs: the laundry on the side table, onto a stair
let st = s.sim.meta.stations["stairs"]!
s.leftAt = nil; s.rightAt = nil
s.person = Person()
s.run(seconds: 1, controls: { var c = RobotControls(); c.jump = (st.x, st.y, st.yaw); return c }())
s.run(seconds: 0.5)
s.stepUp(to: bodyPos(s.sim, "laundry"), within: 0.5)
let laundry = bodyPos(s.sim, "laundry")
// up first, then over: a hand rising from the side catches the table's edge
s.reach(1, to: V3(s.sim.basePosition().x + 0.25, s.sim.basePosition().y + 0.25, 1.1), seconds: 0.8)
s.reach(1, to: laundry + V3(-0.03, -0.03, 0.12), seconds: 0.8)
s.reach(1, to: laundry + V3(0.0, 0, 0.05), seconds: 0.5)
s.run(seconds: 0.4)
s.closed[1] = true
s.run(seconds: 0.2)
s.say("pinched at the laundry")
print("last pinch: \(s.sim.hands.lastGrip)")
do {
    let g = s.sim.hands.site[1]
    let at = V3(s.sim.d.pointee.site_xpos[3 * g], s.sim.d.pointee.site_xpos[3 * g + 1], s.sim.d.pointee.site_xpos[3 * g + 2])
    print("grasp point \(at), laundry \(laundry), gap \(simd_length(at - laundry))"); dumpArm(1)
}
expect(s.sim.hands.holding[1] == "laundry", "a pinch at the laundry takes it, holding \(s.sim.hands.holding[1] ?? "nothing")")
// it goes on the third stair
let stair = V3(8.95, 2.4, 0.8)
s.reach(1, to: V3(s.sim.basePosition().x + 0.2, s.sim.basePosition().y + 0.3, 1.0), seconds: 0.8)
s.stepUp(to: stair, within: 0.5)
s.say("stepped up to the stairs")
s.reach(1, to: stair, seconds: 1.2)
s.closed[1] = false
s.run(seconds: 1.5)
print("laundry at \(bodyPos(s.sim, "laundry")), chores \(s.sim.chores())")
expect(s.sim.chores().laundryOnStairs, "the laundry lands on the stairs")

// A real person, from a real take on this headset: the head and hands that walked in the room, in the house instead
if let take = CommandLine.arguments.dropFirst(2).first {
    let t = try Take(path: take)
    let r = try Script(assets: dir)
    r.sim.settle()
    // In the living room: a take's person walks a few metres in their own room, and the hall's walls would have hands through them
    r.sim.stand(x: 5.5, y: 2.2, yaw: 0)
    r.sim.settle(seconds: 0.5)
    var errs: [Double] = [], ticks = 0, worst = 0.0, falls = 0, separated = 0
    var clock = 0.0
    let end = t.duration
    while clock < end {
        let (head, hands) = t.at(clock)
        let t0 = DispatchTime.now().uptimeNanoseconds
        r.loop.tick(given: RobotInput(head: head, hands: hands), controls: RobotControls())
        worst = max(worst, Double(DispatchTime.now().uptimeNanoseconds - t0) * 1e-6)
        ticks += 1
        clock += G1Robot.stepDt
        for side in 0..<2 where hands[side].tracked && r.sim.separation < HouseRobot.separatedM { errs.append(r.sim.wristError(side)) }
        if r.sim.separation >= HouseRobot.separatedM { separated += 1 }
        if r.sim.fell { falls += 1; r.sim.standUp(); r.sim.settle(seconds: 0.4) }
    }
    if errs.isEmpty { errs = [0] }
    errs.sort()
    let b = r.sim.basePosition()
    print(String(format: "take %.0f s: while with it (%.0f%% of the time): wrist error median %.1f cm, p95 %.1f cm, falls %d, worst tick %.1f ms, ended at %.2f %.2f", t.duration, 100 * (1 - Double(separated) / Double(max(ticks, 1))), errs[errs.count / 2] * 100, errs[errs.count * 95 / 100] * 100, falls, worst, b.x, b.y))
    expect(falls == 0, "a real person's take doesn't fell it")
}

totalFalls += s.falls; totalTicks += s.ticks; totalCompute += s.computeSum; worstCompute = max(worstCompute, s.computeMax)
print(String(format: "\n%d ticks: mean %.2f ms, worst %.2f ms of 20. Falls %d.", totalTicks, totalCompute / Double(totalTicks), worstCompute, totalFalls))
print(failed == 0 ? "ALL PASSED" : "\(failed) FAILED")
exit(failed == 0 ? 0 : 1)
