import Foundation
import simd

/// Close-up questions, by name: house-robot-check <assets> debug <what> [take]
func debugRun(_ what: String, dir: URL, take: String?) throws {
    let s = try Script(assets: dir)
    s.sim.settle()
    s.run(seconds: 1)
    let flex = s.sim.d.pointee.flexvert_xpos!
    func centroid() -> V3 {
        var c = V3.zero
        for k in 0..<s.sim.sheetCount { c += V3(flex[3 * k], flex[3 * k + 1], flex[3 * k + 2]) }
        return c / Double(s.sim.sheetCount)
    }
    if what == "sheet" {
        let st = s.sim.meta.stations["bedroom"]!
        s.run(seconds: 1, controls: { var c = RobotControls(); c.jump = (st.x - 0.5, st.y - 0.25, st.yaw); return c }())
        s.run(seconds: 0.5)
        let b = s.sim.basePosition()
        var target = V3.zero, best = Double.infinity
        for k in 0..<s.sim.sheetCount {
            let q = V3(flex[3 * k], flex[3 * k + 1], flex[3 * k + 2])
            let dd = simd_length(q - V3(b.x - 0.1, b.y + 0.42, 0.74))
            if dd < best { best = dd; target = q }
        }
        print("base \(b), target \(target), centroid \(centroid())")
        s.reach(1, to: target + V3(0, 0, 0.02))
        s.run(seconds: 0.3)
        let vertex = (0..<s.sim.sheetCount).min { simd_length(V3(flex[3 * $0], flex[3 * $0 + 1], flex[3 * $0 + 2]) - target) < simd_length(V3(flex[3 * $1], flex[3 * $1 + 1], flex[3 * $1 + 2]) - target) }!
        let g = s.sim.hands.site[1]
        print("grasp \(V3(s.sim.d.pointee.site_xpos[3 * g], s.sim.d.pointee.site_xpos[3 * g + 1], s.sim.d.pointee.site_xpos[3 * g + 2])), wrist err \(s.sim.wristError(1))")
        s.closed[1] = true
        s.run(seconds: 0.2)
        print("holding \(s.sim.hands.holding[1] ?? "-"), active \((0..<Int(s.sim.m.pointee.neq)).filter { s.sim.d.pointee.eq_active[$0] }.count), solver eq rows \(s.sim.d.pointee.ne)")
        var last = centroid()
        for i in 0..<6 {
            s.run(seconds: 1, moving: { dt in
                s.person.position.z += 0.35 * dt
                s.rightAt! += V3(0, -0.35 * dt, 0)
            })
            let c = centroid()
            print(String(format: "vertex y %.2f z %.2f", flex[3 * vertex + 1], flex[3 * vertex + 2]))
            print(String(format: "t %d: base y %.2f hand goal y %.2f grasp y %.2f, centroid y %.3f (moved %.3f), off %.2f, contacts %d, err %.1f cm", i, s.sim.basePosition().y, s.sim.wristGoal[1].y, s.sim.d.pointee.site_xpos[3 * g + 1], c.y, c.y - last.y, s.sim.chores().sheetOff, s.sim.d.pointee.ncon, s.sim.wristError(1) * 100))
            last = c
        }
    }
    if what == "laundry" {
        let st = s.sim.meta.stations["stairs"]!
        s.run(seconds: 1, controls: { var c = RobotControls(); c.jump = (st.x, st.y, st.yaw); return c }())
        s.run(seconds: 1)
        let l = bodyPos(s.sim, "laundry")
        print("after the jump: base \(s.sim.basePosition()), laundry \(l), separation \(s.sim.separation), clearance \(s.sim.walker.clear.at(SIMD2(s.sim.basePosition().x, s.sim.basePosition().y)))")
        s.reach(1, to: l + V3(0, 0, 0.03), seconds: 1.5)
        s.run(seconds: 0.5)
        let g = s.sim.hands.site[1]
        print("grasp \(s.sim.d.pointee.site_xpos[3 * g]) \(s.sim.d.pointee.site_xpos[3 * g + 1]) \(s.sim.d.pointee.site_xpos[3 * g + 2]), goal \(s.sim.wristGoal[1]), err \(s.sim.wristError(1)), sep \(s.sim.separation), tracked \(s.sim.lastTracked)")
    }
    if what == "take", let take {
        let t = try Take(path: take)
        var clock = 0.0
        var n = 0
        while clock < t.duration {
            let (head, hands) = t.at(clock)
            s.loop.tick(given: RobotInput(head: head, hands: hands), controls: RobotControls())
            if n % 250 == 0 {
                let f = s.sim.frame!
                let hw = hands[1].pose.map { f.fromARKit($0.position(J.wrist)) }
                let c = s.sim.map.shoulderCenter(head).center
                print(String(format: "t %.0f head %.2f %.2f %.2f | yaw %.2f frame o %.2f %.2f %.2f y %.2f | shoulder %.2f %.2f %.2f | hand(mj) ", clock, head[0], head[1], head[2], s.sim.map.yaw ?? 0, f.origin.x, f.origin.y, f.origin.z, f.yaw, c.x, c.y, c.z), hw.map { String(format: "%.2f %.2f %.2f", $0.x, $0.y, $0.z) } ?? "-", String(format: "goal %.2f %.2f %.2f base %.2f %.2f sep %.2f tracked %d", s.sim.wristGoal[1].x, s.sim.wristGoal[1].y, s.sim.wristGoal[1].z, s.sim.basePosition().x, s.sim.basePosition().y, s.sim.separation, hands[1].tracked ? 1 : 0))
            }
            n += 1
            clock += G1Robot.stepDt
        }
    }
}
