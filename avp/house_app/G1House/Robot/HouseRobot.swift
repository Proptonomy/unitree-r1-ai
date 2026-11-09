import Foundation
import simd

/// How the person is put in the robot. Inside: your eyes where its head is, its hands where yours are. Behind: it walks a metre ahead of you, copying your arms, as G1 Sim does.
enum RobotViewMode: Equatable, Sendable { case inside, behind }

struct RobotControls: Sendable {
    var view = RobotViewMode.inside
    var jump: (x: Double, y: Double, yaw: Double)?      // one shot: stand it there, and the person in it
    var walkTo: SIMD2<Double>?                          // one shot: it walks there by itself
    var reanchor = false                                // one shot: the person back in it, wherever it got to
    var cancelWalk = false                              // one shot
    var reset = false                                   // one shot: the house as it was, and start over
}

struct RobotStats: Sendable {
    var realtime = 0.0, tickMs = 0.0, tickMaxMs = 0.0
    var lateTicks = 0, falls = 0
    var fell = false
    var walking = false
    var walkSpeed = 0.0
    var goingAlone = false
    var arrived = false
    var routeRefused = false
    var seen = [false, false]
    var holding: [String?] = [nil, nil]
    var wristErrorCm = [0.0, 0.0]
    var chores = ChoreState()
    var simTime = 0.0
    var contacts = 0
    var tiltDeg = 0.0
    var toPerson = 0.0
    var diverged = 0
    var separation = 0.0
}

/// Port of avp/mac/house.py's Hands, with manip.Pinch's close and grip_tool: a pinch near something grips it with a constraint at the hand, and letting go drops it.
/// The fingers don't carry the load, as in the household sim's own grips. Cloth moves only where a hand grips it.
final class HouseHands {
    static let gripReach = 0.11, clothRadius = 0.2, closeAt = 0.7, openAt = 0.35, pinchMax = 3
    let m: UnsafeMutablePointer<mjModel>
    let toolNames = ["pillow", "sponge", "laundry"]
    let tool: [Int]
    let halves: [SIMD3<Double>]
    let site: [Int], wrist: [Int]
    private let grips: [[Int]]         // side, tool
    private let pinch: [[Int]]         // side, sheet vertex
    private let sheetBody: [Int]
    private(set) var holding: [String?] = [nil, nil]
    private var held: [[Int]] = [[], []]
    /// What the last pinch found, for the log.
    private(set) var lastGrip = ""

    init(_ model: UnsafeMutablePointer<mjModel>, tools: [String: [Double]]) throws {
        m = model
        func id(_ type: mjtObj, _ name: String) throws -> Int {
            let i = Int(mj_name2id(model, Int32(type.rawValue), name))
            if i < 0 { throw NSError(domain: "House", code: 3, userInfo: [NSLocalizedDescriptionKey: "no \(name) in the model"]) }
            return i
        }
        let toolNames = ["pillow", "sponge", "laundry"]
        tool = try toolNames.map { try id(mjOBJ_BODY, $0) }
        halves = toolNames.map { n in
            let h = tools[n] ?? [0.05, 0.05, 0.05]
            return SIMD3(h[0], h[1], h[2])
        }
        site = try sideNames.map { try id(mjOBJ_SITE, "\($0)_grasp") }
        wrist = try sideNames.map { try id(mjOBJ_BODY, "\($0)_wrist_yaw_link") }
        grips = try sideNames.map { s in try toolNames.map { t in try id(mjOBJ_EQUALITY, "grip_\(s)_\(t)") } }
        let flex = try id(mjOBJ_FLEX, "sheet")
        let n = Int(model.pointee.flex_vertnum[flex])
        sheetBody = try (0..<n).map { try id(mjOBJ_BODY, "sheet_\($0)") }
        pinch = try sideNames.map { s in try (0..<n).map { k in try id(mjOBJ_EQUALITY, "pinch_\(s)_sheet_\(k)") } }
    }

    func forget() {
        holding = [nil, nil]
        held = [[], []]
    }

    private func p3(_ a: UnsafeMutablePointer<mjtNum>, _ i: Int) -> V3 { V3(a[3 * i], a[3 * i + 1], a[3 * i + 2]) }

    private func mat(_ d: UnsafeMutablePointer<mjData>, _ b: Int) -> M3 {
        let x = d.pointee.xmat + 9 * b
        return M3(rows: [V3(x[0], x[1], x[2]), V3(x[3], x[4], x[5]), V3(x[6], x[7], x[8])])
    }

    func update(_ d: UnsafeMutablePointer<mjData>, closed: [Double]) {
        for s in 0..<2 {
            if holding[s] == nil, closed[s] > Self.closeAt {
                holding[s] = grip(d, side: s) ?? "nothing"
            } else if let what = holding[s], closed[s] < Self.openAt {
                release(d, side: s, what: what)
                holding[s] = nil
            }
        }
    }

    func releaseAll(_ d: UnsafeMutablePointer<mjData>) {
        for s in 0..<2 {
            if let what = holding[s] { release(d, side: s, what: what) }
            holding[s] = nil
        }
    }

    private func release(_ d: UnsafeMutablePointer<mjData>, side s: Int, what: String) {
        if what == "sheet" {
            for e in held[s] { d.pointee.eq_active[e] = false }
            held[s] = []
        } else if let t = toolNames.firstIndex(of: what) {
            d.pointee.eq_active[grips[s][t]] = false
        }
    }

    private func grip(_ d: UnsafeMutablePointer<mjData>, side s: Int) -> String? {
        let at = p3(d.pointee.site_xpos, site[s])
        var best: (gap: Double, tool: Int)?
        for (t, name) in toolNames.enumerated() where !holding.contains(name) {
            let inside = mat(d, tool[t]).transpose * (at - p3(d.pointee.xpos, tool[t]))
            let gap = simd_length(simd_max(simd_abs(inside) - halves[t], .zero))
            if best == nil || gap < best!.gap { best = (gap, t) }
        }
        lastGrip = String(format: "%@ pinch at %.2f %.2f %.2f, nearest %@ %.2f m away", sideNames[s], at.x, at.y, at.z, best.map { toolNames[$0.tool] } ?? "-", best?.gap ?? -1)
        if let best, best.gap < Self.gripReach {
            gripTool(d, side: s, tool: best.tool)
            return toolNames[best.tool]
        }
        return closeOnCloth(d, side: s, at: at) > 0 ? "sheet" : nil
    }

    private func gripTool(_ d: UnsafeMutablePointer<mjData>, side s: Int, tool t: Int) {
        let e = grips[s][t], w = wrist[s], b = tool[t]
        let Rw = mat(d, w)
        let data = m.pointee.eq_data + Int(mjNEQDATA) * e
        if toolNames[t] == "sponge" {
            // the ball grip manip.TOOL_HOLD has for the sponge: held at sponge_hold, free to stay flat on the counter while the wrist turns
            let hold = Int(mj_name2id(m, Int32(mjOBJ_SITE.rawValue), "sponge_hold"))
            let point = hold >= 0 ? V3(m.pointee.site_pos[3 * hold], m.pointee.site_pos[3 * hold + 1], m.pointee.site_pos[3 * hold + 2]) : V3(0, 0, 0.02)
            let p = p3(d.pointee.xpos, b) + mat(d, b) * point
            let inHand = Rw.transpose * (p - p3(d.pointee.xpos, w))
            for k in 0..<3 {
                data[k] = inHand[k]
                data[3 + k] = point[k]
            }
        } else {
            // manip.grip_tool with `at`: anchored where the hand touches, with a small torque scale, so it turns in the hand as it would in a pinch. The rigid lock at a
            // 60 cm pillow's middle put its whole lever on a 5 N m wrist: it wouldn't lift.
            let at = p3(d.pointee.site_xpos, site[s])
            let inTool = mat(d, b).transpose * (at - p3(d.pointee.xpos, b))
            let inHand = Rw.transpose * (at - p3(d.pointee.xpos, w))
            var inv = [mjtNum](repeating: 0, count: 4), out = [mjtNum](repeating: 0, count: 4)
            mju_negQuat(&inv, d.pointee.xquat + 4 * w)
            var q = (0..<4).map { d.pointee.xquat[4 * b + $0] }
            mju_mulQuat(&out, &inv, &q)
            for k in 0..<3 {
                data[k] = inTool[k]
                data[3 + k] = inHand[k]
            }
            for k in 0..<4 { data[6 + k] = out[k] }
            data[10] = 0.1
            m.pointee.eq_solref[2 * e] = 0.03
        }
        d.pointee.eq_active[e] = true
    }

    /// manip.Pinch.close: the nearest few cloth points within reach tied to the grasp point, at the offset they have now, so the cloth moves with the hand without jumping.
    private func closeOnCloth(_ d: UnsafeMutablePointer<mjData>, side s: Int, at: V3) -> Int {
        var near: [(Double, Int)] = []
        for (k, b) in sheetBody.enumerated() {
            let dist = simd_length(p3(d.pointee.xpos, b) - at)
            if dist <= Self.clothRadius { near.append((dist, k)) }
        }
        near.sort { $0.0 < $1.0 }
        var got: [Int] = []
        let R = mat(d, wrist[s]).transpose
        let inHand = R * (at - p3(d.pointee.xpos, wrist[s]))
        for (_, k) in near.prefix(Self.pinchMax) {
            let e = pinch[s][k]
            let data = m.pointee.eq_data + Int(mjNEQDATA) * e
            let off = at - p3(d.pointee.xpos, sheetBody[k])
            for i in 0..<3 {
                data[i] = inHand[i]
                data[3 + i] = off[i]
            }
            d.pointee.eq_active[e] = true
            got.append(e)
        }
        held[s] = got
        return got.count
    }
}

/// The G1 in the house, with a person in it: GR00T balances and walks it, the arms get joint targets from IK on its actual pose, as avp/native's Mirror does, and adds what the apartment needs
/// from avp/mac (walk.py's clearance, house.py's grips and hold). Runs on one thread.
final class HouseRobot {
    let m: UnsafeMutablePointer<mjModel>
    let d: UnsafeMutablePointer<mjData>
    let robot: G1Robot
    let ik: ArmIK
    let map: Mapper
    let walker: HouseWalker
    let hands: HouseHands
    let meta: RobotMeta
    let substeps: Int
    private(set) var check: ChoreCheck
    let sheetBodyAdr: Int
    let sheetCount: Int
    private let settled: [Double]
    private let shoulderBody: [Int]
    private let wristBody: [Int]
    private let crumbBody: [Int]
    private let crumbsNames: [String]
    private var routeGoal: SIMD2<Double>?
    private var replans = 0
    private let pillowBody: Int, laundryBody: Int
    private(set) var armQ: [[Double]]
    private(set) var frame: RoomFrame?
    private(set) var frameVersion = 0
    private(set) var time = 0.0
    private(set) var height = standHeight
    private(set) var wristGoal: [V3] = [.zero, .zero]
    private(set) var lastTracked = [false, false]
    private(set) var goingAlone = false
    private(set) var arrived = false
    private(set) var routeRefused = false
    private(set) var separation = 0.0
    private var route: [SIMD2<Double>] = []
    private var routeYaw = 0.0
    private var view = RobotViewMode.inside
    private var pendingAnchor = true
    static let behindM = 1.0
    static let anchorMinEye = 0.8
    static let routeSpeed = 0.6, waypointM = 0.15
    /// Further from it than this and the person has walked through a wall it can't: hands can't be where theirs are, and it's time to bring them back to it.
    static let separatedM = 0.6
    /// In the wrist frame (x along the hand, z to the thumb side): dex5.GRASP, less where a person's thumb and index meet, about 10 cm out, 4 cm to the palm, 3 cm to the thumb.
    static func gripOffset(side: Int) -> V3 {
        let palm = side == 0 ? -1.0 : 1.0
        return V3(0.157 - 0.10, palm * (0.082 - 0.04), 0.022 - 0.03)
    }
    static let holdNPerM = 300.0, holdMaxN = 60.0, holdNmPerRad = 60.0, holdMaxNm = 20.0

    /// What the person sees through: the G1's arms as yours. 1:1, or a person's reach wouldn't be its reach.
    static var geometry: Geometry {
        var g = Geometry()
        g.humanArmM = g.robotArmM
        return g
    }

    init(assets: URL) throws {
        _ = mujocoHandlersInstalled
        let model = try loadMJB(assets.appendingPathComponent("house.mjb"))
        m = model
        d = mj_makeData(model)
        let balance = try Policy(contentsOf: assets.appendingPathComponent("policy_balance.bin"))
        let walk = try Policy(contentsOf: assets.appendingPathComponent("policy_walk.bin"))
        robot = try G1Robot(model: model, balance: balance, walk: walk)
        ik = ArmIK(model)
        map = Mapper(Self.geometry)
        meta = try JSONDecoder().decode(RobotMeta.self, from: Data(contentsOf: assets.appendingPathComponent("robot_meta.json")))
        walker = HouseWalker(clear: try Clearance(data: Data(contentsOf: assets.appendingPathComponent("clearance.bin"))))
        hands = try HouseHands(model, tools: meta.tools)
        check = ChoreCheck(meta)
        substeps = Int((G1Robot.stepDt / model.pointee.opt.timestep).rounded())
        let raw = try Data(contentsOf: assets.appendingPathComponent("settled.bin"))
        guard raw.count == 8 * Int(model.pointee.nq) else {
            throw NSError(domain: "House", code: 4, userInfo: [NSLocalizedDescriptionKey: "settled.bin has \(raw.count / 8) values for \(model.pointee.nq) positions"])
        }
        settled = raw.withUnsafeBytes { p in (0..<(raw.count / 8)).map { p.loadUnaligned(fromByteOffset: 8 * $0, as: Double.self) } }
        func body(_ n: String) -> Int { Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), n)) }
        crumbsNames = (0..<meta.crumbs).map { "crumb\($0)" }
        shoulderBody = sideNames.map { body("\($0)_shoulder_pitch_link") }
        wristBody = sideNames.map { body("\($0)_wrist_yaw_link") }
        crumbBody = (0..<meta.crumbs).map { body("crumb\($0)") }
        pillowBody = body("pillow")
        laundryBody = body("laundry")
        let flex = Int(mj_name2id(model, Int32(mjOBJ_FLEX.rawValue), "sheet"))
        sheetBodyAdr = Int(model.pointee.flex_vertadr[flex])
        sheetCount = Int(model.pointee.flex_vertnum[flex])
        armQ = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 2)
        reset()
    }

    deinit {
        mj_deleteData(d)
        mj_deleteModel(m)
    }

    /// The house as it first lay, the sheet draped, and the robot in the hall.
    func reset() {
        mj_resetData(m, d)
        for i in 0..<Int(m.pointee.nq) { d.pointee.qpos[i] = settled[i] }
        hands.forget()       // mj_resetData has put every equality back as the model has it: grips off, the cloth's own edges on
        stand(x: meta.start.x, y: meta.start.y, yaw: meta.start.yaw)
        check.remember(sheet: sheetPoints(), crumbs: crumbBody.map(position))
        time = 0
    }

    /// Stand it somewhere, as it is everywhere else. Not a physics move: the robot is the only thing that jumps.
    func stand(x: Double, y: Double, yaw: Double) {
        hands.releaseAll(d)
        robot.resetCommands()
        robot.place(d, x: x, y: y, yaw: yaw)
        for s in 0..<2 {
            for k in 0..<20 {
                d.pointee.qpos[robot.handQ[s][k]] = 0
                d.pointee.qvel[robot.handV[s][k]] = 0
            }
            robot.handTarget[s] = [Double](repeating: 0, count: 20)
        }
        mj_forward(m, d)
        armQ = (0..<2).map { s in armMotors[s].map { d.pointee.qpos[robot.qadr[$0]] } }
        height = standHeight
        robot.height = standHeight
        map.forgetPerson()
        walker.routeKeep = nil
        walker.speedLimit = nil
        walker.forget()
        route = []
        goingAlone = false
        arrived = false
        pendingAnchor = true
        clearForces()
    }

    func settle(seconds: Double = 1.0) {
        for _ in 0..<Int(seconds / G1Robot.stepDt) {
            robot.policyStep(d)
            for _ in 0..<substeps {
                robot.applyPD(d)
                mj_step(m, d)
            }
        }
    }

    func basePosition() -> V3 {
        let q = d.pointee.qpos + robot.rootQ
        return V3(q[0], q[1], q[2])
    }

    private func shoulderMid() -> V3 {
        var c = V3.zero
        for s in 0..<2 { c += V3(d.pointee.xpos[3 * shoulderBody[s]], d.pointee.xpos[3 * shoulderBody[s] + 1], d.pointee.xpos[3 * shoulderBody[s] + 2]) / 2 }
        return c
    }

    /// Puts the person where the robot is: the room's frame moved so the house comes to them, and never the other way. Inside: their shoulders on its shoulders, which lifts the house's floor above the
    /// real one by what they're taller than it, so its arms are where theirs are. Behind: the floors together, the robot in front of them.
    private func anchor(head: [Double]) {
        let (center, heading) = map.shoulderCenter(head)
        let yaw = wrapAngle(heading - robot.yaw(d))
        let R = rotz(yaw)
        let base = basePosition()
        switch view {
        case .inside:
            let s = shoulderMid()
            frame = RoomFrame(origin: center - R * s, yaw: yaw)
        case .behind:
            var feet = AR2R * V3(head[0], head[1], head[2]) + rotz(heading) * V3(Self.behindM, 0, 0)
            feet.z = 0
            frame = RoomFrame(origin: feet - R * V3(base.x, base.y, 0), yaw: yaw)
        }
        frameVersion += 1
        pendingAnchor = false
        walker.forget()
    }

    /// The person's half of one 20 ms tick.
    func prepareTick(head: [Double], hands input: [HandInput], controls c: RobotControls) {
        if c.view != view {
            view = c.view
            pendingAnchor = true
        }
        if c.reset {
            reset()
            settle()
        }
        if let j = c.jump {
            stand(x: j.x, y: j.y, yaw: j.yaw)
            settle(seconds: 0.4)
        }
        if c.reanchor {
            pendingAnchor = true
            goingAlone = false
            arrived = false
            route = []
            walker.routeKeep = nil
            walker.speedLimit = nil
            map.forgetPerson()
        }
        if c.cancelWalk {
            goingAlone = false
            arrived = false
            route = []
            walker.routeKeep = nil
            walker.speedLimit = nil
            walker.forget()
        }
        routeRefused = false
        if let to = c.walkTo {
            let base = basePosition()
            if let path = walker.clear.route(from: SIMD2(base.x, base.y), to: to) {
                route = path
                routeGoal = to
                replans = 0
                goingAlone = true
                arrived = false
                walker.forget()
                walker.routeKeep = HouseWalker.routeBodyM
                walker.speedLimit = Self.routeSpeed
                walker.go()
            } else {
                routeRefused = true
            }
        }
        // Not on the first pose of all: in a take, or before the headset's on someone's head, that can be at the floor, and it would put the house there.
        if pendingAnchor || frame == nil {
            if head[1] > Self.anchorMinEye || frame == nil { anchor(head: head) }
            if head[1] <= Self.anchorMinEye { pendingAnchor = true }
        }
        let tg = map.update(head: head, hands: input, dt: G1Robot.stepDt)
        let want = standHeight - min(maxCrouch, tg.crouch)
        let lim = crouchRate * G1Robot.stepDt
        height += min(max(want - height, -lim), lim)
        robot.height = height
        let base = basePosition()
        let at = SIMD2(base.x, base.y)
        let yawNow = robot.yaw(d)
        let v = SIMD2(d.pointee.qvel[robot.rootV], d.pointee.qvel[robot.rootV + 1])
        let f = frame!
        let (center, headingNow) = map.shoulderCenter(head)
        func fromRoom(_ p: V3) -> V3 { rotz(-f.yaw) * (p - f.origin) }
        let centerW = fromRoom(center)
        let personYaw = wrapAngle(map.yaw! - f.yaw)
        let heading = wrapAngle(headingNow - f.yaw)
        let low = (map.topZ ?? center.z) - center.z > HouseWalker.lowM

        if goingAlone {
            robot.cmd = walkRoute(at: at, yaw: yawNow, velocity: v)
        } else if !arrived {
            let person = SIMD2(centerW.x, centerW.y)
            var target = person
            if view == .behind { target += SIMD2(cos(personYaw), sin(personYaw)) * Self.behindM }
            robot.cmd = walker.update(target: target, person: person, low: low, personYaw: personYaw, heading: heading, base: at, velocity: v, yaw: yawNow, dt: G1Robot.stepDt)
        } else {
            robot.cmd = .zero
        }

        // Hands where the person's are in the house, however the body's lagging, inside. Otherwise relative to its body, as Mirror does: walking off on its own, they'd be left behind.
        separation = view == .inside ? simd_length(SIMD2(centerW.x, centerW.y) - at) : 0
        let world = view == .inside && !goingAlone && !arrived && separation < Self.separatedM
        let Rp = rotz(personYaw), robotC = V3(map.g.robotShoulderX, 0, map.g.robotShoulderZ)
        let Rz = rotz(yawNow)
        let frameQ = world ? matToQuatWXYZ(Rp) : matToQuatWXYZ(Rz)
        func place(_ p: V3) -> V3 { world ? centerW + Rp * (p - robotC) : base + Rz * (p - V3(0, 0, 0.793)) }
        var wrists = [(V3, SIMD4<Double>)](), elbows = [V3?]()
        for s in 0..<2 {
            let q = matToQuatWXYZ(tg.wristR[s])
            var a = [frameQ[0], frameQ[1], frameQ[2], frameQ[3]], b = [q[0], q[1], q[2], q[3]], qw = [mjtNum](repeating: 0, count: 4)
            mju_mulQuat(&qw, &a, &b)
            var at = place(tg.wrist[s])
            if world {
                // What's where: its grip, not its wrist, goes where the person's pinch is. A G1's hand is longer than a person's, so wrist on wrist would have it reach past everything by 5 cm.
                at -= Rp * tg.wristR[s] * Self.gripOffset(side: s)
            }
            wrists.append((at, SIMD4(qw[0], qw[1], qw[2], qw[3])))
            elbows.append(tg.elbow[s].map(place))
        }
        if goingAlone {
            // It carries its arms as the policy does: the person's arms aren't steering this, and a hand caught on a door jamb has felled it.
            robot.armActive = false
            armQ = (0..<2).map { s in armMotors[s].map { d.pointee.qpos[robot.qadr[$0]] } }
            for s in 0..<2 { wristGoal[s] = V3(d.pointee.xpos[3 * wristBody[s]], d.pointee.xpos[3 * wristBody[s] + 1], d.pointee.xpos[3 * wristBody[s] + 2]) }
        } else {
            let goal = ik.solve(qpos: d.pointee.qpos, start: armQ, wrists: wrists, elbows: elbows)
            let speed = maxJointSpeed * G1Robot.stepDt
            for s in 0..<2 {
                for i in 0..<7 { armQ[s][i] += min(max(goal[s][i] - armQ[s][i], -speed), speed) }
                robot.armTarget[s] = armQ[s]
                robot.handTarget[s] = fiveFingerPose(side: s, closed: tg.closed[s], curls: tg.curls[s])
                wristGoal[s] = wrists[s].0
            }
            robot.armActive = true
            hands.update(d, closed: tg.closed)
        }
        lastTracked = tg.tracked
        clearForces()
        if !walker.walking && !goingAlone, let hold = walker.anchor {
            // house.hold_at: without it the counter shoved the robot 12 cm back at 25 degrees of tilt, out of reach
            let x = d.pointee.xfrc_applied!
            let pull = SIMD2(hold.x - at.x, hold.y - at.y) * Self.holdNPerM
            let p = robot.pelvis
            x[6 * p] = min(max(pull.x, -Self.holdMaxN), Self.holdMaxN)
            x[6 * p + 1] = min(max(pull.y, -Self.holdMaxN), Self.holdMaxN)
            x[6 * p + 5] = min(max(Self.holdNmPerRad * wrapAngle(hold.yaw - yawNow), -Self.holdMaxNm), Self.holdMaxNm)
        }
        robot.policyStep(d)
    }

    /// Off on its own along the route, then stands and says so: the person is brought to it with a fade, not dragged along.
    private func walkRoute(at: SIMD2<Double>, yaw: Double, velocity: SIMD2<Double>) -> SIMD3<Double> {
        while route.count > 1, simd_length(route[0] - at) < Self.waypointM { route.removeFirst() }
        guard let next = route.first else {
            finishRoute()
            return .zero
        }
        let e = next - at
        if simd_length(e) > HouseWalker.startM { routeYaw = atan2(e.y, e.x) }
        let cmd = walker.update(target: next, person: nil, low: false, personYaw: routeYaw, heading: routeYaw, base: at, velocity: velocity, yaw: yaw, dt: G1Robot.stepDt)
        guard !walker.walking else { return cmd }
        if route.count == 1, simd_length(route[0] - at) < 0.3 {
            finishRoute()
        } else if route.count > 1, simd_length(route[0] - at) < 0.3 {
            route.removeFirst()
            walker.go()
        } else if replans < 3, let goal = routeGoal, let path = walker.clear.route(from: at, to: goal) {
            // it stopped short, on the sway of a step or a hand caught on something: a new line from where it is now
            replans += 1
            route = path
            walker.forget()
            walker.routeKeep = HouseWalker.routeBodyM
            walker.speedLimit = Self.routeSpeed
            walker.go()
        } else {
            finishRoute()
        }
        return cmd
    }

    private func finishRoute() {
        goingAlone = false
        arrived = true
        route = []
        routeGoal = nil
        walker.routeKeep = nil
        walker.speedLimit = nil
        walker.forget()
    }

    /// Stood still by nobody's move: the person walked off, or nothing's holding it. Not a fall.
    func idleTick() {
        clearForces()
        robot.policyStep(d)
    }

    private func clearForces() {
        let x = d.pointee.xfrc_applied!
        for i in 0..<(6 * Int(m.pointee.nbody)) { x[i] = 0 }
    }

    func substep() {
        robot.applyPD(d)
        mj_step(m, d)
    }

    func finishTick() { time += G1Robot.stepDt }

    func tilt() -> Double {
        let zz = d.pointee.xmat[9 * robot.pelvis + 8]
        return acos(min(max(zz, -1), 1)) * 180 / .pi
    }

    func wristBody(_ s: Int) -> Int { wristBody[s] }

    func wristError(_ s: Int) -> Double {
        let p = d.pointee.xpos + 3 * wristBody[s]
        return simd_length(V3(p[0], p[1], p[2]) - wristGoal[s])
    }

    var fell: Bool { d.pointee.qpos[robot.rootQ + 2] < 0.45 }

    /// Up again where it fell if there's room to stand, else where the walk started from clear of things. The house stays as it is.
    func standUp() {
        let base = basePosition()
        let at = SIMD2(base.x, base.y)
        let x = walker.clear.at(at) > 0.2 ? at : SIMD2(meta.start.x, meta.start.y)
        stand(x: x.x, y: x.y, yaw: robot.yaw(d))
    }

    private func position(_ b: Int) -> SIMD3<Double> { SIMD3(d.pointee.xpos[3 * b], d.pointee.xpos[3 * b + 1], d.pointee.xpos[3 * b + 2]) }

    private func sheetPoints() -> [SIMD3<Double>] {
        let x = d.pointee.flexvert_xpos!
        return (0..<sheetCount).map { i in
            let k = sheetBodyAdr + i
            return SIMD3(x[3 * k], x[3 * k + 1], x[3 * k + 2])
        }
    }

    func chores() -> ChoreState {
        check.state(sheet: sheetPoints(), pillow: position(pillowBody), pillowHeld: hands.holding.contains("pillow"), crumbs: crumbBody.map(position), laundry: position(laundryBody), laundryHeld: hands.holding.contains("laundry"))
    }

    var divergences: Int32 {
        withUnsafePointer(to: d.pointee.warning) { p in
            p.withMemoryRebound(to: mjWarningStat.self, capacity: Int(mjNWARNING.rawValue)) { w in
                w[Int(mjWARN_BADQPOS.rawValue)].number + w[Int(mjWARN_BADQVEL.rawValue)].number + w[Int(mjWARN_BADQACC.rawValue)].number
            }
        }
    }
}
