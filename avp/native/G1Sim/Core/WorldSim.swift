import Foundation
import simd

/// Where the person is in relation to the robot. Inside: their eyes where its head is and its hands where theirs are. Behind: it walks ahead of them, copying their arms.
enum PersonView: Equatable { case inside, behind }

/// A robot in a world, with a person: mapper, walking, IK, grips, forces, the policy, the task. Runs on one thread. `prepareTick` then `substeps` of `substep` make up what g1_live's step does in one go, so a caller
/// can spread the physics over the 20 ms. Arms and balance are g1_live.G1Mirror's (g1sim-check replay holds them to it); the person's place and the routes are avp/house_app's HouseRobot, generalised over robots and worlds.
final class WorldSim {
    let m: UnsafeMutablePointer<mjModel>
    let d: UnsafeMutablePointer<mjData>
    let robot: Humanoid
    let ik: ArmIK
    let map: Mapper
    let walker: HouseWalker
    let hands: WorldHands
    let substeps: Int
    let worldInfo: WorldInfo?
    let wristBody: [Int], shoulderBody: [Int]
    private let settledQ: [Double]?
    private(set) var armQ: [[Double]]
    private(set) var time = 0.0
    private(set) var height: Double
    private(set) var wristGoal: [V3] = [.zero, .zero]
    private(set) var wristGoalQuat: [SIMD4<Double>] = [SIMD4(1, 0, 0, 0), SIMD4(1, 0, 0, 0)]
    private(set) var lastClosed = [0.0, 0.0]
    private(set) var lastCrouch = 0.0
    private(set) var lastTracked = [false, false]
    private(set) var maxTilt = 0.0
    private(set) var base0: V3?
    private(set) var frame: RoomFrame?
    private(set) var frameVersion = 0
    private(set) var pushNewtons = 0.0
    private(set) var assistNm = 0.0
    private(set) var assistSeconds = 0.0
    /// Whether "Help it balance" was on at any tick since the last reset: with it go the assist and the pelvis spring. For a recording's meta["realism"].
    private(set) var assistWasOn = false
    private(set) var arrived = false
    private(set) var routeRefused = false
    var crouch = true
    var waving: Bool { waveLeft > 0 }
    /// How far ahead of the person, in Behind. A tour (no robot shown) sets 0: the person stands where it does, at the spawn, not a metre behind it.
    var ahead = 1.1
    var shoveNewtons = 200.0, shoveSeconds = 0.2      // a visible stagger: 12 of 12 stay up, 22 deg. 300 N fells it 5 times in 12
    let touchSpringNPerM = 900.0, touchDamperNsPerM = 60.0, touchMaxN = 150.0
    /// An invisible hand on the pelvis past this lean: it's what stops a fall the policy would have lost. Off for recording data that claims to be the robot's own balance: meta.json says how long it worked.
    static let assistFromDeg = 14.0, assistNmPerRad = 450.0, assistNmsPerRad = 35.0, assistMaxNm = 90.0
    let armEaseSeconds = 2.0

    /// rad/s on the arms' targets, and rad/s^2 (infinity: none, as g1_live's). A person can outrun the arm, and the robot should lag and not jerk.
    var armSpeedLimit = maxJointSpeed
    var armAccelLimit = Double.infinity
    /// For the app. 40 costs at most 0.6 cm of wrist p95 on a real take; 10 costs 4.5.
    static let gentleArmAccel = 40.0
    private var armV: [[Double]] = []
    var holdSpring = true
    static let holdMaxTiltDeg = 6.0

    private var view = PersonView.behind
    private var pendingAnchor = true
    private var mode = WalkMode.off
    private var waveLeft = 0.0
    private var wavedLastTick = false
    private var armEase = 1.0
    private var armsHeld = false
    private var handSeen = [false, false]
    /// Inside, how far apart the person's shoulders and its own may be before the hands stop going where the person's are in the world, and fully by.
    static var handsNearM = 0.4, handsFarM = 0.6
    /// 0: the hands' targets in the world, 1: on its own body. For checks.
    private(set) var bodyFrameShare = 1.0
    private var shoveLeft = 0.0
    private var shoveForce = V3.zero
    private var torso = -1
    private var touchBodies: [(Int, Double)] = []
    private var lastHand: [V3?] = [nil, nil]
    private var route: [V2] = []
    private var routeGoal: V2?
    private var routeYaw = 0.0
    private var replans = 0
    private(set) var goingAlone = false
    private var stayAt: V2?
    private var offset: V2?
    private var anchorYaw = 0.0
    private var lastNeck: V2?
    private var personSpeed = 0.0
    private var aheadOnEntry = false
    static let maxPersonSpeed = 4.0                 // m/s: faster than that, the app was suspended, or tracking came back somewhere else
    static let recentreRad = 40 * Double.pi / 180, recentreWalkingRad = 10 * Double.pi / 180

    /// model: a compiled .mjb with this robot in it. clearance: where it can walk; nil is an open floor.
    init(model url: URL, robotFolder: URL, world: WorldInfo? = nil, clearance: Clearance? = nil, settled: [Double]? = nil) throws {
        _ = mujocoHandlersInstalled
        let model = try loadMJB(url)
        m = model
        d = mj_makeData(model)
        let def = try RobotDefinition.load(robotFolder)
        robot = try Humanoid(model: model, definition: def, folder: robotFolder)
        ik = ArmIK(model, jointNames: def.armJointNames, rest: def.armRestLeft, mirror: def.armMirror)
        if let w = def.ikRotW { ik.rotWeight = w }
        if let w = def.ikPostureW { ik.postureWeight = w }
        var g = Geometry()
        g.robotShoulderZ = def.geometry.shoulderZ
        g.robotShoulderX = def.geometry.shoulderX
        g.robotArmM = def.geometry.armM
        g.robotForearmM = def.geometry.forearmM
        map = Mapper(g)
        walker = HouseWalker(clear: clearance ?? Self.openFloor())
        worldInfo = world
        hands = WorldHands(model, movables: world?.movables ?? [])
        substeps = Int((Humanoid.stepDt / model.pointee.opt.timestep).rounded())
        wristBody = sideNames.map { Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), "\($0)_wrist_yaw_link")) }
        shoulderBody = sideNames.map { Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), "\($0)_shoulder_pitch_link")) }
        armQ = def.armMotors.map { [Double](repeating: 0, count: $0.count) }
        height = def.standHeight
        settledQ = settled
        torso = Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), "torso_link"))
        // where a hand counts as touching it: round each part's centre of mass, about its size
        for (name, radius) in [("torso_link", 0.18), ("pelvis", 0.14), ("left_hip_yaw_link", 0.1), ("right_hip_yaw_link", 0.1), ("left_knee_link", 0.09), ("right_knee_link", 0.09),
                               ("left_shoulder_yaw_link", 0.08), ("right_shoulder_yaw_link", 0.08), ("left_elbow_link", 0.07), ("right_elbow_link", 0.07)] {
            let b = Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), name))
            if b >= 0 { touchBodies.append((b, radius)) }
        }
        reset()
        if let tc = robot.def.footTimeconst { setFootContact(timeconst: tc) }
    }

    deinit {
        mj_deleteData(d)
        mj_deleteModel(m)
    }

    /// Everywhere reaches everywhere.
    private static func openFloor() -> Clearance {
        let n = 400
        return Clearance(lo: SIMD2(-40, -40), cell: 0.2, nx: n, ny: n, grid: [UInt16](repeating: 60000, count: n * n))
    }

    /// Rubber on a floor, for the app: Menagerie's 0.6 lets a loaded sole skate at up to 11 cm/s at a walk (p95), 1.2 at 7. Twice that is worse again. The rest is the policy's gait.
    /// Left out of the replays against Python, whose model is Menagerie's. The feet's contact priority means the floor's friction doesn't count.
    /// How contact is solved: MuJoCo's defaults (a pyramidal cone, impratio 1) let a loaded sole creep. For checks: env GRIP_CONE=elliptic, GRIP_IMPRATIO, GRIP_NOSLIP.
    func setContactModel(elliptic: Bool, impratio: Double, noslip: Int) {
        m.pointee.opt.cone = Int32(elliptic ? mjCONE_ELLIPTIC.rawValue : mjCONE_PYRAMIDAL.rawValue)
        m.pointee.opt.impratio = impratio
        m.pointee.opt.noslip_iterations = Int32(noslip)
    }

    /// Stiffer contact at the soles only: a contact's solref is the pair's, from either geom (the larger time constant), so the floor's stays and the soles'
    /// stiffen only where MuJoCo takes the mix of the two. For checks first: FOOT_SOLREF.
    func setFootContact(timeconst: Double) {
        for name in ["left_ankle_roll_link", "right_ankle_roll_link", "left_ankle_link", "right_ankle_link"] {
            let b = mj_name2id(m, Int32(mjOBJ_BODY.rawValue), name)
            for g in 0..<Int(m.pointee.ngeom) where m.pointee.geom_bodyid[g] == b {
                m.pointee.geom_solref[2 * g] = timeconst
                m.pointee.geom_solmix[g] = 1000      // this geom's solref wins the pair's mix
            }
        }
    }

    func setFootFriction(_ mu: Double) {
        for name in ["left_ankle_roll_link", "right_ankle_roll_link", "left_ankle_link", "right_ankle_link"] {
            let b = mj_name2id(m, Int32(mjOBJ_BODY.rawValue), name)
            for g in 0..<Int(m.pointee.ngeom) where m.pointee.geom_bodyid[g] == b { m.pointee.geom_friction[3 * g] = mu }
        }
    }

    /// The world as it first lay, and the robot where it began.
    func reset() {
        mj_resetData(m, d)
        if let settledQ, settledQ.count == Int(m.pointee.nq) { for i in 0..<settledQ.count { d.pointee.qpos[i] = settledQ[i] } }
        for e in 0..<Int(m.pointee.neq) { d.pointee.eq_active[e] = m.pointee.eq_active0[e] }
        hands.forget()
        // and the person as the mapper last saw them: a task's Again started from where the last attempt's hands and heading left off (g1sim-check again)
        map.forgetPerson()
        let spawn = worldInfo?.spawns.first
        stand(x: spawn?.x ?? 0, y: spawn?.y ?? 0, yaw: spawn?.yaw ?? 0, floor: spawn.flatMap { s in s.floor.flatMap { worldInfo?.floors[$0].z } } ?? 0)
        time = 0
        maxTilt = 0
        assistWasOn = false
        assistSeconds = 0       // per attempt: a task starts with a reset, and a recording carries this as its own
    }

    /// Stand it somewhere, as everything else is. Not a physics move: the robot is the only thing that jumps.
    func stand(x: Double, y: Double, yaw: Double, floor: Double = 0) {
        hands.releaseAll(d)
        robot.resetCommands()
        robot.place(d, x: x, y: y, yaw: yaw, floor: floor)
        mj_forward(m, d)
        armQ = (0..<2).map { s in robot.def.armMotors[s].map { d.pointee.qpos[robot.qadr[$0]] } }
        armV = armQ.map { $0.map { _ in 0 } }
        height = robot.def.standHeight
        robot.height = height
        map.topZ = nil
        walker.routeKeep = nil
        walker.forget()
        route = []
        routeGoal = nil
        goingAlone = false
        arrived = false
        stayAt = nil
        offset = nil
        lastNeck = nil
        pendingAnchor = true
        waveLeft = 0
        shoveLeft = 0
        armsHeld = false
        lastHand = [nil, nil]
        clearForces()
        handSeen = [false, false]
        if worldInfo != nil { putArmsDown() }
    }

    /// Arms down at its sides from the first tick, in a world, as TaskMirror starts them. The model's zero pose has the forearms out ahead, and a spawn beside a counter is close enough that
    /// the hands start inside it, among what's on it: a task's things were on the floor before anyone had moved, and crumbs had cleared themselves.
    private func putArmsDown() {
        let yaw = robot.yaw(d), Rz = rotz(yaw)
        let drop = min(0.3, robot.def.geometry.armM * 0.8)
        let qz = matToQuatWXYZ(Rz)
        // the wrist's own x along the forearm, pointing down: a quarter turn about y
        var a = [qz[0], qz[1], qz[2], qz[3]], b: [mjtNum] = [0.70710678, 0, 0.70710678, 0], q = [mjtNum](repeating: 0, count: 4)
        mju_mulQuat(&q, &a, &b)
        let wrists = (0..<2).map { s -> (V3, SIMD4<Double>) in
            (position(shoulderBody[s]) + Rz * V3(0, s == 0 ? 0.05 : -0.05, -drop), SIMD4(q[0], q[1], q[2], q[3]))
        }
        let keep = ik.iterations
        ik.iterations = 60
        armQ = ik.solve(qpos: d.pointee.qpos, start: armQ, wrists: wrists, elbows: [nil, nil])
        ik.iterations = keep
        for s in 0..<2 {
            for (k, i) in robot.def.armMotors[s].enumerated() { d.pointee.qpos[robot.qadr[i]] = armQ[s][k] }
            robot.armTarget[s] = armQ[s]
            wristGoal[s] = wrists[s].0
        }
        robot.armActive = true
        armsHeld = true
        mj_forward(m, d)
    }

    func settle(seconds: Double = 1.0) {
        for _ in 0..<Int(seconds / Humanoid.stepDt) {
            robot.policyStep(d)
            for _ in 0..<substeps { substep() }
        }
        base0 = basePosition()
    }

    func basePosition() -> V3 {
        let q = d.pointee.qpos + robot.rootQ
        return V3(q[0], q[1], q[2])
    }

    private func position(_ b: Int) -> V3 { V3(d.pointee.xpos[3 * b], d.pointee.xpos[3 * b + 1], d.pointee.xpos[3 * b + 2]) }

    /// The person's place in the room's frame: HouseRobot.anchor. Inside: their shoulders on its shoulders, which lifts the world above the real floor by what they're taller than it, so its arms are where theirs are.
    /// Behind: the floors together, the robot in front of them, facing the way they face.
    func place(head: [Double]) {
        let (center, heading) = map.shoulderCenter(head)
        let yaw = wrapAngle(heading - robot.yaw(d))
        let R = rotz(yaw)
        let base = basePosition()
        switch view {
        case .inside:
            let s = (position(shoulderBody[0]) + position(shoulderBody[1])) / 2
            frame = RoomFrame(origin: center - R * s, yaw: yaw)
        case .behind:
            // The person stands `ahead` behind it, unless that's in a wall or outside: then as far back as there's floor clear for them, down to beside it.
            // A jump to a room's spot by a wall otherwise put them outside, looking in through a window (ux-mac saw it on the Mac).
            let yawR = robot.yaw(d)
            var lead = ahead
            if worldInfo != nil, ahead > 0 {
                lead = [ahead, 0.8, 0.6, 0.4, 0.25].first { a in
                    let p = V2(base.x - cos(yawR) * a, base.y - sin(yawR) * a)
                    return walker.clear.at(p) >= 0.25 && inAnyRoom(p)
                } ?? 0
            }
            var feet = AR2R * V3(head[0], head[1], head[2]) + rotz(heading) * V3(lead, 0, 0)
            feet.z = 0
            frame = RoomFrame(origin: feet - R * V3(base.x, base.y, 0), yaw: yaw)
        }
        frameVersion += 1
        pendingAnchor = false
        walker.forget()
        offset = nil
        lastNeck = nil
    }

    /// A replay's start: the room's frame as it was then. For checks.
    func setFrame(_ f: RoomFrame) {
        frame = f
        frameVersion += 1
        pendingAnchor = false
    }

    /// Inside one of the world's rooms, by its outline: the clearance grid alone says the garden is open floor.
    private func inAnyRoom(_ p: V2) -> Bool {
        guard let rooms = worldInfo?.rooms, !rooms.isEmpty else { return true }
        return rooms.contains { r in
            let poly = r.polygon
            guard poly.count >= 3 else { return false }
            var inside = false
            var j = poly.count - 1
            for i in 0..<poly.count {
                let (xi, yi, xj, yj) = (poly[i][0], poly[i][1], poly[j][0], poly[j][1])
                if (yi > p.y) != (yj > p.y), p.x < (xj - xi) * (p.y - yi) / (yj - yi) + xi { inside.toggle() }
                j = i
            }
            return inside
        }
    }

    /// After a fall: up again where it is, and everything else as it lies. A task goes on.
    func standAgain() {
        let b = basePosition()
        stand(x: b.x, y: b.y, yaw: robot.yaw(d))
    }

    /// The person is brought back to the robot wherever it got to, with a fade in the app: its frame moved, not it.
    func placeHere(head: [Double]) {
        pendingAnchor = true
        arrived = false
        goingAlone = false
        route = []
        walker.routeKeep = nil
        stayAt = nil
        map.forgetPerson()
    }

    /// Stand, nobody driving: the policy's half of a tick.
    func prepareIdleTick() {
        clearForces()
        robot.cmd = .zero
        robot.policyStep(d)
    }

    /// Off along a route by itself, through the doors: `walker.clear.route`. False if there's no way there.
    @discardableResult
    func send(to p: V2) -> Bool {
        let base = basePosition()
        routeRefused = false
        guard let path = walker.clear.route(from: V2(base.x, base.y), to: p) else {
            routeRefused = true
            return false
        }
        route = path
        routeGoal = p
        replans = 0
        goingAlone = true
        arrived = false
        walker.forget()
        walker.routeKeep = HouseWalker.routeBodyM
        walker.go()
        return true
    }

    private func walkRoute(at: V2, yaw: Double, velocity: V2) -> SIMD3<Double> {
        while route.count > 1, simd_length(route[0] - at) < 0.25 { route.removeFirst() }
        guard let next = route.first else {
            finishRoute()
            return .zero
        }
        let e = next - at
        if simd_length(e) > HouseWalker.startM { routeYaw = atan2(e.y, e.x) }
        let cmd = walker.update(target: next, person: nil, low: false, personYaw: routeYaw, heading: routeYaw, base: at, velocity: velocity, yaw: yaw, dt: Humanoid.stepDt)
        guard !walker.walking else { return cmd }
        if route.count == 1, simd_length(route[0] - at) < 0.3 {
            finishRoute()
        } else if route.count > 1, simd_length(route[0] - at) < 0.3 {
            route.removeFirst()
            walker.go()
        } else if replans < 3, let goal = routeGoal, let path = walker.clear.route(from: at, to: goal) {
            replans += 1      // it stopped short, on the sway of a step or a hand caught on something: a new line from where it is now
            route = path
            walker.forget()
            walker.routeKeep = HouseWalker.routeBodyM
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
        stayAt = nil
        walker.routeKeep = nil
        walker.forget()
    }

    /// The person's half of one 20 ms tick, as g1_live.step: mapper, crouch, walk, IK, arm and hand targets, grips, the forces the person is applying, then the policy.
    func prepareTick(head: [Double], hands input: [HandInput], controls c: ControlState = ControlState(copyArms: true, mode: .off), skill: SkillTargets? = nil) {
        if c.view != view {
            view = c.view
            pendingAnchor = true
            map.g.humanArmM = view == .inside ? map.g.robotArmM : Geometry().humanArmM      // inside, 1:1, or a person's reach wouldn't be its reach
        }
        if c.mode != mode {
            if c.mode == .follow, mode != .off { aheadOnEntry = true }
            goingAlone = goingAlone && c.mode != .follow
            arrived = false
            stayAt = nil
            walker.routeKeep = goingAlone ? HouseWalker.routeBodyM : nil
            walker.forget()
            offset = nil
            mode = c.mode
        }
        if pendingAnchor || frame == nil { place(head: head) }
        let tg0 = map.update(head: head, hands: input, dt: Humanoid.stepDt)
        if crouch && c.copyArms {
            let want = robot.def.standHeight - min(robot.def.maxCrouch, tg0.crouch)
            let lim = crouchRate * Humanoid.stepDt
            height += min(max(want - height, -lim), lim)
            robot.height = height
        }
        let base = basePosition()
        let at = V2(base.x, base.y)
        let yawNow = robot.yaw(d)
        let f = frame!
        let (center, headingNow) = map.shoulderCenter(head)
        let neckM = f.fromARKit(AR2R.transpose * map.neck(head))
        let centerM = f.fromARKit(AR2R.transpose * center)
        let personAt = V2(centerM.x, centerM.y)
        let personYaw = wrapAngle(map.yaw! - f.yaw)
        let heading = wrapAngle(headingNow - f.yaw)
        let low = (map.topZ ?? center.z) - center.z > HouseWalker.lowM
        let v = V2(d.pointee.qvel[robot.rootV], d.pointee.qvel[robot.rootV + 1])
        routeRefused = false
        if c.comeHere {
            let spot = V2(neckM.x, neckM.y) + V2(cos(personYaw), sin(personYaw)) * (ahead * 0.7)
            send(to: spot)
        }
        if let target = c.sendTo {
            let p = f.fromARKit(target)
            send(to: V2(p.x, p.y))
        }
        robot.cmd = mode == .off && !goingAlone ? .zero : walkCommand(c, at: at, yawNow: yawNow, v: v, neck: V2(neckM.x, neckM.y), person: personAt, personYaw: personYaw, heading: heading, low: low)
        // robot.json's own walking limits: the walker's are a G1's (up to 1 m/s on a route), and a locomotion's own command range was the only other bound (robots found it)
        let w = robot.def.walk
        robot.cmd = SIMD3(min(max(robot.cmd.x, -w.back), w.forward), min(max(robot.cmd.y, -w.side), w.side), min(max(robot.cmd.z, -w.turn), w.turn))

        if c.wave { waveLeft = 3.0 }
        let waving = waveLeft > 0
        if wavedLastTick && !waving && !c.copyArms {     // nobody's arms to go back to: down again, not held up in the air
            robot.armActive = false
            armsHeld = false
            armQ = (0..<2).map { s in robot.def.armMotors[s].map { d.pointee.qpos[robot.qadr[$0]] } }
        }
        wavedLastTick = waving
        if robot.armsLoco != nil {
            // a robot with two nets (the R1 AIR): its own drives the arms too, the arms net only while someone's arms are copied or it waves
            let arms = c.copyArms || waving || skill != nil
            if arms && !robot.onArmsNet {
                // its own net had the arms: copy from where they are, gently
                armQ = (0..<2).map { s in robot.def.armMotors[s].map { d.pointee.qpos[robot.qadr[$0]] } }
                armV = armQ.map { $0.map { _ in 0 } }
                armEase = 0
            }
            robot.useArmsNet(arms, d)
            if !arms {
                robot.armActive = false
                armsHeld = false
            }
        }
        if let skill {
            let wrists = (0..<2).map { (skill.positions[$0], skill.rotations[$0]) }
            let want = ik.solve(qpos: d.pointee.qpos, start: armQ, wrists: wrists, elbows: [nil, nil])
            applyArmTargets(want)
            for s in 0..<2 {
                robot.handTarget[s] = robot.handPose(side: s, closed: skill.closed[s], curls: nil)
                wristGoal[s] = wrists[s].0
                wristGoalQuat[s] = wrists[s].1
            }
            lastClosed = skill.closed
            lastTracked = [false, false]
            robot.armActive = true
            armsHeld = true
            hands.update(d, closed: skill.closed)
        } else if c.copyArms || waving {
            var tg = c.facing ? tg0.mirrored() : tg0
            if waving {
                addWave(&tg)
                waveLeft -= Humanoid.stepDt
            }
            // Inside and with them: hands where the person's are in the world, however the body's lagging. Otherwise relative to its body, Mapper's frame being the robot's feet at the origin, pelvis at the model's height.
            let world = view == .inside && mode == .follow && !goingAlone
            let Rp = rotz(personYaw), Rz = rotz(yawNow)
            let robotC = V3(map.g.robotShoulderX, 0, map.g.robotShoulderZ)
            let pelvisZ = robot.def.geometry.pelvisZ
            // ...but only while the body's with them. Walking, it lags; stuck on furniture, the person walks on: the hands' targets in the world end up a metre or two off,
            // the arms throw themselves at them, and that's what tipped the headset's H1-2 over (19:11). Once the person's shoulders are `handsNearM` from its own, the hands
            // go over to its own body's frame, all of it by `handsFarM`: where the person's hands are relative to themselves.
            // Tried on the Mac (g1sim-check fall on that record, fuzz inside, the scripted person's 40 tasks): 0.15 to 0.35 m kept the H1-2 up best (2 falls in 100)
            // but cost the scripted person tasks (8 of 40, 15 with no switch); a hand's distance past its reach instead let the fall through or cost as much. 0.4 to 0.6:
            // the fall replay stands, 6 in 100, 11 of 40.
            let shoulders = (position(shoulderBody[0]) + position(shoulderBody[1])) / 2
            let apart = simd_length(V2(centerM.x - shoulders.x, centerM.y - shoulders.y))
            let onBody = world ? min(max((apart - Self.handsNearM) / (Self.handsFarM - Self.handsNearM), 0), 1) : 1
            bodyFrameShare = onBody
            let qzBody = matToQuatWXYZ(Rz), qzWorld = matToQuatWXYZ(Rp)
            let qzMix = simd_slerp(simd_quatd(ix: qzWorld[1], iy: qzWorld[2], iz: qzWorld[3], r: qzWorld[0]), simd_quatd(ix: qzBody[1], iy: qzBody[2], iz: qzBody[3], r: qzBody[0]), onBody)
            let qz = [qzMix.real, qzMix.imag.x, qzMix.imag.y, qzMix.imag.z]
            func placed(_ p: V3) -> V3 {
                let w = centerM + Rp * (p - robotC), b = base + Rz * (p - V3(0, 0, pelvisZ))
                return w + (b - w) * onBody
            }
            var wrists = [(V3, SIMD4<Double>)]()
            var elbows = [V3?]()
            for s in 0..<2 {
                let q = matToQuatWXYZ(tg.wristR[s])
                var a = [qz[0], qz[1], qz[2], qz[3]], b = [q[0], q[1], q[2], q[3]], qw = [mjtNum](repeating: 0, count: 4)
                mju_mulQuat(&qw, &a, &b)
                wrists.append((placed(tg.wrist[s]), SIMD4(qw[0], qw[1], qw[2], qw[3])))
                elbows.append(tg.elbow[s].map(placed))
            }
            var want = ik.solve(qpos: d.pointee.qpos, start: armQ, wrists: wrists, elbows: elbows)
            // In a world an arm stays down until its hand has been seen: the mapper's waiting pose has the forearm out ahead, into whatever a spawn is beside.
            if worldInfo != nil {
                for s in 0..<2 {
                    if tg.tracked[s] || waving { handSeen[s] = true }
                    if !handSeen[s] { want[s] = armQ[s] }
                }
            }
            // after standing up again: gently at first, rather than whipping both arms up at full speed on a robot that's only just found its feet
            applyArmTargets(want)
            for s in 0..<2 {
                robot.handTarget[s] = robot.handPose(side: s, closed: tg.closed[s], curls: tg.curls[s])
                wristGoal[s] = wrists[s].0
                wristGoalQuat[s] = wrists[s].1
            }
            lastClosed = tg.closed
            lastCrouch = tg.crouch
            lastTracked = tg.tracked
            robot.armActive = true
            armsHeld = true
            if c.copyArms { hands.update(d, closed: c.facing ? [tg0.closed[1], tg0.closed[0]] : tg0.closed) }
        }
        applyForces(c, hands: input)
        robot.policyStep(d)
    }

    private func applyArmTargets(_ want: [[Double]]) {
        armEase = min(1, armEase + Humanoid.stepDt / armEaseSeconds)
        let lim = armSpeedLimit * Humanoid.stepDt * armEase
        let dv = armAccelLimit * Humanoid.stepDt
        for s in 0..<2 {
            for i in 0..<armQ[s].count {
                var step = min(max(want[s][i] - armQ[s][i], -lim), lim)
                if dv < .infinity {
                    let v = step / Humanoid.stepDt
                    let stoppable = (2 * armAccelLimit * abs(want[s][i] - armQ[s][i])).squareRoot()
                    let limited = min(max(min(max(v, -stoppable), stoppable), armV[s][i] - dv), armV[s][i] + dv)
                    step = limited * Humanoid.stepDt
                    armV[s][i] = limited
                }
                armQ[s][i] += step
            }
            robot.armTarget[s] = armQ[s]
        }
    }

    func skillTargets() -> SkillTargets {
        let rotations = wristBody.map { body -> SIMD4<Double> in
            let q = d.pointee.xquat! + 4 * body
            return SIMD4(q[0], q[1], q[2], q[3])
        }
        return SkillTargets(positions: [wristWorld(0), wristWorld(1)], rotations: rotations, closed: [0, 0])
    }

    func prepareSkill() {
        finishRoute()
        waveLeft = 0
        wavedLastTick = false
        robot.cmd = .zero
        releaseSkill()
        easeArmsIn()
    }

    func releaseSkill() {
        hands.releaseAll(d)
        lastClosed = [0, 0]
        for s in 0..<2 { robot.handTarget[s] = robot.handPose(side: s, closed: 0, curls: nil) }
    }

    /// What the walker's asked for, by mode.
    private func walkCommand(_ c: ControlState, at: V2, yawNow: Double, v: V2, neck: V2, person: V2, personYaw: Double, heading: Double, low: Bool) -> SIMD3<Double> {
        if goingAlone { return walkRoute(at: at, yaw: yawNow, velocity: v) }
        // Nobody moves that fast: don't chase it at full speed.
        var jumped = false
        if let l = lastNeck {
            let moved = simd_length(neck - l)
            personSpeed += (moved / Humanoid.stepDt - personSpeed) * min(1, Humanoid.stepDt / 0.25)
            if moved > Self.maxPersonSpeed * Humanoid.stepDt {
                jumped = true
                personSpeed = 0
                if mode == .follow, view == .behind { aheadOnEntry = true }
            }
        }
        lastNeck = neck
        let toPerson = neck - at
        let wantHeading = c.facing ? atan2(toPerson.y, toPerson.x) : heading
        let turning = c.facing ? wantHeading : personYaw
        switch mode {
        case .follow:
            var target = person
            if view == .behind {
                if aheadOnEntry {
                    offset = V2(cos(personYaw), sin(personYaw)) * ahead
                    anchorYaw = personYaw
                    aheadOnEntry = false
                    walker.go()
                }
                if offset == nil {
                    offset = at - neck
                    anchorYaw = personYaw
                }
                // taken round to stay in front when they turn: at once while they're walking, and only for a real turn when they're standing, as a glance doesn't reach this
                let delta = wrapAngle(personYaw - anchorYaw)
                if abs(delta) > (personSpeed > 0.2 ? Self.recentreWalkingRad : Self.recentreRad) {
                    let co = cos(delta), si = sin(delta), o = offset!
                    offset = V2(co * o.x - si * o.y, si * o.x + co * o.y)
                    anchorYaw = personYaw
                }
                target = neck + offset!
            }
            return walker.update(target: target, person: jumped ? nil : person, low: low, personYaw: turning, heading: wantHeading, base: at, velocity: v, yaw: yawNow, dt: Humanoid.stepDt)
        case .stay, .send:
            if stayAt == nil { stayAt = at }
            return walker.update(target: stayAt!, person: nil, low: false, personYaw: c.facing ? wantHeading : yawNow, heading: c.facing ? wantHeading : yawNow, base: at, velocity: v, yaw: yawNow, dt: Humanoid.stepDt)
        case .off:
            return .zero
        }
    }

    /// A raised right hand, palm forward, swaying from the wrist out, over whatever the person's doing with that arm.
    private func addWave(_ tg: inout Targets) {
        let t = 3.0 - waveLeft
        let g = robot.def.geometry
        tg.wrist[1] = V3(0.14, -0.27 + 0.07 * sin(t * 2 * .pi * 1.3), g.shoulderZ + 0.115)
        tg.wristR[1] = M3(columns: (V3(0, 0, 1), V3(1, 0, 0), V3(0, 1, 0)))
        tg.elbow[1] = nil
        tg.closed[1] = 0
        tg.curls[1] = [Double](repeating: 0, count: 5)
    }

    private func clearForces() {
        let x = d.pointee.xfrc_applied!
        for i in 0..<(6 * Int(m.pointee.nbody)) { x[i] = 0 }
    }

    /// Real force on the real model: a shove, a person's hand where the robot is, and if it's on, the assist.
    private func applyForces(_ c: ControlState, hands: [HandInput]) {
        clearForces()
        if c.assist { assistWasOn = true }
        let x = d.pointee.xfrc_applied!
        // what a person is doing to it: walker.anchor's soft spring (house.hold_at) keeps a robot with its hands in the furniture from being shoved out of reach
        // Let go if it's stumbling: 60 N at the pelvis against a robot trying to catch itself is what tips it over (t32_101's laundry: the same reach falls with it, stands without).
        // Part of the help a real robot doesn't have: off with the assist, as training's spring_off.
        if holdSpring, c.assist, view == .inside, !walker.walking, !goingAlone, tilt() < Self.holdMaxTiltDeg, let hold = walker.anchor {
            let at = basePosition()
            let p = robot.pelvis
            x[6 * p] = min(max((hold.x - at.x) * 300, -60), 60)
            x[6 * p + 1] = min(max((hold.y - at.y) * 300, -60), 60)
            x[6 * p + 5] = min(max(60 * wrapAngle(hold.yaw - robot.yaw(d)), -20), 20)
        }
        if c.shove {
            shoveLeft = shoveSeconds
            let a = Double.random(in: 0..<(2 * .pi))
            shoveForce = V3(shoveNewtons * cos(a), shoveNewtons * sin(a), 0)
        }
        if let n = c.shoveWith { shoveForce = n; shoveLeft = shoveSeconds }
        if shoveLeft > 0 {
            let pushed = torso >= 0 ? torso : robot.pelvis      // an H1 has no joint at its waist: its upper body is the pelvis
            for k in 0..<3 { x[6 * pushed + k] += shoveForce[k] }
            shoveLeft -= Humanoid.stepDt
        }
        pushNewtons = 0
        if c.touch, let f = frame {
            for s in 0..<2 where s < hands.count {
                guard hands[s].tracked, let pose = hands[s].pose else { lastHand[s] = nil; continue }
                let hand = f.fromARKit(pose.position(J.middleKnuckle))
                let speed = lastHand[s].map { (hand - $0) / Humanoid.stepDt } ?? .zero
                lastHand[s] = hand
                for (b, radius) in touchBodies {
                    let at = d.pointee.xipos + 3 * b
                    let away = V3(at[0], at[1], at[2]) - hand
                    let dist = simd_length(away)
                    guard dist < radius else { continue }
                    let push = simd_length(speed) > 0.15 ? simd_normalize(speed) : unit(away)
                    let force = min(touchMaxN, touchSpringNPerM * (radius - dist) + touchDamperNsPerM * max(simd_dot(speed, push), 0))
                    for k in 0..<3 { x[6 * b + k] += push[k] * force }
                    pushNewtons = max(pushNewtons, force)
                }
            }
        }
        assistNm = 0
        if c.assist {
            let p = robot.pelvis
            let xm = d.pointee.xmat + 9 * p
            let up = V3(xm[2], xm[5], xm[8])
            let lean = acos(min(max(up.z, -1), 1))
            let from = Self.assistFromDeg * .pi / 180
            if lean > from {
                let axis = simd_cross(up, V3(0, 0, 1))
                if simd_length(axis) > 1e-4 {
                    let w = V3(d.pointee.cvel[6 * p], d.pointee.cvel[6 * p + 1], d.pointee.cvel[6 * p + 2])
                    let dir = simd_normalize(axis)
                    let tau = min(Self.assistMaxNm, Self.assistNmPerRad * (lean - from)) - Self.assistNmsPerRad * simd_dot(w, dir)
                    let clamped = max(tau, 0)
                    for k in 0..<3 { x[6 * p + 3 + k] += dir[k] * clamped }
                    assistNm = clamped
                    assistSeconds += Humanoid.stepDt
                }
            }
        }
    }

    /// Standing up again: the arms come back slowly (prepareTick).
    func easeArmsIn() { armEase = 0.1 }

    /// What's touching what, leaving out the soles on the floor: for working out afterwards why it went over.
    func contactPairs() -> [String] {
        let floor = mj_name2id(m, Int32(mjOBJ_GEOM.rawValue), "floor")
        func name(_ g: Int32) -> String {
            if g == floor { return "floor" }
            let b = m.pointee.geom_bodyid[Int(g)]
            return mj_id2name(m, Int32(mjOBJ_BODY.rawValue), b).map { String(cString: $0) } ?? "\(b)"
        }
        var pairs = Set<String>()
        for i in 0..<Int(d.pointee.ncon) {
            let c = d.pointee.contact[i]
            let a = name(c.geom.0), b = name(c.geom.1)
            if (a == "floor" && b.contains("ankle_roll")) || (b == "floor" && a.contains("ankle_roll")) { continue }
            pairs.insert([a, b].sorted().joined(separator: " + "))
        }
        return pairs.sorted()
    }

    /// Where its wrist is in the world, for checks.
    func wristWorld(_ side: Int) -> V3 {
        let x = d.pointee.xpos! + 3 * wristBody[side]
        return V3(x[0], x[1], x[2])
    }

    func substep() {
        if robot.def.isMime {
            mimeSubstep()
            return
        }
        robot.applyPD(d)
        mj_step(m, d)
    }

    /// A puppet: the base moves as commanded, the arms go where they're told, and nothing holds it up or could knock it down.
    private func mimeSubstep() {
        let dt = m.pointee.opt.timestep
        let q = d.pointee.qpos!, v = d.pointee.qvel!
        let yaw = robot.yaw(d)
        q[robot.rootQ] += (cos(yaw) * robot.cmd.x - sin(yaw) * robot.cmd.y) * dt
        q[robot.rootQ + 1] += (sin(yaw) * robot.cmd.x + cos(yaw) * robot.cmd.y) * dt
        q[robot.rootQ + 2] = robot.def.placeZ
        let newYaw = yaw + robot.cmd.z * dt
        q[robot.rootQ + 3] = cos(newYaw / 2); q[robot.rootQ + 4] = 0; q[robot.rootQ + 5] = 0; q[robot.rootQ + 6] = sin(newYaw / 2)
        for i in 0..<6 { v[robot.rootV + i] = 0 }
        for i in 0..<robot.def.motors.count { q[robot.qadr[i]] = robot.def.defaultQ[i]; v[robot.vadr[i]] = 0 }
        mimeStride += simd_length(SIMD2(robot.cmd.x, robot.cmd.y)) * dt * 7
        for (i, name) in robot.def.motors.enumerated() {
            let swing = simd_length(SIMD2(robot.cmd.x, robot.cmd.y)) > 0.03 ? sin(mimeStride) : 0
            let sign = name.hasPrefix("left") ? 1.0 : -1.0
            if name.hasSuffix("hip_pitch") { q[robot.qadr[i]] += 0.35 * sign * swing }
            if name.hasSuffix("knee") { q[robot.qadr[i]] += 0.35 * max(0, -sign * swing) }
        }
        if robot.armActive {
            for s in 0..<2 { for (k, i) in robot.def.armMotors[s].enumerated() { q[robot.qadr[i]] = robot.armTarget[s][k] } }
        }
        mj_step(m, d)
    }
    private var mimeStride = 0.0

    func finishTick() {
        time += Humanoid.stepDt
        maxTilt = max(maxTilt, tilt())
    }

    func tilt() -> Double {
        let zz = d.pointee.xmat[9 * robot.pelvis + 8]
        return acos(min(max(zz, -1), 1)) * 180 / .pi
    }

    func wristError(_ side: Int) -> Double {
        simd_length(position(wristBody[side]) - wristGoal[side])
    }

    var fell: Bool { !robot.def.isMime && d.pointee.qpos[robot.rootQ + 2] < robot.def.fellZ + floorHere }
    private var floorHere: Double { 0 }

    /// How many times the engine has found the state diverged and quietly reset it to the model's zero pose (mj_step does, with a warning). The policy's history doesn't know: a reset of our own has to follow.
    var divergences: Int32 {
        withUnsafePointer(to: d.pointee.warning) { p in
            p.withMemoryRebound(to: mjWarningStat.self, capacity: Int(mjNWARNING.rawValue)) { w in
                w[Int(mjWARN_BADQPOS.rawValue)].number + w[Int(mjWARN_BADQVEL.rawValue)].number + w[Int(mjWARN_BADQACC.rawValue)].number
            }
        }
    }
}

/// Bodies by name, for the task checks. Position and speed as tasks.MjState reads them.
final class SimTaskState: TaskState {
    private let sim: WorldSim
    private var ids: [String: Int] = [:]

    init(_ sim: WorldSim) { self.sim = sim }

    private func id(_ name: String) -> Int {
        if let i = ids[name] { return i }
        let i = Int(mj_name2id(sim.m, Int32(mjOBJ_BODY.rawValue), name))
        ids[name] = i
        return i
    }

    func position(_ body: String) -> V3 {
        let b = id(body)
        guard b >= 0 else { return V3(.infinity, .infinity, .infinity) }
        let p = sim.d.pointee.xpos + 3 * b
        return V3(p[0], p[1], p[2])
    }

    func speed(_ body: String) -> Double {
        let b = id(body)
        guard b >= 0, sim.m.pointee.body_jntnum[b] > 0 else { return 0 }
        let j = Int(sim.m.pointee.body_jntadr[b])
        let a = Int(sim.m.pointee.jnt_dofadr[j])
        let n = min(3, Int(sim.m.pointee.body_dofnum[b]))
        var sum = 0.0
        for k in 0..<n { sum += sim.d.pointee.qvel[a + k] * sim.d.pointee.qvel[a + k] }
        return sum.squareRoot()
    }

    func held(_ body: String) -> Bool { sim.hands.isHeld(body) }
}
