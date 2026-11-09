import Foundation
import simd

/// Port of g1_live.G1Mirror without its video and house: GR00T balances and owns the waist, the arms get joint targets from IK on the robot's actual pose.
/// Runs on one thread. `prepareTick` then `substeps` of `substep` make up what Python's `step` does in one go, so a caller can spread the physics over the 20 ms.
let maxJointSpeed = 3.0, standHeight = 0.74, maxCrouch = 0.16, crouchRate = 0.15

func fiveFingerPose(side: Int, closed: Double, curls: [Double]?) -> [Double] {
    let grip = handGrip(side: side)
    var out = [Double](repeating: 0, count: 20)
    for i in 0..<5 {
        let curl = curls?[i] ?? closed
        let amount = i <= 2 ? max(curl, closed) : curl      // thumb, index, middle close on each other in a pinch
        for k in 0..<4 { out[4 * i + k] = grip[4 * i + k] * amount }
    }
    return out
}

/// MuJoCo's defaults print to a console nobody sees here, and its error handler then exits: into the log first, so a crash leaves a reason.
/// Set once, before anything else touches the engine.
let mujocoHandlersInstalled: Void = {
    mju_user_warning = { message in
        if let message { logMuJoCo("warning: " + String(cString: message)) }
    }
    mju_user_error = { message in      // must not return: the engine's code after a mju_error assumes it never gets there
        if let message { logMuJoCo("error: " + String(cString: message)) }
        abort()
    }
}()

func logMuJoCo(_ line: String) {
    NSLog("MuJoCo %@", line)
    guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
    let url = docs.appendingPathComponent("mujoco.log")
    let data = Data((line + "\n").utf8)
    if let h = try? FileHandle(forWritingTo: url) {
        _ = try? h.seekToEnd()
        h.write(data)
        try? h.close()
    } else {
        try? data.write(to: url)
    }
}

/// The engine's loader takes bytes; the file loader is in the XML layer this build leaves out. nil from MuJoCo means a wrong version or a bad file.
func loadMJB(_ url: URL) throws -> UnsafeMutablePointer<mjModel> {
    _ = mujocoHandlersInstalled
    let data = try Data(contentsOf: url)
    let model = data.withUnsafeBytes { mj_loadModelBuffer($0.baseAddress, mjtSize($0.count)) }
    guard let model else {
        throw NSError(domain: "MuJoCo", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(url.lastPathComponent) did not load in MuJoCo \(String(cString: mj_versionString()))"])
    }
    return model
}

final class Mirror {
    let m: UnsafeMutablePointer<mjModel>
    let d: UnsafeMutablePointer<mjData>
    let robot: G1Robot
    let ik: ArmIK
    let map: Mapper
    let substeps: Int
    let wristBody: [Int]
    private(set) var armQ: [[Double]]
    private(set) var time = 0.0
    private(set) var height = standHeight
    private(set) var base0: V3?
    var crouch = true
    /// Last tick's wrist targets, for the follow error.
    private(set) var wristGoal: [V3] = [.zero, .zero]
    private(set) var lastTracked = [false, false]
    private(set) var maxTilt = 0.0
    let walker = Walker()
    let ahead = 1.1
    private(set) var frame: RoomFrame?
    private(set) var frameVersion = 0
    private var armsHeld = false
    private var waveLeft = 0.0
    private var wavedLastTick = false
    private var armEase = 1.0
    let armEaseSeconds = 2.0
    private var shoveLeft = 0.0
    private var shoveForce = V3.zero
    var shoveNewtons = 200.0, shoveSeconds = 0.2      // a visible stagger: 12 of 12 stay up, 22 deg. 300 N fells it 5 times in 12
    let touchSpringNPerM = 900.0, touchDamperNsPerM = 60.0, touchMaxN = 150.0
    private var torso = -1
    private var touchBodies: [(Int, Double)] = []
    private var lastHand: [V3?] = [nil, nil]
    private(set) var pushNewtons = 0.0
    var waving: Bool { waveLeft > 0 }

    init(assets: URL, geometry: Geometry = Geometry()) throws {
        let model = try loadMJB(assets.appendingPathComponent("g1.mjb"))
        m = model
        d = mj_makeData(model)
        let balance = try Policy(contentsOf: assets.appendingPathComponent("policy_balance.bin"))
        let walk = try Policy(contentsOf: assets.appendingPathComponent("policy_walk.bin"))
        robot = try G1Robot(model: model, balance: balance, walk: walk)
        ik = ArmIK(model)
        map = Mapper(geometry)
        substeps = Int((G1Robot.stepDt / model.pointee.opt.timestep).rounded())
        wristBody = sideNames.map { Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), "\($0)_wrist_yaw_link")) }
        armQ = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 2)
        torso = Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), "torso_link"))
        // where a hand counts as touching it: round each part's centre of mass, about its size
        for (name, radius) in [("torso_link", 0.18), ("pelvis", 0.14), ("left_hip_yaw_link", 0.1), ("right_hip_yaw_link", 0.1), ("left_knee_link", 0.09), ("right_knee_link", 0.09),
                               ("left_shoulder_yaw_link", 0.08), ("right_shoulder_yaw_link", 0.08), ("left_elbow_link", 0.07), ("right_elbow_link", 0.07)] {
            let b = Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), name))
            if b >= 0 { touchBodies.append((b, radius)) }
        }
        reset()
    }

    deinit {
        mj_deleteData(d)
        mj_deleteModel(m)
    }

    /// Rubber on a floor, for the app: Menagerie's 0.6 lets a loaded sole skate at up to 11 cm/s at a walk (p95), 1.2 at 7. Twice that is worse again. The rest is the policy's gait.
    /// Left out of the replays against Python, whose model is Menagerie's. The feet's contact priority means the floor's friction doesn't count.
    func setFootFriction(_ mu: Double) {
        for name in ["left_ankle_roll_link", "right_ankle_roll_link"] {
            let b = mj_name2id(m, Int32(mjOBJ_BODY.rawValue), name)
            for g in 0..<Int(m.pointee.ngeom) where m.pointee.geom_bodyid[g] == b { m.pointee.geom_friction[3 * g] = mu }
        }
    }

    /// Up again after a fall, or from the start: back to the origin in the default pose, arm targets gone, then settled (settle()).
    func reset() {
        mj_resetData(m, d)
        robot.resetCommands()
        robot.place(d, x: 0, y: 0, yaw: 0)
        mj_forward(m, d)
        armQ = (0..<2).map { s in armMotors[s].map { d.pointee.qpos[robot.qadr[$0]] } }
        height = standHeight
        robot.height = standHeight
        map.topZ = nil
        time = 0
        maxTilt = 0
        frame = nil
        waveLeft = 0
        shoveLeft = 0
        armsHeld = false
        lastHand = [nil, nil]
        walker.forget()
    }

    func settle(seconds: Double = 1.0) {
        for _ in 0..<Int(seconds / G1Robot.stepDt) {
            robot.policyStep(d)
            for _ in 0..<substeps {
                robot.applyPD(d)
                mj_step(m, d)
            }
        }
        base0 = basePosition()
    }

    func basePosition() -> V3 {
        let q = d.pointee.qpos + robot.rootQ
        return V3(q[0], q[1], q[2])
    }

    /// Stand, nobody driving: the policy's half of a tick.
    func prepareIdleTick() {
        clearForces()
        robot.policyStep(d)
    }

    /// Where it stands in the room: `ahead` metres in front of the person, facing the way they face, so its left is their left (g1_live.RobotPicture).
    /// ARKit's y = 0 is the floor under the person when the space opened, as the model's z = 0 is.
    func place(head: [Double]) {
        let (_, yaw) = map.shoulderCenter(head)
        let R = rotz(yaw)
        var feet = AR2R * V3(head[0], head[1], head[2]) + R * V3(ahead, 0, 0)
        feet.z = 0
        let base = basePosition()
        frame = RoomFrame(origin: feet - R * V3(base.x, base.y, 0), yaw: yaw)
        frameVersion += 1
        walker.forget()
    }

    /// The person's half of one 20 ms tick, as g1_live.step: mapper, crouch, walk, IK, arm and hand targets, the forces the person is applying, then the policy.
    func prepareTick(head: [Double], hands: [HandInput], controls c: ControlState = ControlState(copyArms: true, mode: .off)) {
        if frame == nil { place(head: head) }
        let tg0 = map.update(head: head, hands: hands, dt: G1Robot.stepDt)
        if crouch && c.copyArms {
            let want = standHeight - min(maxCrouch, tg0.crouch)
            let lim = crouchRate * G1Robot.stepDt
            height += min(max(want - height, -lim), lim)
            robot.height = height
        }
        let base = basePosition()
        let yawNow = robot.yaw(d)
        let (center, headingNow) = map.shoulderCenter(head)
        let f = frame!
        let neckM = f.fromARKit(V3(head[0], head[1], head[2]) + AR2R.transpose * (AR2R * quatXYZWToMat(head[3], head[4], head[5], head[6]) * V3(0, -map.g.neckDownM, map.g.neckBackM)))
        walker.set(mode: c.mode, ahead: ahead)
        if c.comeHere {
            let spot = neckM + rotz(wrapAngle(map.yaw! - f.yaw)) * V3(ahead * 0.7, 0, 0)
            walker.send(to: V2(spot.x, spot.y))
        }
        if let target = c.sendTo {
            let p = f.fromARKit(target)
            walker.send(to: V2(p.x, p.y))
        }
        let v = V2(d.pointee.qvel[robot.rootV], d.pointee.qvel[robot.rootV + 1])
        robot.cmd = walker.update(neck: V2(neckM.x, neckM.y), low: (map.topZ ?? center.z) - center.z > Walker.lowM,
                                  personYaw: wrapAngle(map.yaw! - f.yaw), heading: wrapAngle(headingNow - f.yaw),
                                  base: V2(base.x, base.y), velocity: v, yaw: yawNow, dt: G1Robot.stepDt, facing: c.facing)

        if c.wave { waveLeft = 3.0 }
        let waving = waveLeft > 0
        if wavedLastTick && !waving && !c.copyArms {     // nobody's arms to go back to: down again, not held up in the air
            robot.armActive = false
            armsHeld = false
            armQ = (0..<2).map { s in armMotors[s].map { d.pointee.qpos[robot.qadr[$0]] } }
        }
        wavedLastTick = waving
        if c.copyArms || waving || armsHeld {
            var tg = c.facing ? tg0.mirrored() : tg0
            if waving {
                addWave(&tg)
                waveLeft -= G1Robot.stepDt
            }
            // Mapper's frame is the robot's feet at the origin, pelvis at the model's 0.793, facing +x: carried to where the base stands and faces now
            let Rz = rotz(yawNow)
            func place(_ p: V3) -> V3 { base + Rz * (p - V3(0, 0, 0.793)) }
            let qz = matToQuatWXYZ(Rz)
            var wrists = [(V3, SIMD4<Double>)]()
            var elbows = [V3?]()
            for s in 0..<2 {
                let q = matToQuatWXYZ(tg.wristR[s])
                var a = [qz[0], qz[1], qz[2], qz[3]], b = [q[0], q[1], q[2], q[3]], qw = [mjtNum](repeating: 0, count: 4)
                mju_mulQuat(&qw, &a, &b)
                wrists.append((place(tg.wrist[s]), SIMD4(qw[0], qw[1], qw[2], qw[3])))
                elbows.append(tg.elbow[s].map(place))
            }
            if c.copyArms || waving {
                let want = ik.solve(qpos: d.pointee.qpos, start: armQ, wrists: wrists, elbows: elbows)
                // after standing up again: gently at first, rather than whipping both arms up at full speed on a robot that's only just found its feet
                armEase = min(1, armEase + G1Robot.stepDt / armEaseSeconds)
                let lim = maxJointSpeed * G1Robot.stepDt * armEase
                for s in 0..<2 {
                    for i in 0..<7 { armQ[s][i] += min(max(want[s][i] - armQ[s][i], -lim), lim) }
                    robot.armTarget[s] = armQ[s]
                    robot.handTarget[s] = fiveFingerPose(side: s, closed: tg.closed[s], curls: tg.curls[s])
                    wristGoal[s] = wrists[s].0
                }
                lastTracked = tg.tracked
                robot.armActive = true
                armsHeld = true
            }
        }
        applyForces(c, head: head, neck: neckM, hands: hands)
        robot.policyStep(d)
    }

    /// A raised right hand, palm forward, swaying from the wrist out, over whatever the person's doing with that arm.
    private func addWave(_ tg: inout Targets) {
        let t = 3.0 - waveLeft
        tg.wrist[1] = V3(0.14, -0.27 + 0.07 * sin(t * 2 * .pi * 1.3), 1.2)
        tg.wristR[1] = M3(columns: (V3(0, 0, 1), V3(1, 0, 0), V3(0, 1, 0)))
        tg.elbow[1] = nil
        tg.closed[1] = 0
        tg.curls[1] = [Double](repeating: 0, count: 5)
    }

    private func clearForces() {
        let x = d.pointee.xfrc_applied!
        for i in 0..<(6 * Int(m.pointee.nbody)) { x[i] = 0 }
    }

    /// Real force on the real model: a shove, and a person's hand where the robot is. It stays up or falls by its own balance policy.
    private func applyForces(_ c: ControlState, head: [Double], neck: V3, hands: [HandInput]) {
        clearForces()
        let x = d.pointee.xfrc_applied!
        if c.shove {
            shoveLeft = shoveSeconds
            let a = Double.random(in: 0..<(2 * .pi))
            shoveForce = V3(shoveNewtons * cos(a), shoveNewtons * sin(a), 0)
        }
        if shoveLeft > 0, torso >= 0 {
            for k in 0..<3 { x[6 * torso + k] += shoveForce[k] }
            shoveLeft -= G1Robot.stepDt
        }
        pushNewtons = 0
        guard c.touch, let f = frame else { return }
        for s in 0..<2 {
            guard hands[s].tracked, let pose = hands[s].pose else { lastHand[s] = nil; continue }
            let hand = f.fromARKit(pose.position(J.middleKnuckle))
            let speed = lastHand[s].map { (hand - $0) / G1Robot.stepDt } ?? .zero
            lastHand[s] = hand
            for (b, radius) in touchBodies {
                let at = d.pointee.xipos + 3 * b
                let away = V3(at[0], at[1], at[2]) - hand
                let dist = simd_length(away)
                guard dist < radius else { continue }
                // a spring for how far in the hand is and what's pushing it: toward where the hand is going if it's moving, or out from the hand
                let push = simd_length(speed) > 0.15 ? simd_normalize(speed) : unit(away)
                let force = min(touchMaxN, touchSpringNPerM * (radius - dist) + touchDamperNsPerM * max(simd_dot(speed, push), 0))
                for k in 0..<3 { x[6 * b + k] += push[k] * force }
                pushNewtons = max(pushNewtons, force)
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

    func substep() {
        robot.applyPD(d)
        mj_step(m, d)
    }

    func finishTick() {
        time += G1Robot.stepDt
        maxTilt = max(maxTilt, tilt())
    }

    func tilt() -> Double {
        let zz = d.pointee.xmat[9 * robot.pelvis + 8]
        return acos(min(max(zz, -1), 1)) * 180 / .pi
    }

    func wristError(_ side: Int) -> Double {
        let p = d.pointee.xpos + 3 * wristBody[side]
        return simd_length(V3(p[0], p[1], p[2]) - wristGoal[side])
    }

    var fell: Bool { d.pointee.qpos[robot.rootQ + 2] < 0.45 }

    /// How many times the engine has found the state diverged and quietly reset it to the model's zero pose (mj_step does, with a warning). The policy's history
    /// doesn't know: a reset of our own has to follow.
    var divergences: Int32 {
        withUnsafePointer(to: d.pointee.warning) { p in
            p.withMemoryRebound(to: mjWarningStat.self, capacity: Int(mjNWARNING.rawValue)) { w in
                w[Int(mjWARN_BADQPOS.rawValue)].number + w[Int(mjWARN_BADQVEL.rawValue)].number + w[Int(mjWARN_BADQACC.rawValue)].number
            }
        }
    }
}
