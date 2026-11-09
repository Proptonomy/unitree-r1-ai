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
        reset()
    }

    deinit {
        mj_deleteData(d)
        mj_deleteModel(m)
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
        robot.policyStep(d)
    }

    /// The person's half of one 20 ms tick: mapper, IK, arm and hand targets, then the policy. head nil holds what the arms were doing.
    func prepareTick(head: [Double], hands: [HandInput]) {
        let tg = map.update(head: head, hands: hands, dt: G1Robot.stepDt)
        if crouch {
            let want = standHeight - min(maxCrouch, tg.crouch)
            let lim = crouchRate * G1Robot.stepDt
            height += min(max(want - height, -lim), lim)
            robot.height = height
        }
        // Mapper's frame is the robot's feet at the origin, pelvis at the model's 0.793, facing +x: carried to where the base stands and faces now
        let base = basePosition()
        let Rz = rotz(robot.yaw(d))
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
        let want = ik.solve(qpos: d.pointee.qpos, start: armQ, wrists: wrists, elbows: elbows)
        let lim = maxJointSpeed * G1Robot.stepDt
        for s in 0..<2 {
            for i in 0..<7 { armQ[s][i] += min(max(want[s][i] - armQ[s][i], -lim), lim) }
            robot.armTarget[s] = armQ[s]
            robot.handTarget[s] = fiveFingerPose(side: s, closed: tg.closed[s], curls: tg.curls[s])
            wristGoal[s] = wrists[s].0
        }
        lastTracked = tg.tracked
        robot.armActive = true
        robot.policyStep(d)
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
