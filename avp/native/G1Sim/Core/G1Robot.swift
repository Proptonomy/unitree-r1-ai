import Foundation
import simd

/// Port of sim/household/g1.py with R1AI_G1_POLICY=groot and sim/household/dex5.py's five-finger hands: joint addresses, the PD law at the physics rate,
/// GR00T's observation and its 50 Hz step. Same order of operations as `G1.policy_step` and `G1.apply_pd`.
let motors = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
let armMotors: [[Int]] = [Array(15..<22), Array(22..<29)]
let fingerNames = ["thumb", "index", "middle", "ring", "little"]
let handJoints: [String] = fingerNames.flatMap { f in (0..<4).map { "\(f)_\($0)" } }
let sideNames = ["left", "right"]

/// dex5.CLOSED_L: closed (1.0) pose for the left hand; the right flips the thumb's roll.
private let closedLeft: [Double] = [
    0.32, -1.2, 0.38, 1.37,
    0.0, 0.9, 0.99, 0.72,
    0.0, 0.9, 0.99, 0.72,
    0.0, 1.3, 1.4, 1.1,
    0.0, 1.3, 1.4, 1.1,
]

func handGrip(side: Int) -> [Double] {
    var p = closedLeft
    if side == 1 { p[1] = -p[1] }
    return p
}

enum PolicyChoice { case balance, walk }

final class G1Robot {
    static let stepDt = 0.02
    static let hipDefault: [Double] = {
        var d = [Double](repeating: 0, count: 29)
        d[0] = -0.1; d[6] = -0.1
        d[3] = 0.3; d[9] = 0.3
        d[4] = -0.2; d[10] = -0.2
        return d
    }()
    static let kpDefault: [Double] = [150, 150, 150, 300, 40, 40, 150, 150, 150, 300, 40, 40, 250, 250, 250] + [50, 50, 80, 80, 40, 40, 40, 50, 50, 80, 80, 40, 40, 40]
    static let kdDefault: [Double] = [2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5] + [3, 3, 3, 3, 1.5, 1.5, 1.5, 3, 3, 3, 3, 1.5, 1.5, 1.5]
    static let overrideKp = 80.0, overrideKd = 2.0
    static let handKp = 2.0, handKd = 0.05
    // deploy.yaml's velocity ranges, with TURN_CMD_MAX on the turn: g1.py clips the command to these before GR00T sees it
    static let cmdLo = SIMD3<Double>(-0.5, -0.3, -1.0), cmdHi = SIMD3<Double>(1.0, 0.3, 1.0)

    let m: UnsafeMutablePointer<mjModel>
    let qadr: [Int], vadr: [Int], act: [Int]
    private(set) var handQ: [[Int]] = [], handV: [[Int]] = [], handA: [[Int]] = []
    let rootQ: Int, rootV: Int, pelvis: Int
    let balance: Policy, walk: Policy

    var target: [Double]
    var armActive = false
    var armTarget = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 2)
    var handTarget = [[Double]](repeating: [Double](repeating: 0, count: 20), count: 2)
    var cmd = SIMD3<Double>(0, 0, 0)
    var height = 0.74
    private var action = [Float](repeating: 0, count: Policy.outputSize)
    private var history = [Float](repeating: 0, count: Policy.inputSize)
    private var resetPolicy = true
    private(set) var walkingPolicy = false

    init(model: UnsafeMutablePointer<mjModel>, balance: Policy, walk: Policy) throws {
        m = model
        self.balance = balance
        self.walk = walk
        func jid(_ n: String) throws -> Int {
            let i = Int(mj_name2id(model, Int32(mjOBJ_JOINT.rawValue), n))
            if i < 0 { throw NSError(domain: "G1", code: 2, userInfo: [NSLocalizedDescriptionKey: "no joint \(n)"]) }
            return i
        }
        func aid(_ n: String) throws -> Int {
            let i = Int(mj_name2id(model, Int32(mjOBJ_ACTUATOR.rawValue), n))
            if i < 0 { throw NSError(domain: "G1", code: 2, userInfo: [NSLocalizedDescriptionKey: "no actuator \(n)"]) }
            return i
        }
        qadr = try motors.map { Int(model.pointee.jnt_qposadr[try jid($0 + "_joint")]) }
        vadr = try motors.map { Int(model.pointee.jnt_dofadr[try jid($0 + "_joint")]) }
        act = try motors.map { try aid($0) }
        for side in sideNames {
            let names = handJoints.map { "\(side)_hand_\($0)" }
            handQ.append(try names.map { Int(model.pointee.jnt_qposadr[try jid($0 + "_joint")]) })
            handV.append(try names.map { Int(model.pointee.jnt_dofadr[try jid($0 + "_joint")]) })
            handA.append(try names.map { try aid($0) })
        }
        let root = try jid("floating_base_joint")
        rootQ = Int(model.pointee.jnt_qposadr[root])
        rootV = Int(model.pointee.jnt_dofadr[root])
        pelvis = Int(mj_name2id(model, Int32(mjOBJ_BODY.rawValue), "pelvis"))
        target = Self.hipDefault
    }

    func yaw(_ d: UnsafeMutablePointer<mjData>) -> Double {
        let w = d.pointee.qpos[rootQ + 3], x = d.pointee.qpos[rootQ + 4], y = d.pointee.qpos[rootQ + 5], z = d.pointee.qpos[rootQ + 6]
        return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    }

    /// Stand at (x, y) facing yaw, joints at GR00T's default pose.
    func place(_ d: UnsafeMutablePointer<mjData>, x: Double, y: Double, yaw: Double) {
        let q = d.pointee.qpos!, v = d.pointee.qvel!
        q[rootQ] = x; q[rootQ + 1] = y; q[rootQ + 2] = 0.79
        q[rootQ + 3] = cos(yaw / 2); q[rootQ + 4] = 0; q[rootQ + 5] = 0; q[rootQ + 6] = sin(yaw / 2)
        for i in 0..<29 { q[qadr[i]] = Self.hipDefault[i]; v[vadr[i]] = 0 }
        for i in 0..<6 { v[rootV + i] = 0 }
        target = Self.hipDefault
        resetPolicy = true
    }

    func resetCommands() {
        armActive = false
        action = [Float](repeating: 0, count: Policy.outputSize)
        height = 0.74
        cmd = .zero
        resetPolicy = true
    }

    /// One 50 Hz step, as LeRobot's GrootLocomotionController builds it: per frame command x (2, 2, 0.25), base height, torso orientation
    /// command (zeros), gyro x 0.25, gravity in the body frame, all 29 joints (q - default, dq x 0.05) and its last 15 actions; six frames, oldest first.
    func policyStep(_ d: UnsafeMutablePointer<mjData>) {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        var rot = [mjtNum](repeating: 0, count: 9)
        mju_quat2Mat(&rot, qpos + rootQ + 3)
        // rot.T @ (0, 0, -1): minus the third row
        let grav = SIMD3<Double>(-rot[6], -rot[7], -rot[8])
        let clipped = simd_clamp(cmd, Self.cmdLo, Self.cmdHi)
        var o = [Float](repeating: 0, count: Policy.frameSize)
        o[0] = Float(clipped.x * 2); o[1] = Float(clipped.y * 2); o[2] = Float(clipped.z * 0.25)
        o[3] = Float(height)
        // o[4..<7]: torso command, zero
        for i in 0..<3 { o[7 + i] = Float(qvel[rootV + 3 + i] * 0.25) }
        o[10] = Float(grav.x); o[11] = Float(grav.y); o[12] = Float(grav.z)
        for i in 0..<29 {
            o[13 + i] = Float(qpos[qadr[i]] - Self.hipDefault[i])
            o[42 + i] = Float(qvel[vadr[i]] * 0.05)
        }
        for i in 0..<15 { o[71 + i] = action[i] }
        if resetPolicy {
            history = [Float](repeating: 0, count: Policy.inputSize)
        } else {
            history.withUnsafeMutableBufferPointer { h in
                _ = memmove(h.baseAddress!, h.baseAddress! + Policy.frameSize, (Policy.inputSize - Policy.frameSize) * MemoryLayout<Float>.size)
            }
        }
        resetPolicy = false
        history.replaceSubrange((Policy.inputSize - Policy.frameSize)..<Policy.inputSize, with: o)
        walkingPolicy = simd_length(clipped) >= 0.05
        let net = walkingPolicy ? walk : balance
        history.withUnsafeBufferPointer { h in
            action.withUnsafeMutableBufferPointer { a in net.run(h.baseAddress!, a.baseAddress!) }
        }
        target = Self.hipDefault
        for i in 0..<15 { target[i] = Self.hipDefault[i] + Double(action[i]) * 0.25 }
    }

    /// The motor drivers' law, at the physics rate. Arms under override: arm-SDK style gains plus gravity and Coriolis feed-forward from the model.
    func applyPD(_ d: UnsafeMutablePointer<mjData>) {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!, ctrl = d.pointee.ctrl!, bias = d.pointee.qfrc_bias!
        for i in 0..<15 {
            ctrl[act[i]] = Self.kpDefault[i] * (target[i] - qpos[qadr[i]]) - Self.kdDefault[i] * qvel[vadr[i]]
        }
        for side in 0..<2 {
            for (k, i) in armMotors[side].enumerated() {
                if armActive {
                    ctrl[act[i]] = Self.overrideKp * (armTarget[side][k] - qpos[qadr[i]]) - Self.overrideKd * qvel[vadr[i]] + bias[vadr[i]]
                } else {
                    ctrl[act[i]] = Self.kpDefault[i] * (target[i] - qpos[qadr[i]]) - Self.kdDefault[i] * qvel[vadr[i]]
                }
            }
            for k in 0..<20 {
                ctrl[handA[side][k]] = Self.handKp * (handTarget[side][k] - qpos[handQ[side][k]]) - Self.handKd * qvel[handV[side][k]]
            }
        }
    }
}
