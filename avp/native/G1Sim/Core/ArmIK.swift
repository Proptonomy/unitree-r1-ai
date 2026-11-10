import Foundation
import simd

/// Port of g1_live.ArmIK: damped least squares on each arm's 7 joints in the dynamic model, from the robot's current base and waist. With no
/// forearm to go by, a relaxed elbow and a weak posture pull keep the arm from wandering into a fold.
let elbowOut = 0.35

func naturalElbow(shoulder: V3, wrist: V3, outward: V3, upper: Double, fore: Double) -> V3 {
    let toWrist = wrist - shoulder
    let dist = simd_length(toWrist)
    if dist < 1e-6 { return shoulder + V3(0, 0, -upper) }
    let axis = toWrist / dist
    let along = min(max((upper * upper - fore * fore + dist * dist) / (2 * dist), -upper), upper)
    let hang = V3(0, 0, -1) + elbowOut * outward
    var away = hang - simd_dot(hang, axis) * axis
    if simd_length(away) < 1e-3 { away = outward - simd_dot(outward, axis) * axis }
    return shoulder + along * axis + sqrt(upper * upper - along * along) * away / simd_length(away)
}

final class ArmIK {
    /// How hard to work: Python's 8 iterations per side per tick, fewer when a world is over budget.
    var iterations = 8
    static let rotW = 0.3, elbowW = 0.4, lam = 0.05, hintW = 0.1, postureW = 0.03
    static let restLeft: [Double] = [-0.4, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0]
    static let mirror: [Double] = [1, -1, -1, 1, -1, 1, -1]
    static let armNames = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]

    let m: UnsafeMutablePointer<mjModel>
    let kin: UnsafeMutablePointer<mjData>
    let qa: [[Int]], va: [[Int]]
    let lo: [[Double]], hi: [[Double]]
    let wrist: [Int32], elbow: [Int32], shoulder: [Int32]
    let upper: Double, fore: Double
    var err: [Double] = [0, 0]
    /// How much the hand's turn and the arm's rest pose count against where the hand is: the G1's `rotW` and `postureW` unless robot.json says (`ik_rot_w`, `ik_posture_w`).
    /// An arm that can't turn its hand freely (the T1's four joints) gives up reach for both: at the G1's weights its wrist stayed about 0.30 m out whatever was asked.
    var rotWeight = ArmIK.rotW, postureWeight = ArmIK.postureW
    private var jp: [mjtNum], jr: [mjtNum], je: [mjtNum]
    private let restLeft: [Double], mirrorSigns: [Double]
    let dof: Int

    /// The G1's arms. Any other robot: the init below.
    convenience init(_ model: UnsafeMutablePointer<mjModel>) {
        self.init(model, jointNames: Self.armNames, rest: Self.restLeft, mirror: Self.mirror)
    }

    /// wrist_yaw_link, elbow_link and shoulder_pitch_link are what every robot's export names them.
    init(_ model: UnsafeMutablePointer<mjModel>, jointNames: [String], rest: [Double], mirror: [Double]) {
        m = model
        restLeft = rest
        mirrorSigns = mirror
        dof = jointNames.count
        let data = mj_makeData(model)!
        kin = data
        let nv = Int(model.pointee.nv)
        jp = [mjtNum](repeating: 0, count: 3 * nv)
        jr = jp
        je = jp
        func jid(_ n: String) -> Int { Int(mj_name2id(model, Int32(mjOBJ_JOINT.rawValue), n)) }
        func bid(_ n: String) -> Int32 { mj_name2id(model, Int32(mjOBJ_BODY.rawValue), n) }
        let ids = sideNames.map { s in jointNames.map { jid("\(s)_\($0)_joint") } }
        qa = ids.map { $0.map { Int(model.pointee.jnt_qposadr[$0]) } }
        va = ids.map { $0.map { Int(model.pointee.jnt_dofadr[$0]) } }
        lo = ids.map { $0.map { model.pointee.jnt_range[2 * $0] } }
        hi = ids.map { $0.map { model.pointee.jnt_range[2 * $0 + 1] } }
        wrist = sideNames.map { bid("\($0)_wrist_yaw_link") }
        elbow = sideNames.map { bid("\($0)_elbow_link") }
        shoulder = sideNames.map { bid("\($0)_shoulder_pitch_link") }
        mj_kinematics(model, data)
        func pos(_ b: Int32) -> V3 { V3(data.pointee.xpos[3 * Int(b)], data.pointee.xpos[3 * Int(b) + 1], data.pointee.xpos[3 * Int(b) + 2]) }
        upper = simd_length(pos(elbow[0]) - pos(shoulder[0]))
        fore = simd_length(pos(wrist[0]) - pos(elbow[0]))
    }

    deinit { mj_deleteData(kin) }

    private func xpos(_ b: Int32) -> V3 {
        let p = kin.pointee.xpos + 3 * Int(b)
        return V3(p[0], p[1], p[2])
    }

    func rest(_ side: Int) -> [Double] {
        side == 0 ? restLeft : zip(restLeft, mirrorSigns).map { $0 * $1 }
    }

    /// Solves dq = J^T (J J^T + l^2 I)^-1 e the cheap way round: (J^T J + l^2 I) dq = J^T e, the same dq by the push-through identity, n x n whatever J's rows.
    private func step(_ J: [[Double]], _ e: [Double]) -> [Double] {
        let n = dof
        var A = [Double](repeating: 0, count: n * n)
        var b = [Double](repeating: 0, count: n)
        for (row, ej) in zip(J, e) {
            for i in 0..<n {
                b[i] += row[i] * ej
                for k in 0...i { A[n * i + k] += row[i] * row[k] }
            }
        }
        for i in 0..<n { A[n * i + i] += Self.lam * Self.lam }
        // Cholesky of the lower triangle, A is SPD with lam > 0
        for i in 0..<n {
            for k in 0...i {
                var s = A[n * i + k]
                for t in 0..<k { s -= A[n * i + t] * A[n * k + t] }
                A[n * i + k] = i == k ? sqrt(s) : s / A[n * k + k]
            }
        }
        for i in 0..<n {
            var s = b[i]
            for t in 0..<i { s -= A[n * i + t] * b[t] }
            b[i] = s / A[n * i + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = b[i]
            for t in (i + 1)..<n { s -= A[n * t + i] * b[t] }
            b[i] = s / A[n * i + i]
        }
        return b
    }

    func solve(qpos: UnsafePointer<mjtNum>, start: [[Double]], wrists: [(V3, SIMD4<Double>)], elbows: [V3?]) -> [[Double]] {
        let iters = iterations
        let q = kin.pointee.qpos!
        memcpy(q, qpos, Int(m.pointee.nq) * MemoryLayout<mjtNum>.size)
        for s in 0..<2 { for i in 0..<dof { q[qa[s][i]] = start[s][i] } }
        for _ in 0..<iters {
            mj_kinematics(m, kin)
            mj_comPos(m, kin)
            for s in 0..<2 {
                let (p, goal) = wrists[s]
                let b = wrist[s]
                let ePos = p - xpos(b)
                var qc = [mjtNum](repeating: 0, count: 4), qe = qc, eRot = [mjtNum](repeating: 0, count: 3)
                mju_negQuat(&qc, kin.pointee.xquat + 4 * Int(b))
                var goalQ = [goal[0], goal[1], goal[2], goal[3]]
                mju_mulQuat(&qe, &goalQ, &qc)
                mju_quat2Vel(&eRot, &qe, 1.0)
                mj_jacBody(m, kin, &jp, &jr, b)
                let nv = Int(m.pointee.nv)
                var J = [[Double]]()
                var e = [Double]()
                J.reserveCapacity(9 + dof); e.reserveCapacity(9 + dof)
                for r in 0..<3 {
                    J.append(va[s].map { jp[r * nv + $0] })
                    e.append(ePos[r])
                }
                for r in 0..<3 {
                    J.append(va[s].map { rotWeight * jr[r * nv + $0] })
                    e.append(rotWeight * eRot[r])
                }
                var elbowGoal = elbows[s]
                var weight = Self.elbowW
                if elbowGoal == nil && Self.hintW > 0 {
                    let outward = xpos(shoulder[s]) - xpos(shoulder[1 - s])
                    elbowGoal = naturalElbow(shoulder: xpos(shoulder[s]), wrist: p, outward: outward / simd_length(outward), upper: upper, fore: fore)
                    weight = Self.hintW
                }
                if let goalE = elbowGoal {
                    mj_jacBody(m, kin, &je, nil, elbow[s])
                    let diff = goalE - xpos(elbow[s])
                    for r in 0..<3 {
                        J.append(va[s].map { weight * je[r * nv + $0] })
                        e.append(weight * diff[r])
                    }
                }
                if elbows[s] == nil && postureWeight > 0 {
                    let restPose = rest(s)
                    for i in 0..<dof {
                        var row = [Double](repeating: 0, count: dof)
                        row[i] = postureWeight
                        J.append(row)
                        e.append(postureWeight * (restPose[i] - q[qa[s][i]]))
                    }
                }
                let dq = step(J, e)
                for i in 0..<dof { q[qa[s][i]] = min(max(q[qa[s][i]] + dq[i], lo[s][i]), hi[s][i]) }
                err[s] = simd_length(ePos)
            }
        }
        return (0..<2).map { s in qa[s].map { q[$0] } }
    }
}
