import Foundation
import simd

/// An Isaac Lab velocity policy with no history and no clock: the Berkeley Humanoid Lite's (berkeley_humanoid_lite_lowlevel's rl_controller.py). Command, gyro, projected gravity,
/// legs' q - default and dq, the last action; target default + scale x action. At its own rate (25 Hz for the Lite).
final class VelocityMLPLocomotion: Locomotion {
    private let net: MLP
    private let legs: Int, first: Int, gain: Double
    private let lo: SIMD3<Double>, hi: SIMD3<Double>
    private var action: [Float], raw: [Float], o: [Float]
    private(set) var walking = false

    init(_ def: RobotDefinition, _ folder: URL) throws {
        let s = def.locomotion
        net = try MLP(contentsOf: folder.appendingPathComponent(s.policy ?? ""), shapes: s.layers ?? [])
        legs = s.legs ?? 12
        first = s.firstLeg ?? 0
        gain = s.actionScale ?? 0.25
        let l = s.cmdLo ?? [0, 0, 0], h = s.cmdHi ?? [0, 0, 0]
        lo = SIMD3(l[0], l[1], l[2])
        hi = SIMD3(h[0], h[1], h[2])
        action = [Float](repeating: 0, count: legs)
        raw = action
        o = [Float](repeating: 0, count: 9 + 3 * legs)
    }

    func reset() {
        action = [Float](repeating: 0, count: legs)
        walking = false
    }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        let c = simd_clamp(r.cmd, lo, hi)
        o[0] = Float(c.x); o[1] = Float(c.y); o[2] = Float(c.z)
        for k in 0..<3 { o[3 + k] = Float(qvel[r.rootV + 3 + k]) }
        // quat_rotate_inverse(q, (0, 0, -1)), term by term as Berkeley's: g (2w^2 - 1) - (v x g) 2w + v (v . g) 2
        let q = qpos + r.rootQ + 3
        let w = q[0], v = SIMD3(q[1], q[2], q[3]), g = SIMD3<Double>(0, 0, -1)
        let grav = g * (2 * w * w - 1) - simd_cross(v, g) * w * 2 + v * simd_dot(v, g) * 2
        o[6] = Float(grav.x); o[7] = Float(grav.y); o[8] = Float(grav.z)
        for i in 0..<legs {
            o[9 + i] = Float(qpos[r.qadr[first + i]] - r.def.defaultQ[first + i])
            o[9 + legs + i] = Float(qvel[r.vadr[first + i]])
            o[9 + 2 * legs + i] = action[i]
        }
        o.withUnsafeBufferPointer { op in raw.withUnsafeMutableBufferPointer { net.run(op.baseAddress!, $0.baseAddress!) } }
        action = raw
        r.target = r.def.defaultQ
        for i in 0..<legs { r.target[first + i] = r.def.defaultQ[first + i] + Double(action[i]) * gain }
        walking = simd_length(c) > 0.03
    }
}
