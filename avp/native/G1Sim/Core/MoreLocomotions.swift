import Accelerate
import Foundation
import simd

/// AgiBot's X1 walking network (agibot_x1_train's ActorCriticDH, as rl_walk_leg.onnx has it): the newest 5 frames, a velocity estimate from them, the whole 66-frame history
/// through two 1-D convolutions (frames as channels, the 47 features as length), then the actor. Layout: tools/robots_more.py's X1_ORDER.
final class X1Net {
    private struct Dense { let rows: Int, cols: Int, w: Int, b: Int }
    private struct Conv { let out: Int, inC: Int, k: Int, stride: Int, w: Int, b: Int }
    private let data: [Float]
    private let estimator: [Dense], actor: [Dense], head: [Dense]
    private let convs: [Conv]
    private let frames: Int, features: Int, short: Int
    private var colA: [Float], convA: [Float], colB: [Float], convB: [Float]
    private var x: [Float], y: [Float], cat: [Float], est = [Float](repeating: 0, count: 3), lh = [Float](repeating: 0, count: 64)

    init(contentsOf url: URL, frames: Int, features: Int) throws {
        let raw = try Data(contentsOf: url)
        data = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        self.frames = frames
        self.features = features
        short = 5 * features
        var at = 0
        func dense(_ rows: Int, _ cols: Int) -> Dense { defer { at += rows * cols + rows }; return Dense(rows: rows, cols: cols, w: at, b: at + rows * cols) }
        func conv(_ out: Int, _ inC: Int, _ k: Int, _ stride: Int) -> Conv { defer { at += out * inC * k + out }; return Conv(out: out, inC: inC, k: k, stride: stride, w: at, b: at + out * inC * k) }
        estimator = [dense(256, short), dense(128, 256), dense(64, 128), dense(3, 64)]
        convs = [conv(32, frames, 6, 3), conv(16, 32, 4, 2)]
        let n1 = (features - 6) / 3 + 1, n2 = (n1 - 4) / 2 + 1
        head = [dense(128, 16 * n2), dense(64, 128)]
        actor = [dense(512, short + 3 + 64), dense(256, 512), dense(128, 256), dense(12, 128)]
        guard at == data.count else { throw NSError(domain: "X1Net", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(url.lastPathComponent): \(data.count) floats, expected \(at)"]) }
        colA = [Float](repeating: 0, count: frames * 6 * n1)
        convA = [Float](repeating: 0, count: 32 * n1)
        colB = [Float](repeating: 0, count: 32 * 4 * n2)
        convB = [Float](repeating: 0, count: 16 * n2)
        x = [Float](repeating: 0, count: 512)
        y = x
        cat = [Float](repeating: 0, count: short + 3 + 64)
    }

    private func chain(_ layers: [Dense], _ w: UnsafePointer<Float>, _ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>) {
        x.withUnsafeMutableBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                var from = input
                var next = xp.baseAddress!, spare = yp.baseAddress!
                for (i, l) in layers.enumerated() {
                    let to = i == layers.count - 1 ? output : next
                    denseLayer(w + l.w, w + l.b, l.rows, l.cols, from, to)
                    if i < layers.count - 1 {
                        for k in 0..<l.rows where to[k] < 0 { to[k] = expf(to[k]) - 1 }
                        from = UnsafePointer(to)
                        swap(&next, &spare)
                    }
                }
            }
        }
    }

    /// One convolution as a matrix product: the input's windows gathered into columns, weights (out x inC*k) times them, bias, ReLU.
    private func convolve(_ c: Conv, _ w: UnsafePointer<Float>, _ input: UnsafePointer<Float>, length: Int, _ col: UnsafeMutablePointer<Float>, _ output: UnsafeMutablePointer<Float>) {
        let n = (length - c.k) / c.stride + 1
        for ch in 0..<c.inC {
            for k in 0..<c.k {
                let row = (ch * c.k + k) * n
                for p in 0..<n { col[row + p] = input[ch * length + p * c.stride + k] }
            }
        }
        vDSP_mmul(w + c.w, 1, col, 1, output, 1, vDSP_Length(c.out), vDSP_Length(n), vDSP_Length(c.inC * c.k))
        for o in 0..<c.out {
            let bias = w[c.b + o]
            for p in 0..<n { output[o * n + p] = max(output[o * n + p] + bias, 0) }
        }
    }

    func run(_ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>) {
        let newest = input + frames * features - short
        data.withUnsafeBufferPointer { wb in
            let w = wb.baseAddress!
            est.withUnsafeMutableBufferPointer { chain(estimator, w, newest, $0.baseAddress!) }
            let n1 = (features - 6) / 3 + 1
            colA.withUnsafeMutableBufferPointer { ca in convA.withUnsafeMutableBufferPointer { cv in convolve(convs[0], w, input, length: features, ca.baseAddress!, cv.baseAddress!) } }
            convA.withUnsafeBufferPointer { cv in
                colB.withUnsafeMutableBufferPointer { cb in convB.withUnsafeMutableBufferPointer { o in convolve(convs[1], w, cv.baseAddress!, length: n1, cb.baseAddress!, o.baseAddress!) } }
            }
            convB.withUnsafeBufferPointer { cb in lh.withUnsafeMutableBufferPointer { chain(head, w, cb.baseAddress!, $0.baseAddress!) } }
            for i in 0..<short { cat[i] = newest[i] }
            for i in 0..<3 { cat[short + i] = est[i] }
            for i in 0..<64 { cat[short + 3 + i] = lh[i] }
            cat.withUnsafeBufferPointer { chain(actor, w, $0.baseAddress!, output) }
        }
    }
}

/// AgiBot's deployed X1 walking (rl_walk_leg, legs only) at its own 100 Hz: sim2sim.py's and rl_controller.cc's observation. A gait phase from the time walked since the command
/// last fell under 0.05 (standing: sin 0, cos 1; a stride under way is finished first, which AgiBot's isn't), the command (x 2, y 2, yaw 1), legs' q - default and dq x 0.05, the last action, gyro, Euler roll pitch yaw; 66 frames, oldest first.
/// The command comes through AgiBot's own JoyVelLimiter first (joy_x1.yaml: 0.5 m/s per second ahead, 0.3 sideways, 0.5 rad/s per second turning): without it a sudden stop,
/// or a command hovering about the 0.05 under which it stands, throws it over. The deployed controller's 100 rad/s low-pass on the targets isn't here: training had none, and
/// neither has AgiBot's own sim2sim.
final class X1Locomotion: Locomotion {
    private let net: X1Net
    private let legs: Int, first: Int, frames: Int, features: Int
    private let dt: Double, cycle: Double, standBelow: Double, gain: Double
    private let lo: SIMD3<Double>, hi: SIMD3<Double>, acc: SIMD3<Double>
    private var command = SIMD3<Double>(0, 0, 0)
    private var history: [Float]
    private var action: [Float], raw: [Float]
    private var o: [Float]
    private var phaseT = 0.0
    private(set) var walking = false

    init(_ def: RobotDefinition, _ folder: URL) throws {
        let s = def.locomotion
        frames = s.history ?? 66
        features = s.frame ?? 47
        net = try X1Net(contentsOf: folder.appendingPathComponent(s.policy ?? ""), frames: frames, features: features)
        legs = s.legs ?? 12
        first = s.firstLeg ?? 0
        dt = s.policyDt ?? 0.01
        cycle = s.cycleTime ?? 0.7
        standBelow = s.standBelow ?? 0.05
        gain = s.actionScale ?? 0.5
        let l = s.cmdLo ?? [0, 0, 0], h = s.cmdHi ?? [0, 0, 0]
        lo = SIMD3(l[0], l[1], l[2])
        hi = SIMD3(h[0], h[1], h[2])
        let a = s.acc ?? [1e9, 1e9, 1e9]
        acc = SIMD3(a[0], a[1], a[2]) * dt
        history = [Float](repeating: 0, count: frames * features)
        action = [Float](repeating: 0, count: legs)
        raw = action
        o = [Float](repeating: 0, count: features)
    }

    func reset() {
        history = [Float](repeating: 0, count: frames * features)
        action = [Float](repeating: 0, count: legs)
        command = .zero
        phaseT = 0
        walking = false
    }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        command += simd_clamp(simd_clamp(r.cmd, lo, hi) - command, -acc, acc)
        let c = command
        var standing = simd_length(c) <= standBelow
        if standing && phaseT > 0 {
            // the stride it's in, taken to its end first: AgiBot's controller freezes the phase wherever it is, and a stop mid-stride threw it over
            let half = cycle / 2
            standing = ((phaseT + dt) / half).rounded(.down) != (phaseT / half).rounded(.down)
        }
        phaseT = standing ? 0 : phaseT + dt
        let ph = 2 * Double.pi * phaseT / cycle
        o[0] = Float(sin(ph)); o[1] = Float(cos(ph))
        o[2] = Float(c.x * 2); o[3] = Float(c.y * 2); o[4] = Float(c.z)
        for i in 0..<legs {
            o[5 + i] = Float(qpos[r.qadr[first + i]] - r.def.defaultQ[first + i])
            o[5 + legs + i] = Float(qvel[r.vadr[first + i]] * 0.05)
            o[5 + 2 * legs + i] = action[i]
        }
        for k in 0..<3 { o[5 + 3 * legs + k] = Float(qvel[r.rootV + 3 + k]) }
        let q = qpos + r.rootQ + 3
        let (w, x, y, z) = (q[0], q[1], q[2], q[3])
        o[8 + 3 * legs] = Float(atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        o[9 + 3 * legs] = Float(asin(min(max(2 * (w * y - z * x), -1), 1)))
        o[10 + 3 * legs] = Float(atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        let n = frames * features
        history.withUnsafeMutableBufferPointer { h in
            let p = h.baseAddress!
            memmove(p, p + features, (n - features) * MemoryLayout<Float>.size)
            for i in 0..<features { p[n - features + i] = min(max(o[i], -100), 100) }
            raw.withUnsafeMutableBufferPointer { net.run(UnsafePointer(p), $0.baseAddress!) }
        }
        for i in 0..<legs { action[i] = min(max(raw[i], -100), 100) }
        r.target = r.def.defaultQ
        for i in 0..<legs { r.target[first + i] = r.def.defaultQ[first + i] + Double(action[i]) * gain }
        walking = !standing
    }
}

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
