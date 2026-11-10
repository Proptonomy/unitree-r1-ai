import Foundation
import simd

/// A robot is a model, a policy and a joint map. This is the map, as tools/robots.py writes it next to the model: everything the app knows about a robot that isn't in the .mjb.
struct RobotDefinition: Decodable {
    struct BodyGeometry: Decodable { var shoulderZ, shoulderX, armM, forearmM, pelvisZ: Double }
    struct WalkLimits: Decodable { var forward, back, side, turn: Double }
    struct AnklePair: Decodable { var a, b: Int; var m: [Double] }
    struct LocomotionSpec: Decodable {
        var type: String        // groot | mlp_816 | lstm_phase | mlp_gait | r1_gait | x1_dh | mlp_velocity | mime
        var balance: String?, walk: String?, cmdLo: [Double]?, cmdHi: [Double]?
        var policy: String?, layers: [[Int]]?, memory: Int?, actionIdx: [Int]?, defaultIsaac: [Double]?, scaleIsaac: [Double]?, controlDof: [Int]?, controlAct: [Int]?, cmdScale: [Double]?
        // the R1 firmware's gait scheme (830/831): sim/mujoco-web's R1GaitDriver
        var obsIdx: [Int]?, gaitActIdx: [Int]?, policyMotor: [Int]?, defaultPolicy: [Double]?, velRange: [Double]?, vxLimit: Double?, coupling: Double?, deadband: Double?, acc: [Double]?
        var lstmInputs: Int?, lstmHidden: Int?, phasePeriod: Double?, legs: Int?, angVelScale: Double?, dofPosScale: Double?, dofVelScale: Double?, actionScale: Double?, firstLeg: Int?, gaitFrequency: Double?
        /// A policy at its own rate rather than the 50 Hz tick: Humanoid steps it on the substep clock (the X1's 100 Hz, the Berkeley Humanoid Lite's 25 Hz). Nil: once a tick.
        var policyDt: Double?
        // AgiBot's X1 (x1_dh): frames of history, features per frame, gait cycle, and the command under which it stands
        var history: Int?, frame: Int?, cycleTime: Double?, standBelow: Double?
    }

    var id: String
    var name: String
    var heightM: Double
    /// "simulated": physics and a policy keep it up. "mime": a kinematic puppet, and it says so wherever it's offered.
    var balance: String
    var note: String
    var motors: [String]
    var kp: [Double], kd: [Double], defaultQ: [Double]
    var armMotors: [[Int]]
    var armJointNames: [String]
    var armRestLeft: [Double], armMirror: [Double]
    var overrideKp: Double, overrideKd: Double
    var handJoints: [String]
    var handKp: Double, handKd: Double
    var handClosedLeft: [Double]
    var handMirrorIndex: Int
    var geometry: BodyGeometry
    var placeZ: Double, fellZ: Double, standHeight: Double, maxCrouch: Double
    /// The soles' contact time constant, where MuJoCo's default 0.02 lets a loaded foot creep (the G1 slid 11% of the way it walked). Nil: the model's own.
    var footTimeconst: Double?
    /// The arm IK's weights for the hand's turn and the rest pose, where the G1's don't suit the arm (ArmIK.rotWeight, postureWeight). Nil: the G1's.
    var ikRotW: Double?, ikPostureW: Double?
    var walk: WalkLimits
    var locomotion: LocomotionSpec
    /// A second net for while a person's arms are copied (or it waves), where `locomotion` drives the arms itself: the R1 AIR's 831 beside its own 830. Nil: one net throughout.
    var locomotionArms: LocomotionSpec?
    var anklePairs: [AnklePair]

    var isMime: Bool { balance != "simulated" }

    static func load(_ folder: URL) throws -> RobotDefinition {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(RobotDefinition.self, from: Data(contentsOf: folder.appendingPathComponent("robot.json")))
    }
}

/// unitree_rl_gym's deployed policies: one LSTM layer as PyTorch has it, then an MLP. Keeps its memory between calls. Layout: tools/robots.py's h1_policy.
final class LSTMPolicy {
    private let data: [Float]
    let inputs: Int, hidden: Int
    private var h: [Float], c: [Float]
    private var gates: [Float], scratch: [Float]
    private let wIH = 0, wHH: Int, bIH: Int, bHH: Int
    private let actor: [(rows: Int, cols: Int, w: Int, b: Int)]
    let outputs: Int

    init(contentsOf url: URL, inputs: Int, hidden: Int, layers: [[Int]]) throws {
        let raw = try Data(contentsOf: url)
        data = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        self.inputs = inputs
        self.hidden = hidden
        wHH = 4 * hidden * inputs
        bIH = wHH + 4 * hidden * hidden
        bHH = bIH + 4 * hidden
        var at = bHH + 4 * hidden
        var built: [(rows: Int, cols: Int, w: Int, b: Int)] = []
        for s in layers {
            built.append((s[0], s[1], at, at + s[0] * s[1]))
            at += s[0] * s[1] + s[0]
        }
        actor = built
        guard at == data.count, let last = layers.last else {
            throw NSError(domain: "LSTMPolicy", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(url.lastPathComponent): \(data.count) floats, expected \(at)"])
        }
        outputs = last[0]
        h = [Float](repeating: 0, count: hidden)
        c = h
        gates = [Float](repeating: 0, count: 4 * hidden)
        scratch = [Float](repeating: 0, count: (layers.map { $0[0] }.max() ?? 0) + 8 * hidden)
    }

    func reset() {
        for i in 0..<hidden { h[i] = 0; c[i] = 0 }
    }

    func run(_ x: UnsafePointer<Float>, _ out: UnsafeMutablePointer<Float>) {
        let n = hidden
        let sigmoid: (Float) -> Float = { 1 / (1 + expf(-$0)) }
        data.withUnsafeBufferPointer { w in
            h.withUnsafeBufferPointer { hp in
                gates.withUnsafeMutableBufferPointer { g in
                    scratch.withUnsafeMutableBufferPointer { sc in
                        denseLayer(w.baseAddress! + wIH, w.baseAddress! + bIH, 4 * n, inputs, x, g.baseAddress!)
                        denseLayer(w.baseAddress! + wHH, w.baseAddress! + bHH, 4 * n, n, hp.baseAddress!, sc.baseAddress!)
                        for k in 0..<(4 * n) { g[k] += sc[k] }
                    }
                }
            }
        }
        for k in 0..<n {
            // PyTorch's order: input, forget, cell, output
            c[k] = sigmoid(gates[n + k]) * c[k] + sigmoid(gates[k]) * tanhf(gates[2 * n + k])
            h[k] = sigmoid(gates[3 * n + k]) * tanhf(c[k])
        }
        data.withUnsafeBufferPointer { w in
            scratch.withUnsafeMutableBufferPointer { sc in
                var from: [Float] = h
                for (i, l) in actor.enumerated() {
                    let to = i == actor.count - 1 ? out : sc.baseAddress!
                    from.withUnsafeBufferPointer { denseLayer(w.baseAddress! + l.w, w.baseAddress! + l.b, l.rows, l.cols, $0.baseAddress!, to) }
                    if i < actor.count - 1 {
                        for k in 0..<l.rows where to[k] < 0 { to[k] = expf(to[k]) - 1 }
                        from = Array(UnsafeBufferPointer(start: to, count: l.rows))
                    }
                }
            }
        }
    }
}

/// A plain feed-forward network: Gemm, ELU between, as both the R1's policies are. Same arithmetic as Policy.swift's. Rows first, weights then bias per layer.
final class MLP {
    private struct Layer { let rows: Int, cols: Int, weight: Int, bias: Int }
    private let data: [Float]
    private let layers: [Layer]
    private var a: [Float], b: [Float]
    let outputs: Int

    /// shapes: [[rows, cols], ...] as the ONNX's weight matrices are.
    init(contentsOf url: URL, shapes: [[Int]]) throws {
        let raw = try Data(contentsOf: url)
        data = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        var at = 0
        var built = [Layer]()
        for s in shapes {
            built.append(Layer(rows: s[0], cols: s[1], weight: at, bias: at + s[0] * s[1]))
            at += s[0] * s[1] + s[0]
        }
        layers = built
        guard at == data.count, let widest = shapes.map({ $0[0] }).max() else {
            throw NSError(domain: "MLP", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(url.lastPathComponent): \(data.count) floats, expected \(at)"])
        }
        a = [Float](repeating: 0, count: widest)
        b = a
        outputs = shapes.last![0]
    }

    func run(_ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>) {
        a.withUnsafeMutableBufferPointer { ap in
            b.withUnsafeMutableBufferPointer { bp in
                data.withUnsafeBufferPointer { w in
                    var from = input
                    var next = ap.baseAddress!, spare = bp.baseAddress!
                    for (i, l) in layers.enumerated() {
                        let to = i == layers.count - 1 ? output : next
                        denseLayer(w.baseAddress! + l.weight, w.baseAddress! + l.bias, l.rows, l.cols, from, to)
                        if i < layers.count - 1 {
                            for k in 0..<l.rows where to[k] < 0 { to[k] = expf(to[k]) - 1 }
                            from = UnsafePointer(to)
                            swap(&next, &spare)
                        }
                    }
                }
            }
        }
    }
}
