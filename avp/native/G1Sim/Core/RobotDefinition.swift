import Foundation
import simd

/// A robot is a model, a policy and a joint map. This is the map, as tools/robots.py writes it next to the model: everything the app knows about a robot that isn't in the .mjb.
struct RobotDefinition: Decodable {
    struct BodyGeometry: Decodable { var shoulderZ, shoulderX, armM, forearmM, pelvisZ: Double }
    struct WalkLimits: Decodable { var forward, back, side, turn: Double }
    struct AnklePair: Decodable { var a, b: Int; var m: [Double] }
    struct LocomotionSpec: Decodable {
        var type: String        // groot | mlp_816 | mime
        var balance: String?, walk: String?, cmdLo: [Double]?, cmdHi: [Double]?
        var policy: String?, layers: [[Int]]?, memory: Int?, actionIdx: [Int]?, defaultIsaac: [Double]?, scaleIsaac: [Double]?, controlDof: [Int]?, controlAct: [Int]?, cmdScale: [Double]?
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
    var walk: WalkLimits
    var locomotion: LocomotionSpec
    var anklePairs: [AnklePair]

    var isMime: Bool { balance != "simulated" }

    static func load(_ folder: URL) throws -> RobotDefinition {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(RobotDefinition.self, from: Data(contentsOf: folder.appendingPathComponent("robot.json")))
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
