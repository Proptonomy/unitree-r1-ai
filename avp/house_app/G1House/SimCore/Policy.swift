import Accelerate
import Foundation

/// One of GR00T-WholeBodyControl's lower-body networks, the exact ONNX graph in plain Swift:
///
///     e = estimator(obs)                      516 -> 256 -> 256 -> 35, ELU between
///     actor(concat(obs[-86:], e[:3], normalize(e[3:])))     121 -> 512 -> 256 -> 256 -> 15, ELU between
///
/// All float32, as the ONNX is. normalize divides by max(L2 norm, 1e-12). tools/check_policy compares it to onnxruntime on recorded inputs.
final class Policy {
    static let inputSize = 516
    static let frameSize = 86
    static let outputSize = 15

    private struct Layer {
        let rows: Int, cols: Int, weight: Int, bias: Int
    }

    private let data: [Float]
    private let estimator: [Layer]
    private let actor: [Layer]
    private var scratch: [[Float]]
    private var estimate = [Float](repeating: 0, count: 35)
    private var actorInput = [Float](repeating: 0, count: 121)

    init(contentsOf url: URL) throws {
        let raw = try Data(contentsOf: url)
        data = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        var at = 0
        func layers(_ shape: [(Int, Int)]) -> [Layer] {
            shape.map { rows, cols in
                defer { at += rows * cols + rows }
                return Layer(rows: rows, cols: cols, weight: at, bias: at + rows * cols)
            }
        }
        estimator = layers([(256, 516), (256, 256), (35, 256)])
        actor = layers([(512, 121), (256, 512), (256, 256), (15, 256)])
        guard at == data.count else {
            throw NSError(domain: "Policy", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(url.lastPathComponent): \(data.count) floats, expected \(at)"])
        }
        scratch = [[Float](repeating: 0, count: 512), [Float](repeating: 0, count: 512)]
    }

    /// Gemm with transB: y = W x + b.
    private func gemm(_ l: Layer, _ x: UnsafePointer<Float>, _ y: UnsafeMutablePointer<Float>) {
        data.withUnsafeBufferPointer { w in
            vDSP_mmul(w.baseAddress! + l.weight, 1, x, 1, y, 1, vDSP_Length(l.rows), 1, vDSP_Length(l.cols))
            vDSP_vadd(y, 1, w.baseAddress! + l.bias, 1, y, 1, vDSP_Length(l.rows))
        }
    }

    /// ELU with alpha 1.
    @inline(__always) private func elu(_ x: UnsafeMutablePointer<Float>, _ n: Int) {
        for i in 0..<n where x[i] < 0 { x[i] = expf(x[i]) - 1 }
    }

    private func mlp(_ layers: [Layer], _ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>) {
        scratch.withUnsafeMutableBufferPointer { s in
            s[0].withUnsafeMutableBufferPointer { a in
                s[1].withUnsafeMutableBufferPointer { b in
                    var from = UnsafePointer(input)
                    var buffers = (a.baseAddress!, b.baseAddress!)
                    for (i, l) in layers.enumerated() {
                        if i == layers.count - 1 {
                            gemm(l, from, output)
                        } else {
                            gemm(l, from, buffers.0)
                            elu(buffers.0, l.rows)
                            from = UnsafePointer(buffers.0)
                            buffers = (buffers.1, buffers.0)
                        }
                    }
                }
            }
        }
    }

    func run(_ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>) {
        estimate.withUnsafeMutableBufferPointer { e in
            mlp(estimator, input, e.baseAddress!)
            var sum: Float = 0
            for i in 3..<35 { sum += e[i] * e[i] }
            let norm = max(sqrtf(sum), 1e-12)
            actorInput.withUnsafeMutableBufferPointer { a in
                for i in 0..<Self.frameSize { a[i] = input[Self.inputSize - Self.frameSize + i] }
                for i in 0..<3 { a[Self.frameSize + i] = e[i] }
                for i in 3..<35 { a[Self.frameSize + i] = e[i] / norm }
                mlp(actor, a.baseAddress!, output)
            }
        }
    }
}
