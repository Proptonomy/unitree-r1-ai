// Depth Pro 2 on the Vision Pro: Core ML timing on the GPU and the Neural Engine (tools/depth_bench/avp_bench/README.md).
// A plain window, no immersive space. It runs once when opened, shows the table, and writes Documents/results.json
// plus the inverse depth of one real robot frame per model and compute unit (Documents/out_<model>_<units>.f16), which
// the Mac compares with its own Core ML output.
import CoreML
import SwiftUI

@main
struct DepthBenchApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

struct Row: Codable {
    var model: String
    var units: String
    var load_s: Double
    var ms_median: Double
    var ms_p90: Double
    var n: Int
    var error: String?
}

@MainActor
final class Bench: ObservableObject {
    @Published var lines: [String] = ["starting…"]
    @Published var done = false
    let H = 352, W = 544
    let models = ["depthpro2-s_352x544_w1", "depthpro2-s_352x544_w4", "depthpro2-b_352x544_w1", "depthpro2-b_352x544_w4"]
    let units: [(String, MLComputeUnits)] = [("gpu", .cpuAndGPU), ("ane", .cpuAndNeuralEngine)]

    func run() async {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        var rows: [Row] = []
        lines = ["thermal: \(ProcessInfo.processInfo.thermalState.rawValue)"]
        guard let frameURL = Bundle.main.url(forResource: "frame_352x544", withExtension: "f16"),
              let frame = try? Data(contentsOf: frameURL) else { lines.append("frame missing"); done = true; return }
        for name in models {
            for (uname, cu) in units {
                let row = await Task.detached(priority: .userInitiated) { [H, W] in
                    Bench.measure(name: name, uname: uname, cu: cu, frame: frame, H: H, W: W, docs: docs)
                }.value
                rows.append(row)
                lines.append(String(format: "%@ %@  %.1f ms (p90 %.1f), load %.1f s %@", name, uname, row.ms_median, row.ms_p90,
                                    row.load_s, row.error ?? ""))
                let enc = JSONEncoder()
                enc.outputFormatting = .prettyPrinted
                try? enc.encode(rows).write(to: docs.appendingPathComponent("results.json"))
            }
        }
        lines.append("thermal: \(ProcessInfo.processInfo.thermalState.rawValue)")
        lines.append("done: Documents/results.json")
        done = true
    }

    nonisolated static func measure(name: String, uname: String, cu: MLComputeUnits, frame: Data, H: Int, W: Int, docs: URL) -> Row {
        var row = Row(model: name, units: uname, load_s: 0, ms_median: 0, ms_p90: 0, n: 0)
        do {
            guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else { throw NSError(domain: "missing \(name)", code: 1) }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = cu
            let t0 = Date()
            let model = try MLModel(contentsOf: url, configuration: cfg)
            let arr = try MLMultiArray(shape: [1, 3, NSNumber(value: H), NSNumber(value: W)], dataType: .float16)
            frame.withUnsafeBytes { src in
                arr.withUnsafeMutableBytes { dst, _ in dst.copyMemory(from: UnsafeRawBufferPointer(rebasing: src[0..<min(src.count, dst.count)])) }
            }
            let input = try MLDictionaryFeatureProvider(dictionary: ["frame": MLFeatureValue(multiArray: arr)])
            let stateful = name.hasSuffix("_w4")
            let state = stateful ? model.makeState() : nil
            func step() throws -> MLFeatureProvider {
                if let state { return try model.prediction(from: input, using: state) }
                return try model.prediction(from: input)
            }
            var out = try step()  // first prediction compiles for the device
            row.load_s = Date().timeIntervalSince(t0)
            for _ in 0..<8 { out = try step() }
            var ms: [Double] = []
            for _ in 0..<40 {
                let t = Date()
                out = try step()
                ms.append(Date().timeIntervalSince(t) * 1000)
            }
            ms.sort()
            row.ms_median = ms[ms.count / 2]
            row.ms_p90 = ms[Int(Double(ms.count) * 0.9)]
            row.n = ms.count
            if let inv = out.featureValue(for: "inverse_depth")?.multiArrayValue {
                var bytes = Data(count: inv.count * 2)
                if inv.dataType == .float16 {
                    inv.withUnsafeBytes { src in bytes.withUnsafeMutableBytes { $0.copyMemory(from: UnsafeRawBufferPointer(rebasing: src[0..<min(src.count, $0.count)])) } }
                } else {
                    bytes.withUnsafeMutableBytes { dst in
                        let p = dst.bindMemory(to: Float16.self)
                        for i in 0..<inv.count { p[i] = Float16(inv[i].floatValue) }
                    }
                }
                try bytes.write(to: docs.appendingPathComponent("out_\(name)_\(uname).f16"))
            }
        } catch {
            row.error = "\(error)"
        }
        return row
    }
}

struct ContentView: View {
    @StateObject var bench = Bench()
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Depth Pro 2 on Core ML").font(.title)
            ForEach(Array(bench.lines.enumerated()), id: \.offset) { _, l in Text(l).font(.system(.body, design: .monospaced)) }
            if !bench.done { ProgressView() }
        }
        .padding(30)
        .task { await bench.run() }
    }
}
