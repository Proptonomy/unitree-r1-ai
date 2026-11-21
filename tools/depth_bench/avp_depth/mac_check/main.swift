// check.sh: R1Depth/DepthCore.swift on the Mac, the robot frame in check/ through the app's own code, written next to
// Python's result for the same frame (prepare.py) for compare.py.
import CoreML
import Foundation

let here = URL(fileURLWithPath: CommandLine.arguments[1])
let cam = try JSONDecoder().decode(CameraInfo.self, from: Data(contentsOf: here.appendingPathComponent("Resources/camera.json")))
let rect = try Rectifier(cam: cam, mapURL: here.appendingPathComponent("Resources/rect_map.f32"))
let geo = Geometry(cam: cam, ok: rect.ok)
let compiled = try MLModel.compileModel(at: here.appendingPathComponent("check/s_w1.mlpackage"))
let model = try DepthModel(url: compiled, name: "s_w1", units: .cpuAndGPU)
guard let jpg = decodeJPEG(try Data(contentsOf: here.appendingPathComponent("check/frame.jpg"))) else { fatalError("jpeg") }
let bytes = jpg.bytes, w = jpg.width, h = jpg.height
var rgba = [UInt8](repeating: 0, count: cam.width * cam.height * 4)
let input = try MLMultiArray(shape: [1, 3, NSNumber(value: cam.pad_height), NSNumber(value: cam.pad_width)], dataType: .float16)
var d: [Float] = []
var times: [Double] = []
for _ in 0..<20 {
    let t0 = Date()
    bytes.withUnsafeBytes { b in
        rgba.withUnsafeMutableBufferPointer { rect.run(RawFrame(base: b.baseAddress!, width: w, height: h, bytesPerRow: w * 4, bgra: false), rgba: $0.baseAddress!, input: input) }
    }
    let t1 = Date()
    let inv = try model.predict(input)
    let t2 = Date()
    metresFromInverse(inv, cam: cam, into: &d)
    let fit = floorScale(d, geo: geo)
    let near = nearestInPath(d.map { $0 * (fit?.scale ?? 1) }, geo: geo)
    let t3 = Date()
    times.append(contentsOf: [t1.timeIntervalSince(t0), t2.timeIntervalSince(t1), t3.timeIntervalSince(t2)].map { $0 * 1000 })
    if times.count == 60 { print("fit", fit as Any, "nearest in path", near as Any) }
}
func med(_ k: Int) -> Double { let v = stride(from: k, to: times.count, by: 3).map { times[$0] }.sorted(); return v[v.count / 2] }
print(String(format: "ms median: rectify+input %.2f, model %.2f, metres+floor+path %.2f", med(0), med(1), med(2)))
let fit = floorScale(d, geo: geo)!
try d.withUnsafeBytes { try Data($0).write(to: here.appendingPathComponent("check/swift_raw.f32")) }
try d.map { $0 * fit.scale }.withUnsafeBytes { try Data($0).write(to: here.appendingPathComponent("check/swift_scaled.f32")) }
try rgba.withUnsafeBytes { try Data($0).write(to: here.appendingPathComponent("check/swift_rgba.u8")) }
