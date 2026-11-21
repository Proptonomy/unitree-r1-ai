// The robot-frame-to-metres path, with no UI: the same steps as tools/depth_bench (gt_wall_eval.view, new_models.DP2CoreML,
// r1ai.recon.live.floor_scale), so check.sh can run this file on the Mac against Python's numbers.
//
//   raw fisheye (1280 x 720) -> rectified 518 x 336 pinhole (bundled remap table) -> edge-padded 544 x 352 fp16
//   -> Depth Pro 2 (Core ML) -> inverse depth -> metres = f / (518 * inv) -> floor scaling (the robot's camera height
//   and pitch are known, so the floor in view says what the model's metres should be)
import CoreGraphics
import CoreML
import Foundation
import ImageIO
import simd

struct CameraInfo: Codable, Sendable {
    var width: Int, height: Int, f: Double, pitch_deg: Double, height_m: Double
    var src_width: Int, src_height: Int, pad_width: Int, pad_height: Int
}

/// RGBA or BGRA bytes of one raw camera frame.
struct RawFrame {
    var base: UnsafeRawPointer
    var width: Int, height: Int, bytesPerRow: Int
    var bgra: Bool
}

// MARK: - rectification

/// The bench's Rectifier as a lookup: per output pixel, the four source neighbours' offset and the bilinear weights.
final class Rectifier: @unchecked Sendable {
    let cam: CameraInfo
    private let map: [Float]  // (u, v) per output pixel in the 1280 x 720 source, -1 outside the lens
    private var built: (w: Int, h: Int, bpr: Int)? = nil
    private var off: [Int32] = [], ax: [Float] = [], ay: [Float] = []
    let ok: [Bool]

    init(cam: CameraInfo, mapURL: URL) throws {
        self.cam = cam
        let d = try Data(contentsOf: mapURL)
        var m = [Float](repeating: 0, count: cam.width * cam.height * 2)
        _ = m.withUnsafeMutableBytes { d.copyBytes(to: $0) }
        map = m
        ok = (0..<(cam.width * cam.height)).map { m[2 * $0] >= 0 }
    }

    /// A frame of another size than the table's (the bridge's ?width=) scales the coordinates: the fisheye model
    /// scales with the image, as Rectifier's model.scaled(w, h).
    private func build(w: Int, h: Int, bpr: Int) {
        let n = cam.width * cam.height
        off = .init(repeating: 0, count: n); ax = .init(repeating: 0, count: n); ay = .init(repeating: 0, count: n)
        let sx = Float(w) / Float(cam.src_width), sy = Float(h) / Float(cam.src_height)
        for i in 0..<n where ok[i] {
            // remap(): uu = clip(u - 0.5, 0, w - 1.001), x0 = floor(uu)
            let uu = min(max(map[2 * i] * sx - 0.5, 0), Float(w) - 1.001)
            let vv = min(max(map[2 * i + 1] * sy - 0.5, 0), Float(h) - 1.001)
            let x0 = Int(uu), y0 = Int(vv)
            off[i] = Int32(y0 * bpr + x0 * 4)
            ax[i] = uu - Float(x0); ay[i] = vv - Float(y0)
        }
        built = (w, h, bpr)
    }

    /// Writes the rectified view as RGBA8 (width x height, for the texture) and the model's input: planar RGB in 0...1,
    /// fp16, edge-padded to pad_height x pad_width (np.pad mode="edge"), outside the lens black as in remap().
    func run(_ f: RawFrame, rgba: UnsafeMutablePointer<UInt8>, input: MLMultiArray) {
        if built == nil || built! != (f.width, f.height, f.bytesPerRow) { build(w: f.width, h: f.height, bpr: f.bytesPerRow) }
        let W = cam.width, H = cam.height, PW = cam.pad_width, PH = cam.pad_height
        let src = f.base.assumingMemoryBound(to: UInt8.self)
        let (r, b) = f.bgra ? (2, 0) : (0, 2)
        let bpr = f.bytesPerRow
        for i in 0..<(W * H) {
            var px: (UInt8, UInt8, UInt8) = (0, 0, 0)
            if ok[i] {
                let o = Int(off[i]), wx = ax[i], wy = ay[i]
                let w00 = (1 - wx) * (1 - wy), w01 = wx * (1 - wy), w10 = (1 - wx) * wy, w11 = wx * wy
                @inline(__always) func s(_ c: Int) -> UInt8 {
                    let v = Float(src[o + c]) * w00 + Float(src[o + 4 + c]) * w01 + Float(src[o + bpr + c]) * w10 + Float(src[o + bpr + 4 + c]) * w11
                    return UInt8(min(max(v + 0.5, 0), 255))
                }
                px = (s(r), s(1), s(b))
            }
            rgba[4 * i] = px.0; rgba[4 * i + 1] = px.1; rgba[4 * i + 2] = px.2; rgba[4 * i + 3] = 255
        }
        input.withUnsafeMutableBytes { raw, strides in
            let p = raw.bindMemory(to: Float16.self)
            let cs = strides[1], ys = strides[2], xs = strides[3]
            var lut = [Float16](repeating: 0, count: 256)
            for k in 0..<256 { lut[k] = Float16(Float(k) / 255) }
            for y in 0..<PH {
                let sy = min(y, H - 1)
                for x in 0..<PW {
                    let i = 4 * (sy * W + min(x, W - 1))
                    let o = y * ys + x * xs
                    p[o] = lut[Int(rgba[i])]; p[o + cs] = lut[Int(rgba[i + 1])]; p[o + 2 * cs] = lut[Int(rgba[i + 2])]
                }
            }
        }
    }
}

/// Decodes a JPEG (the bridge's /api/frame.jpg, check.sh's frame) to RGBA8.
func decodeJPEG(_ data: Data) -> (bytes: [UInt8], width: Int, height: Int)? {
    guard let src = CGImageSourceCreateWithData(data as CFData, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let w = img.width, h = img.height
    var bytes = [UInt8](repeating: 0, count: w * h * 4)
    let ok = bytes.withUnsafeMutableBytes { buf -> Bool in
        guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        return true
    }
    return ok ? (bytes, w, h) : nil
}

// MARK: - the model

final class DepthModel: @unchecked Sendable {
    let name: String
    let model: MLModel
    let stateful: Bool
    private var state: MLState?

    init(url: URL, name: String, units: MLComputeUnits) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        model = try MLModel(contentsOf: url, configuration: cfg)
        self.name = name
        stateful = !model.modelDescription.stateDescriptionsByName.isEmpty
    }

    /// A new stream: the 4-frame window forgets the frames before (a new video, a loop, another source).
    func reset() { state = nil }

    func predict(_ input: MLMultiArray) throws -> MLMultiArray {
        let fp = try MLDictionaryFeatureProvider(dictionary: ["frame": MLFeatureValue(multiArray: input)])
        let out: MLFeatureProvider
        if stateful {
            if state == nil { state = model.makeState() }
            out = try model.prediction(from: fp, using: state!)
        } else {
            out = try model.prediction(from: fp)
        }
        guard let inv = out.featureValue(for: "inverse_depth")?.multiArrayValue else {
            throw NSError(domain: "R1Depth", code: 2, userInfo: [NSLocalizedDescriptionKey: "no inverse_depth output"])
        }
        return inv
    }
}

// MARK: - metres

/// Metres along the optical axis from the model's inverse depth, cropped to the unpadded view: f / (width * inv), NaN
/// where inv <= 0 (DP2CoreML).
func metresFromInverse(_ inv: MLMultiArray, cam: CameraInfo, into d: inout [Float]) {
    let W = cam.width, H = cam.height
    let f = Float(cam.f), Wf = Float(W)
    let n = inv.shape.count
    let ys = inv.strides[n - 2].intValue, xs = inv.strides[n - 1].intValue
    if d.count != W * H { d = .init(repeating: .nan, count: W * H) }
    inv.withUnsafeBytes { raw in
        if inv.dataType == .float16 {
            let p = raw.bindMemory(to: Float16.self)
            for y in 0..<H { for x in 0..<W { let v = Float(p[y * ys + x * xs]); d[y * W + x] = v > 0 ? f / (Wf * v) : .nan } }
        } else {
            let p = raw.bindMemory(to: Float.self)
            for y in 0..<H { for x in 0..<W { let v = p[y * ys + x * xs]; d[y * W + x] = v > 0 ? f / (Wf * v) : .nan } }
        }
    }
}

/// The rectified camera's geometry: rays, the floor, and the body frame (forward, left/right, up).
struct Geometry: Sendable {
    let cam: CameraInfo
    let rx: [Float], ry: [Float]  // camera ray per pixel (x right, y down, z = 1), pixel centres
    let floorDepth: [Float]  // z-depth at which the ray meets the floor; inf above the horizon
    let floorRegion: [Bool]  // below_horizon (>= 30 degrees down) and the floor nearer than FLOOR_MAX_M (4 m)
    let inLens: [Bool]  // at least 6 px inside the lens: the black border reads as something close
    let sinP: Float, cosP: Float

    init(cam: CameraInfo, ok: [Bool]) {
        self.cam = cam
        let W = cam.width, H = cam.height, f = Float(cam.f)
        let th = Float(cam.pitch_deg * .pi / 180)
        sinP = sin(th); cosP = cos(th)
        var rx = [Float](repeating: 0, count: W * H), ry = rx, fd = rx
        var reg = [Bool](repeating: false, count: W * H)
        for v in 0..<H {
            for u in 0..<W {
                let i = v * W + u
                let x = (Float(u) + 0.5 - Float(W) / 2) / f, y = (Float(v) + 0.5 - Float(H) / 2) / f
                rx[i] = x; ry[i] = y
                let down = sinP + y * cosP
                fd[i] = down > 1e-6 ? Float(cam.height_m) / down : .infinity
                let norm = (x * x + y * y + 1).squareRoot()
                reg[i] = ok[i] && down / norm >= 0.5 && fd[i] < 4.0
            }
        }
        self.rx = rx; self.ry = ry; floorDepth = fd; floorRegion = reg
        // ok eroded by a 13 x 13 square, separably
        let r = 6
        var rows = [Bool](repeating: false, count: W * H), lens = rows
        for v in 0..<H { for u in 0..<W { var all = true; for k in max(0, u - r)...min(W - 1, u + r) where !ok[v * W + k] { all = false; break }; rows[v * W + u] = all } }
        for v in 0..<H { for u in 0..<W { var all = true; for k in max(0, v - r)...min(H - 1, v + r) where !rows[k * W + u] { all = false; break }; lens[v * W + u] = all } }
        inLens = lens
    }

    /// Body frame for z-depth d at pixel i: forward along the floor, right, height above the floor.
    @inline(__always) func body(_ i: Int, _ d: Float) -> (fwd: Float, right: Float, up: Float) {
        let y = ry[i]
        return (d * (cosP - y * sinP), d * rx[i], Float(cam.height_m) - d * (sinP + y * cosP))
    }
}

struct FloorFit: Sendable { var scale: Float; var inliers: Float; var floorPx: Int }

/// floor_scale(kind="metric"): s = median(floor depth / predicted) over the floor region, then the share within 15 %.
func floorScale(_ d: [Float], geo: Geometry) -> FloorFit? {
    var ratios: [Float] = []
    ratios.reserveCapacity(60_000)
    var idx: [Int] = []
    idx.reserveCapacity(60_000)
    for i in 0..<d.count where geo.floorRegion[i] {
        let p = d[i]
        if p.isFinite && p > 0 { ratios.append(geo.floorDepth[i] / p); idx.append(i) }
    }
    let n = ratios.count
    if n < 200 { return nil }
    let sorted = ratios.sorted()
    let s = n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    var inl = 0
    for k in 0..<n where abs(d[idx[k]] * s / geo.floorDepth[idx[k]] - 1) < 0.15 { inl += 1 }
    return FloorFit(scale: s, inliers: Float(inl) / Float(n), floorPx: n)
}

/// How far the nearest thing in the robot's walking path is: points 15 cm to 1.25 m above the floor (the R1 is about 1.2 m tall; the floor at the
/// bottom edge of the view reads up to 10 cm high), within 35 cm of
/// the centre line, ahead of the robot; the 25th nearest pixel so a few stray ones don't count.
func nearestInPath(_ d: [Float], geo: Geometry, halfWidth: Float = 0.35) -> Float? {
    var c: [Float] = []
    for i in stride(from: 0, to: d.count, by: 1) {
        let z = d[i]
        guard z.isFinite, z > 0, z < 12 else { continue }
        let b = geo.body(i, z)
        if b.fwd > 0.15 && abs(b.right) < halfWidth && b.up > 0.15 && b.up < 1.25 { c.append(b.fwd) }
    }
    if c.count < 25 { return nil }
    c.sort()
    return c[24]
}
