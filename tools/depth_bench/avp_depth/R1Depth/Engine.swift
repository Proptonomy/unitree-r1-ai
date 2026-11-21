// Frames in, a textured 3D surface out, on one background thread: the bundled recording (paced to its own clock, frames
// dropped when the model is behind) or the robot's bridge (GET /api/frame.jpg only: this app never sends the robot a
// command), then DepthCore's steps, then the mesh and the tinted texture the renderer copies in.
import AVFoundation
import CoreML
import Foundation
import simd

enum SourceKind: String, CaseIterable, Identifiable, Sendable {
    case recording = "Office walk (recorded)"
    case robot = "Robot, live"
    var id: String { rawValue }
}

enum ModelChoice: String, CaseIterable, Identifiable, Sendable {
    case sANE = "S · 4-frame · Neural Engine"
    case sGPU = "S · 1-frame · GPU"
    case bGPU = "B · 4-frame · GPU"
    var id: String { rawValue }
    var file: String {
        switch self {
        case .sANE: "depthpro2-s_352x544_w4"
        case .sGPU: "depthpro2-s_352x544_w1"
        case .bGPU: "depthpro2-b_352x544_w4"
        }
    }
    var units: MLComputeUnits { self == .sANE ? .cpuAndNeuralEngine : .cpuAndGPU }
    var blurb: String {
        switch self {
        case .sANE: "steadiest for its cost, leaves the GPU to rendering (37 ms on this headset)"
        case .sGPU: "lowest latency, flickers more (12 ms)"
        case .bGPU: "most accurate walls, slowest (50 ms)"
        }
    }
}

enum Beyond: String, CaseIterable, Identifiable, Sendable {
    case dim = "Dim"
    case hide = "Hide"
    var id: String { rawValue }
}

/// What the crown and the panel set: read by the engine for every frame.
struct Look: Sendable, Equatable {
    var probe: Float = 2.2  // metres along the floor from the robot
    var beyond: Beyond = .dim
    var warn: Float = 0.8  // things in the path nearer than this turn orange
}

struct Vertex { var pos: SIMD3<Float>; var uv: SIMD2<Float> }  // 32-byte stride: position at 0, uv at 16

final class MeshFrame: @unchecked Sendable {
    var vertices: [Vertex] = [], indices: [UInt32] = [], rgba: [UInt8] = []
    var bmin = SIMD3<Float>(repeating: 0), bmax = SIMD3<Float>(repeating: 0)
}

struct Stats: Sendable {
    var fps = 0.0, modelMs = 0.0, totalMs = 0.0
    var scale: Float? = nil, inliers: Float? = nil, floorSeen = false
    var nearest: Float? = nil
    var frames = 0
}

let gridStep = 2

final class Engine: @unchecked Sendable {
    let cam: CameraInfo
    let rect: Rectifier
    let geo: Geometry
    let gw: Int, gh: Int
    private let lock = NSLock()
    private var _look = Look(), _frozen = false, gen = 0
    private var lastRGB: [UInt8] = [], lastDepth: [Float] = [], lastStats = Stats()
    var onFrame: (@Sendable (MeshFrame, Stats) -> Void)?
    var onStatus: (@Sendable (String) -> Void)?
    let log: Log

    var look: Look { get { lock.withLock { _look } } set { lock.withLock { _look = newValue } } }
    var frozen: Bool { get { lock.withLock { _frozen } } set { lock.withLock { _frozen = newValue } } }

    init(log: Log) throws {
        self.log = log
        guard let cj = Bundle.main.url(forResource: "camera", withExtension: "json"),
              let mp = Bundle.main.url(forResource: "rect_map", withExtension: "f32") else {
            throw NSError(domain: "R1Depth", code: 1, userInfo: [NSLocalizedDescriptionKey: "camera.json / rect_map.f32 missing (prepare.py)"])
        }
        cam = try JSONDecoder().decode(CameraInfo.self, from: Data(contentsOf: cj))
        rect = try Rectifier(cam: cam, mapURL: mp)
        geo = Geometry(cam: cam, ok: rect.ok)
        gw = (cam.width + gridStep - 1) / gridStep
        gh = (cam.height + gridStep - 1) / gridStep
    }

    private func alive(_ g: Int) -> Bool { lock.withLock { gen == g } }

    func stop() { lock.withLock { gen += 1 } }

    func start(source: SourceKind, model choice: ModelChoice, bridge: String, token: String) {
        let g: Int = lock.withLock { gen += 1; return gen }
        let t = Thread { [self] in
            onStatus?("loading \(choice.rawValue)…")
            guard let url = Bundle.main.url(forResource: choice.file, withExtension: "mlmodelc") else {
                onStatus?("model \(choice.file) not in the app (prepare.py)"); return
            }
            do {
                let t0 = Date()
                let m = try DepthModel(url: url, name: choice.file, units: choice.units)
                log.write(["event": "model", "name": choice.file, "units": choice == .sANE ? "ane" : "gpu", "load_s": Date().timeIntervalSince(t0)])
                guard alive(g) else { return }
                switch source {
                case .recording: runRecording(m, g)
                case .robot: runRobot(m, g, bridge: bridge, token: token)
                }
            } catch {
                onStatus?("model failed: \(error.localizedDescription)")
                log.write(["event": "error", "where": "model", "error": "\(error)"])
            }
        }
        t.qualityOfService = .userInteractive
        t.name = "depth"
        t.start()
    }

    // MARK: sources

    private func runRecording(_ m: DepthModel, _ g: Int) {
        guard let url = Bundle.main.url(forResource: "office_walk", withExtension: "mp4") else { onStatus?("recording not in the app (prepare.py)"); return }
        let asset = AVURLAsset(url: url)
        var track: AVAssetTrack?
        let sem = DispatchSemaphore(value: 0)
        Task.detached { track = try? await asset.loadTracks(withMediaType: .video).first; sem.signal() }
        sem.wait()
        guard let track else { onStatus?("recording has no video"); return }
        while alive(g) {
            guard let reader = try? AVAssetReader(asset: asset) else { onStatus?("can't read the recording"); return }
            let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
            out.alwaysCopiesSampleData = false
            reader.add(out)
            reader.startReading()
            m.reset()  // the 4-frame window must not mix the loop's end with its start
            onStatus?("office walk, 3 Nov (raw robot camera, 90 s loop)")
            var t0 = Date()
            while alive(g), let sb = out.copyNextSampleBuffer() {
                let pts = CMSampleBufferGetPresentationTimeStamp(sb).seconds
                while frozen && alive(g) { Thread.sleep(forTimeInterval: 0.05); t0 = t0.addingTimeInterval(0.05) }
                let el = Date().timeIntervalSince(t0)
                if pts < el - 0.07 { continue }  // the model is behind the video's clock: drop
                if pts > el { Thread.sleep(forTimeInterval: pts - el) }
                guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
                guard alive(g) else { break }  // switched source while waiting: don't race the new thread
                CVPixelBufferLockBaseAddress(pb, .readOnly)
                let f = RawFrame(base: CVPixelBufferGetBaseAddress(pb)!, width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb),
                                 bytesPerRow: CVPixelBufferGetBytesPerRow(pb), bgra: true)
                process(f, m)
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            }
            reader.cancelReading()
        }
    }

    /// Read-only: GET /api/frame.jpg with the bridge's token, as fast as the model keeps up, at most 15 per second.
    private func runRobot(_ m: DepthModel, _ g: Int, bridge: String, token: String) {
        let base = bridge.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: base + "/api/frame.jpg") else { onStatus?("bridge address isn't a URL"); return }
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 3)
        if !token.isEmpty { req.setValue(token, forHTTPHeaderField: "X-R1-Token") }
        let session = URLSession(configuration: .ephemeral)
        m.reset()
        var ok = 0, lastOK = Date.distantPast
        while alive(g) {
            if frozen { Thread.sleep(forTimeInterval: 0.05); continue }
            let t = Date()
            var data: Data?, resp: URLResponse?, err: Error?
            let sem = DispatchSemaphore(value: 0)
            session.dataTask(with: req) { d, r, e in data = d; resp = r; err = e; sem.signal() }.resume()
            sem.wait()
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            guard err == nil, code == 200, let data, let img = decodeJPEG(data) else {
                let why = err.map { $0.localizedDescription } ?? (code == 401 ? "wrong or missing token" : code == 503 ? "bridge has no fresh camera frame" : code == 404 ? "bridge started without a camera" : "HTTP \(code)")
                onStatus?("robot: \(why) (\(base))")
                if Date().timeIntervalSince(lastOK) > 2 { m.reset() }  // a gap: the window would mix old and new views
                Thread.sleep(forTimeInterval: 1)
                continue
            }
            guard alive(g) else { break }
            ok += 1
            lastOK = Date()
            if ok == 1 { onStatus?("robot live: \(base)") }
            img.bytes.withUnsafeBytes { b in
                process(RawFrame(base: b.baseAddress!, width: img.width, height: img.height, bytesPerRow: img.width * 4, bgra: false), m)
            }
            let spent = Date().timeIntervalSince(t)
            if spent < 1.0 / 15 { Thread.sleep(forTimeInterval: 1.0 / 15 - spent) }
        }
    }

    // MARK: per frame

    private var rgb = [UInt8](), raw = [Float](), input: MLMultiArray?
    private var scale: Float? = nil
    private var stats = Stats(), tPrev = Date(), lastLog = Date()

    private let procLock = NSLock()  // one frame at a time, even while an old source thread winds down

    private func process(_ f: RawFrame, _ m: DepthModel) {
        procLock.lock()
        defer { procLock.unlock() }
        let t0 = Date()
        if rgb.isEmpty { rgb = .init(repeating: 0, count: cam.width * cam.height * 4) }
        if input == nil {
            input = try? MLMultiArray(shape: [1, 3, NSNumber(value: cam.pad_height), NSNumber(value: cam.pad_width)], dataType: .float16)
        }
        guard let input else { return }
        rgb.withUnsafeMutableBufferPointer { rect.run(f, rgba: $0.baseAddress!, input: input) }
        let t1 = Date()
        let inv: MLMultiArray
        do { inv = try m.predict(input) } catch {
            onStatus?("model: \(error.localizedDescription)")
            log.write(["event": "error", "where": "predict", "error": "\(error)"])
            return
        }
        let t2 = Date()
        metresFromInverse(inv, cam: cam, into: &raw)
        // floor scaling, gated as the live map gates it (>= half the floor pixels within 15 %), smoothed in log space
        // so the world doesn't breathe; a frame without enough floor keeps the last good scale
        let fit = floorScale(raw, geo: geo)
        stats.floorSeen = false
        if let fit, fit.inliers >= 0.5 {
            if let prev = scale {
                let l: Float = 0.7 * logf(prev) + 0.3 * logf(fit.scale)
                scale = expf(l)
            } else {
                scale = fit.scale
            }
            stats.floorSeen = true
        }
        stats.inliers = fit?.inliers
        stats.scale = scale
        let s = scale ?? 1
        var depth = raw.map { $0 * s }
        for i in 0..<depth.count where !geo.inLens[i] { depth[i] = .nan }
        stats.nearest = nearestInPath(depth, geo: geo)
        let lk = look
        let mf = build(rgb: rgb, depth: depth, look: lk)
        let now = Date()
        stats.frames += 1
        stats.modelMs = t2.timeIntervalSince(t1) * 1000
        stats.totalMs = now.timeIntervalSince(t0) * 1000
        let dt = now.timeIntervalSince(tPrev)
        stats.fps = stats.fps == 0 ? 1 / dt : 0.9 * stats.fps + 0.1 / dt
        tPrev = now
        lock.withLock { lastRGB = rgb; lastDepth = depth; lastStats = stats }
        onFrame?(mf, stats)
        if now.timeIntervalSince(lastLog) > 2 {
            lastLog = now
            var e: [String: Any] = ["event": "stats", "fps": stats.fps, "model_ms": stats.modelMs, "total_ms": stats.totalMs]
            e["scale"] = Double(s)
            e["floor_inliers"] = Double(fit?.inliers ?? -1)
            e["nearest_m"] = Double(stats.nearest ?? -1)
            e["probe_m"] = Double(lk.probe)
            e["thermal"] = ProcessInfo.processInfo.thermalState.rawValue
            log.write(e)
        }
    }

    /// The last frame again with the current look (the crown moved while frozen).
    func rebuild() {
        let (r, d, st) = lock.withLock { (lastRGB, lastDepth, lastStats) }
        guard !d.isEmpty else { return }
        let lk = look
        DispatchQueue.global(qos: .userInteractive).async { [self] in onFrame?(build(rgb: r, depth: d, look: lk), st) }
    }

    /// The last frame as a coloured point cloud in the floor frame (x right, y up, -z forward, metres), binary PLY.
    func savePLY(to url: URL) throws -> Int {
        let (r, d) = lock.withLock { (lastRGB, lastDepth) }
        var pts: [(SIMD3<Float>, (UInt8, UInt8, UInt8))] = []
        for i in 0..<d.count {
            let z = d[i]
            guard z.isFinite, z > 0.05, z < 12 else { continue }
            let b = geo.body(i, z)
            pts.append((SIMD3(b.right, b.up, -b.fwd), (r[4 * i], r[4 * i + 1], r[4 * i + 2])))
        }
        var data = Data("ply\nformat binary_little_endian 1.0\ncomment R1 Depth: Depth Pro 2, floor-scaled metres\nelement vertex \(pts.count)\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".utf8)
        for (p, c) in pts {
            withUnsafeBytes(of: p.x) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: p.y) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: p.z) { data.append(contentsOf: $0) }
            data.append(contentsOf: [c.0, c.1, c.2])
        }
        try data.write(to: url)
        return pts.count
    }

    // MARK: mesh and tint

    func build(rgb: [UInt8], depth: [Float], look: Look) -> MeshFrame {
        let W = cam.width, H = cam.height
        let mf = MeshFrame()
        let R = look.probe, band = max(0.04, 0.025 * look.probe)
        var verts = [Vertex](repeating: Vertex(pos: .zero, uv: .zero), count: gw * gh)
        var vd = [Float](repeating: .nan, count: gw * gh), vr = vd
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for j in 0..<gh {
            for i in 0..<gw {
                let u = min(i * gridStep, W - 1), v = min(j * gridStep, H - 1), p = v * W + u, k = j * gw + i
                let d = depth[p]
                verts[k].uv = SIMD2((Float(u) + 0.5) / Float(W), 1 - (Float(v) + 0.5) / Float(H))
                guard d.isFinite, d > 0.05, d < 12 else { continue }  // 12 m: glass reads as "infinitely far"
                let b = geo.body(p, d)
                let pos = SIMD3(b.right, b.up, -b.fwd)
                verts[k].pos = pos
                vd[k] = d
                vr[k] = (b.fwd * b.fwd + b.right * b.right).squareRoot()
                lo = simd_min(lo, pos); hi = simd_max(hi, pos)
            }
        }
        var idx: [UInt32] = []
        idx.reserveCapacity((gw - 1) * (gh - 1) * 6)
        let cut = look.beyond == .hide ? R + band : .infinity
        for j in 0..<(gh - 1) {
            for i in 0..<(gw - 1) {
                let a = j * gw + i, b = a + 1, c = a + gw, d = c + 1
                let da = vd[a], db = vd[b], dc = vd[c], dd = vd[d]
                guard da.isFinite, db.isFinite, dc.isFinite, dd.isFinite else { continue }
                let mn = min(min(da, db), min(dc, dd)), mx = max(max(da, db), max(dc, dd))
                if mx > mn * 1.10 { continue }  // a jump between foreground and background: no rubber sheet
                if max(max(vr[a], vr[b]), max(vr[c], vr[d])) > cut { continue }
                idx.append(contentsOf: [UInt32(a), UInt32(c), UInt32(b), UInt32(b), UInt32(c), UInt32(d)])
            }
        }
        // tint: the dial's slice glows cyan, beyond it dims, things in the walking path nearer than `warn` turn orange
        var px = rgb
        for p in 0..<(W * H) {
            let d = depth[p]
            guard d.isFinite, d > 0 else { continue }
            let b = geo.body(p, d)
            let r = (b.fwd * b.fwd + b.right * b.right).squareRoot()
            var c = SIMD3<Float>(Float(px[4 * p]), Float(px[4 * p + 1]), Float(px[4 * p + 2]))
            if abs(r - R) < band {
                c = c * 0.25 + SIMD3(0, 230, 255) * 0.75
            } else if r > R {
                c = c * 0.22 + SIMD3(0, 12, 30)
            }
            if b.fwd > 0.15 && b.fwd < look.warn && abs(b.right) < 0.35 && b.up > 0.15 && b.up < 1.25 {
                c = c * 0.45 + SIMD3(255, 120, 0) * 0.55
            }
            px[4 * p] = UInt8(min(c.x, 255)); px[4 * p + 1] = UInt8(min(c.y, 255)); px[4 * p + 2] = UInt8(min(c.z, 255))
        }
        mf.vertices = verts; mf.indices = idx; mf.rgba = px
        mf.bmin = lo.x.isFinite ? lo : .zero; mf.bmax = hi.x.isFinite ? hi : .zero
        return mf
    }
}

/// Documents/log.jsonl: every crown reading, stats every 2 s, errors. `build.sh fetch` copies it to the Mac.
final class Log: @unchecked Sendable {
    private let url: URL
    private let q = DispatchQueue(label: "log")
    init() {
        url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("log.jsonl")
    }
    func write(_ obj: [String: Any]) {
        var o = obj
        o["t"] = Date().timeIntervalSince1970
        q.async { [url] in
            guard let d = try? JSONSerialization.data(withJSONObject: o), var line = String(data: d, encoding: .utf8) else { return }
            line += "\n"
            if let h = try? FileHandle(forWritingTo: url) {
                h.seekToEndOfFile(); h.write(Data(line.utf8)); try? h.close()
            } else {
                try? Data(line.utf8).write(to: url)
            }
        }
    }
}
