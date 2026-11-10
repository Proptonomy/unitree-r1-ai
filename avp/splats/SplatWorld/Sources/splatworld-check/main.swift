// The app's own renderer on the Mac, offscreen: PNGs from given viewpoints, and stereo frame times along a walk.
//
//   splatworld-check render <splat> <views.json> <outdir> [--robot G1Assets/robots/g1 --poses poses.bin] [--size 1600x1200]
//   splatworld-check bench  <splat> <views.json> [--robot G1Assets/robots/g1 --poses poses.bin] [--seconds 20] [--eye 1920x1824]
//   splatworld-check fade   <splat> <views.json> [--robot ... --poses ...]   the safety fade: opacity 1, 0.5, 0, NaN and a stale source, with what's actually in the frame
//
// views.json: [{"name": "...", "eye": [x, y, z], "yaw": rad, "pitch": rad, "fov_y": rad}]; a bench walks through them in order, 0.5 s each, interpolating.
// A Mac is a stand-in for the headset: it says nothing certain about the headset's speed. This one has twice its GPU cores and no foveation.
import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd
import SplatWorldCore
import UniformTypeIdentifiers

struct View: Decodable { let name: String; let eye: [Float]; let yaw: Float; let pitch: Float; let fov_y: Float }

func option(_ name: String) -> String? {
    guard let i = CommandLine.arguments.firstIndex(of: name), i + 1 < CommandLine.arguments.count else { return nil }
    return CommandLine.arguments[i + 1]
}

func size(_ text: String) -> (Int, Int) {
    let p = text.split(separator: "x").map { Int($0)! }
    return (p[0], p[1])
}

func texture(_ device: MTLDevice, _ format: MTLPixelFormat, _ w: Int, _ h: Int, layers: Int, shared: Bool = false) -> MTLTexture {
    let d = MTLTextureDescriptor()
    d.textureType = layers > 1 ? .type2DArray : .type2D
    d.arrayLength = layers
    d.pixelFormat = format
    d.width = w
    d.height = h
    d.usage = [.renderTarget, .shaderRead]
    d.storageMode = shared ? .shared : .private
    return device.makeTexture(descriptor: d)!
}

func savePNG(_ t: MTLTexture, _ url: URL) {
    var bytes = [UInt8](repeating: 0, count: 4 * t.width * t.height)
    t.getBytes(&bytes, bytesPerRow: 4 * t.width, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0)
    for i in stride(from: 0, to: bytes.count, by: 4) { bytes.swapAt(i, i + 2); bytes[i + 3] = 255 }  // BGRA to RGBA, opaque
    let ctx = CGContext(data: &bytes, width: t.width, height: t.height, bitsPerComponent: 8, bytesPerRow: 4 * t.width,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
    CGImageDestinationFinalize(dest)
}

func main() async throws {
    setvbuf(stdout, nil, _IOLBF, 0)
    let args = CommandLine.arguments
    guard args.count >= 4 else { print("usage: splatworld-check render|bench <splat> <views.json> ..."); exit(2) }
    let mode = args[1], splat = URL(fileURLWithPath: args[2])
    let views = try JSONDecoder().decode([View].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    let device = MTLCreateSystemDefaultDevice()!
    let queue = device.makeCommandQueue()!
    let colorFormat = MTLPixelFormat.bgra8Unorm_srgb, depthFormat = MTLPixelFormat.depth32Float
    let viewCount = mode == "render" ? 1 : 2
    let renderer = try WorldRenderer(device: device, colorFormat: colorFormat, depthFormat: depthFormat, viewCount: viewCount, framesInFlight: 3,
                                     highQualityDepth: !CommandLine.arguments.contains("--fast-depth"))
    let t0 = Date()
    try await renderer.loadSplat(splat)
    print(String(format: "%d splats loaded in %.1f s", renderer.splatCount, Date().timeIntervalSince(t0)))
    var poses: [Float] = []
    if let robot = option("--robot"), let posesPath = option("--poses") {
        // poses.bin is in the model's own order: render.json's body list
        struct Names: Decodable { let bodies: [String] }
        let names = try JSONDecoder().decode(Names.self, from: Data(contentsOf: URL(fileURLWithPath: robot).appendingPathComponent("render.json"))).bodies
        let index = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, $0) })
        try renderer.loadRobot(folder: URL(fileURLWithPath: robot), bodyIndex: { index[$0] }, colorFormat: colorFormat, depthFormat: depthFormat, viewCount: viewCount)
        poses = try Data(contentsOf: URL(fileURLWithPath: posesPath)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    while !renderer.isReady { try await Task.sleep(nanoseconds: 10_000_000) }

    if mode == "render" {
        let out = URL(fileURLWithPath: args[4])
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let (w, h) = size(option("--size") ?? "1600x1200")
        let color = texture(device, colorFormat, w, h, layers: 1, shared: true)
        let depth = texture(device, depthFormat, w, h, layers: 1)
        for v in views {
            let eye = WorldEye(viewport: MTLViewport(originX: 0, originY: 0, width: Double(w), height: Double(h), znear: 0, zfar: 1),
                               projection: reversedZProjection(fovY: v.fov_y, aspect: Float(w) / Float(h), near: 0.05),
                               viewFromWorld: viewFromWorld(eye: SIMD3(v.eye[0], v.eye[1], v.eye[2]), yaw: v.yaw, pitch: v.pitch), screenSize: SIMD2(w, h))
            // A sort running when the camera moved finishes with the old order, which draws walls see-through. So: tell the sorter the new view, let two whole sorts finish, then draw.
            let start = renderer.sortCount
            let deadline = Date().addingTimeInterval(10)
            while renderer.sortCount < start + 2 && Date() < deadline {
                let c = queue.makeCommandBuffer()!
                _ = renderer.render(eyes: [eye], poses: poses, color: color, depth: depth, rateMap: nil, arrayLength: 1, sortTimeout: 0, to: c)
                c.commit()
                c.waitUntilCompleted()
                try await Task.sleep(nanoseconds: 5_000_000)
            }
            let c = queue.makeCommandBuffer()!
            _ = renderer.render(eyes: [eye], poses: poses, color: color, depth: depth, rateMap: nil, arrayLength: 1, to: c)
            c.commit()
            c.waitUntilCompleted()
            savePNG(color, out.appendingPathComponent(v.name + ".png"))
            print("wrote", v.name)
        }
        return
    }

    if mode == "fade" {
        // Stereo, as the headset draws: read back both layers and say what's in them.
        let (w, h) = (640, 480)
        let color = texture(device, colorFormat, w, h, layers: 2, shared: true)
        let depth = texture(device, depthFormat, w, h, layers: 2)
        let port = MTLViewport(originX: 0, originY: 0, width: Double(w), height: Double(h), znear: 0, zfar: 1)
        let v = views[0]
        let eyes = [-0.032, 0.032].map { (off: Float) in
            WorldEye(viewport: port, projection: reversedZProjection(fovY: v.fov_y, aspect: Float(w) / Float(h), near: 0.05),
                     viewFromWorld: viewFromWorld(eye: SIMD3(v.eye[0] + off, v.eye[1], v.eye[2]), yaw: v.yaw, pitch: v.pitch), screenSize: SIMD2(w, h))
        }
        // --rate-map: a foveation map per eye, as the headset hands over. Screen and physical size differ, so the frame is smaller than the eye's screen.
        var rateMap: MTLRasterizationRateMap?
        if CommandLine.arguments.contains("--rate-map") {
            let screen = MTLSize(width: w, height: h, depth: 0)
            let d = MTLRasterizationRateMapDescriptor()
            d.screenSize = screen
            let rates: [Float] = [0.4, 1, 0.4]
            for i in 0..<2 {
                let layer = MTLRasterizationRateLayerDescriptor(horizontal: rates, vertical: rates)
                d.setLayer(layer, at: i)
            }
            rateMap = device.makeRasterizationRateMap(descriptor: d)
            print("rate map: physical", rateMap!.physicalSize(layer: 0).width, "x", rateMap!.physicalSize(layer: 0).height, "of", w, "x", h, "screen")
        }
        func frame(_ opacity: Float) -> (drawn: Bool, nonzero: Double, meanA: Double, sum: UInt64) {
            let c = queue.makeCommandBuffer()!
            let drawn = renderer.render(eyes: eyes, poses: poses, opacity: opacity, color: color, depth: depth, rateMap: rateMap, arrayLength: 2, sortTimeout: 2, to: c)
            c.commit()
            c.waitUntilCompleted()
            if let e = c.error { print("command buffer error:", e) }
            if let e = renderer.lastError { print("renderer error:", e) }
            var nz = 0, a = 0
            var sum: UInt64 = 0
            var bytes = [UInt8](repeating: 0, count: 4 * w * h)
            for layer in 0..<2 {
                color.getBytes(&bytes, bytesPerRow: 4 * w, bytesPerImage: 4 * w * h, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, slice: layer)
                for i in stride(from: 0, to: bytes.count, by: 4) {
                    if bytes[i] != 0 || bytes[i + 1] != 0 || bytes[i + 2] != 0 || bytes[i + 3] != 0 { nz += 1 }
                    a += Int(bytes[i + 3])
                    sum += UInt64(bytes[i]) + UInt64(bytes[i + 1]) + UInt64(bytes[i + 2])
                }
            }
            return (drawn, Double(nz) / Double(2 * w * h), Double(a) / Double(2 * w * h) / 255, sum)
        }
        var ok = true
        let settle = frame(1)  // the first frame only starts the sort
        _ = settle
        try await Task.sleep(nanoseconds: 300_000_000)
        let full = frame(1), half = frame(0.5), none = frame(0), nan = frame(.nan), neg = frame(-1), after = frame(1)
        func say(_ name: String, _ f: (drawn: Bool, nonzero: Double, meanA: Double, sum: UInt64), _ pass: Bool) {
            print(String(format: "%@ opacity %@: drawn %@, %.1f %% of pixels not zero, mean alpha %.3f", pass ? "ok  " : "FAIL", name, f.drawn ? "yes" : "no", 100 * f.nonzero, f.meanA))
            ok = ok && pass
        }
        say("1", full, full.drawn && full.nonzero > 0.5)
        say("0.5", half, half.drawn && abs(half.meanA - 0.5 * full.meanA) < 0.02)
        say("0", none, !none.drawn && none.nonzero == 0)
        say("NaN", nan, !nan.drawn && nan.nonzero == 0)
        say("-1", neg, !neg.drawn && neg.nonzero == 0)
        say("1 again", after, after.drawn && after.nonzero > 0.5)
        // A stale source reads 0
        final class Clock: @unchecked Sendable { var t = 100.0 }
        let clock = Clock()
        let fresh = FreshOpacity(maxAge: 0.25, clock: { clock.t })
        let never = fresh.current()
        fresh.set(0.8)
        let set = fresh.current()
        clock.t += 0.2
        let young = fresh.current()
        clock.t += 0.1
        let old = fresh.current()
        fresh.set(.nan)
        let badValue = fresh.current()
        let freshOK = never == 0 && abs(set - 0.8) < 1e-6 && abs(young - 0.8) < 1e-6 && old == 0 && badValue == 0
        print(freshOK ? "ok   FreshOpacity: never set 0, fresh 0.8, stale 0, NaN 0" : "FAIL FreshOpacity: \(never) \(set) \(young) \(old) \(badValue)")
        ok = ok && freshOK
        print(ok ? "fade: all good (on the Mac)" : "fade: FAILED")
        exit(ok ? 0 : 1)
    }

    // bench: amplified stereo into one layered target, 64 mm apart, as the headset draws
    let (w, h) = size(option("--eye") ?? "1920x1824")
    let seconds = Double(option("--seconds") ?? "20")!
    let color = texture(device, colorFormat, w, h, layers: 2)
    let depth = texture(device, depthFormat, w, h, layers: 2)
    let port = MTLViewport(originX: 0, originY: 0, width: Double(w), height: Double(h), znear: 0, zfar: 1)
    var gpu = [Double](), wall = [Double]()
    let lock = NSLock()
    let inFlightLimit = Int(option("--in-flight") ?? "1")!
    let inFlight = DispatchSemaphore(value: inFlightLimit)
    let start = Date()
    var last = start
    var dropped = 0
    while Date().timeIntervalSince(start) < seconds {
        let t = Date().timeIntervalSince(start) / 0.5
        let i = Int(t) % max(views.count - 1, 1), f = Float(t - floor(t))
        let a = views[i], b = views[min(i + 1, views.count - 1)]
        let eyePos = simd_mix(SIMD3(a.eye[0], a.eye[1], a.eye[2]), SIMD3(b.eye[0], b.eye[1], b.eye[2]), SIMD3(repeating: f))
        var dy = b.yaw - a.yaw
        if dy > .pi { dy -= 2 * .pi } else if dy < -.pi { dy += 2 * .pi }
        let yaw = a.yaw + dy * f, pitch = a.pitch + (b.pitch - a.pitch) * f
        let rightDir = SIMD3<Float>(sin(yaw), -cos(yaw), 0)
        let eyes = [-0.032, 0.032].map { (off: Float) in
            WorldEye(viewport: port, projection: reversedZProjection(fovY: a.fov_y, aspect: Float(w) / Float(h), near: 0.05),
                     viewFromWorld: viewFromWorld(eye: eyePos + rightDir * off, yaw: yaw, pitch: pitch), screenSize: SIMD2(w, h))
        }
        inFlight.wait()
        let c = queue.makeCommandBuffer()!
        c.addCompletedHandler { buf in
            lock.lock(); gpu.append(buf.gpuEndTime - buf.gpuStartTime); lock.unlock()
            inFlight.signal()
        }
        if !renderer.render(eyes: eyes, poses: poses, color: color, depth: depth, rateMap: nil, arrayLength: 2, sortTimeout: 0, to: c) { dropped += 1 }
        c.commit()
        let now = Date()
        wall.append(now.timeIntervalSince(last))
        last = now
    }
    for _ in 0..<inFlightLimit { inFlight.wait() }
    for _ in 0..<inFlightLimit { inFlight.signal() }  // a semaphore freed below its starting value traps
    let sorted = gpu.sorted()
    func pct(_ list: [Double], _ p: Double) -> Double { list[min(list.count - 1, Int(Double(list.count) * p))] * 1000 }
    let wallSorted = wall.sorted()
    print(String(format: "%d splats, %dx%d per eye, stereo, no foveation, %d frames, %d without a sort ready", renderer.splatCount, w, h, gpu.count, dropped))
    print(String(format: "GPU ms: median %.2f, p95 %.2f, p99 %.2f (11.1 ms is 90 fps on this GPU)", pct(sorted, 0.5), pct(sorted, 0.95), pct(sorted, 0.99)))
    print(String(format: "wall ms per frame: median %.2f, p95 %.2f; sorts finished %d, last sort %.1f ms", pct(wallSorted, 0.5), pct(wallSorted, 0.95), renderer.sortCount, renderer.lastSortSeconds * 1000))
    print(String(format: "on this Mac: %.0f fps by GPU time. This is a stand-in, not the headset.", 1000 / pct(sorted, 0.5)))
}

try await main()
