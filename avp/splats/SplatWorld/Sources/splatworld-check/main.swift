// The app's own renderer on the Mac, offscreen: PNGs from given viewpoints, and stereo frame times along a walk.
//
//   splatworld-check render <splat> <views.json> <outdir> [--assets G1Assets --poses poses.bin] [--size 1600x1200]
//   splatworld-check bench  <splat> <views.json> [--assets G1Assets --poses poses.bin] [--seconds 20] [--eye 1920x1824]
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
    let args = CommandLine.arguments
    guard args.count >= 4 else { print("usage: splatworld-check render|bench <splat> <views.json> ..."); exit(2) }
    let mode = args[1], splat = URL(fileURLWithPath: args[2])
    let views = try JSONDecoder().decode([View].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    let device = MTLCreateSystemDefaultDevice()!
    let queue = device.makeCommandQueue()!
    let colorFormat = MTLPixelFormat.bgra8Unorm_srgb, depthFormat = MTLPixelFormat.depth32Float
    let viewCount = mode == "bench" ? 2 : 1
    let renderer = try WorldRenderer(device: device, colorFormat: colorFormat, depthFormat: depthFormat, viewCount: viewCount, framesInFlight: 3)
    let t0 = Date()
    try await renderer.loadSplat(splat)
    print(String(format: "%d splats loaded in %.1f s", renderer.splatCount, Date().timeIntervalSince(t0)))
    var poses: [Float] = []
    if let assets = option("--assets"), let posesPath = option("--poses") {
        try renderer.loadRobot(assets: URL(fileURLWithPath: assets), colorFormat: colorFormat, depthFormat: depthFormat, viewCount: viewCount)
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
            // two renders: the first camera change only starts the sort for this view
            for pass in 0..<2 {
                let c = queue.makeCommandBuffer()!
                _ = try renderer.render(eyes: [eye], poses: poses, color: color, depth: depth, rateMap: nil, arrayLength: 1, to: c)
                c.commit()
                c.waitUntilCompleted()
                if pass == 0 {
                    let seen = renderer.sortCount
                    let deadline = Date().addingTimeInterval(5)
                    while renderer.sortCount == seen && Date() < deadline { try await Task.sleep(nanoseconds: 5_000_000) }
                }
            }
            savePNG(color, out.appendingPathComponent(v.name + ".png"))
            print("wrote", v.name)
        }
        return
    }

    // bench: amplified stereo into one layered target, 64 mm apart, as the headset draws
    let (w, h) = size(option("--eye") ?? "1920x1824")
    let seconds = Double(option("--seconds") ?? "20")!
    let color = texture(device, colorFormat, w, h, layers: 2)
    let depth = texture(device, depthFormat, w, h, layers: 2)
    let port = MTLViewport(originX: 0, originY: 0, width: Double(w), height: Double(h), znear: 0, zfar: 1)
    var gpu = [Double](), wall = [Double]()
    let lock = NSLock()
    let inFlight = DispatchSemaphore(value: 2)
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
        if try !renderer.render(eyes: eyes, poses: poses, color: color, depth: depth, rateMap: nil, arrayLength: 2, sortTimeout: 0, to: c) { dropped += 1 }
        c.commit()
        let now = Date()
        wall.append(now.timeIntervalSince(last))
        last = now
    }
    for _ in 0..<2 { inFlight.wait() }
    let sorted = gpu.sorted()
    func pct(_ list: [Double], _ p: Double) -> Double { list[min(list.count - 1, Int(Double(list.count) * p))] * 1000 }
    let wallSorted = wall.sorted()
    print(String(format: "%d splats, %dx%d per eye, stereo, no foveation, %d frames, %d without a sort ready", renderer.splatCount, w, h, gpu.count, dropped))
    print(String(format: "GPU ms: median %.2f, p95 %.2f, p99 %.2f (11.1 ms is 90 fps on this GPU)", pct(sorted, 0.5), pct(sorted, 0.95), pct(sorted, 0.99)))
    print(String(format: "wall ms per frame: median %.2f, p95 %.2f; sorts finished %d, last sort %.1f ms", pct(wallSorted, 0.5), pct(wallSorted, 0.95), renderer.sortCount, renderer.lastSortSeconds * 1000))
    print(String(format: "on this Mac: %.0f fps by GPU time. This is a stand-in, not the headset.", 1000 / pct(sorted, 0.5)))
}

try await main()
