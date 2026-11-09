// The house through the app's own HouseBuilder and RealityKit, offscreen on the Mac, to PNGs. Shows the geometry, its colours and its light. It can't show
// the headset's frame rate, its passthrough or how it feels to stand in it.
//
//   swift run --scratch-path ~/.cache/g1house-swiftpm house-preview <out dir> [view name ...]
import CoreGraphics
import Foundation
import ImageIO
import Metal
import RealityKit
import UniformTypeIdentifiers
@testable import G1HouseLogic
@testable import G1HouseScene

struct View: Decodable { var name: String; var x, y, eye, yaw, pitch: Float; var fov: Float? = nil }

let eye: Float = 1.6
let views: [View] = [
    View(name: "hall", x: 3.3, y: 0.9, eye: eye, yaw: .pi / 2, pitch: 0),
    View(name: "hall-east", x: 2.9, y: 1.0, eye: eye, yaw: 0, pitch: -0.05),
    View(name: "bedroom", x: 1.7, y: 3.2, eye: eye, yaw: .pi / 2, pitch: -0.15),
    View(name: "robot", x: 3.2, y: 3.6, eye: eye, yaw: .pi / 2 + 0.1, pitch: -0.15),
    View(name: "robot-close", x: 3.0, y: 4.35, eye: 1.3, yaw: .pi / 2, pitch: -0.05),
    View(name: "bathroom", x: 2.2, y: 1.3, eye: eye, yaw: .pi - 0.3, pitch: -0.25),
    View(name: "kitchen", x: 5.0, y: 5.95, eye: eye, yaw: .pi / 2 - 0.9, pitch: -0.15),
    View(name: "kitchen-wide", x: 8.5, y: 3.6, eye: eye, yaw: .pi - 0.75, pitch: -0.1),
    View(name: "living", x: 5.0, y: 2.2, eye: eye, yaw: -0.1, pitch: -0.1),
    View(name: "stairs", x: 8.85, y: 1.2, eye: eye, yaw: .pi / 2, pitch: 0.2),
    View(name: "landing", x: 8.95, y: 5.42, eye: 1.87 + eye, yaw: -.pi / 2, pitch: -0.3),
    View(name: "above", x: 4.8, y: 3.5, eye: 13, yaw: .pi / 2, pitch: -.pi / 2 + 0.01),
]

@MainActor
func run() async throws {
    let args = CommandLine.arguments
    let out = URL(fileURLWithPath: args.count > 1 ? args[1] : "/tmp/house-preview")
    let wanted = Set(args.dropFirst(2))
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    // HOUSE_FILE: any world's visual.g1h. VIEWS: a views.json of {name, x, y, eye, yaw, pitch, fov} in plan coordinates.
    let env = ProcessInfo.processInfo.environment
    let file = env["HOUSE_FILE"].map { URL(fileURLWithPath: $0) } ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("G1House/Generated/house.g1h")
    var views = views
    if let v = env["VIEWS"], let data = try? Data(contentsOf: URL(fileURLWithPath: v)), let list = try? JSONDecoder().decode([View].self, from: data) { views = list }
    var t = Date()
    let asset = try HouseAsset.load(file)
    print("parsed \(asset.meshes.count) groups, \(asset.header.triangles) triangles in \(Date().timeIntervalSince(t)) s")
    t = Date()
    let built = try await HouseBuilder.build(asset)
    print("built \(built.drawCalls) draw calls in \(Date().timeIntervalSince(t)) s")

    // OPACITY=0.5: the fade, as the frame loop sets it
    if let o = ProcessInfo.processInfo.environment["OPACITY"], let value = Float(o) { HouseBuilder.fade(built, entity: built.visual, opacity: value) }
    let renderer = try RealityRenderer()
    renderer.entities.append(built.root)
    if wanted.contains("no-ceiling") || views.contains(where: { wanted.contains($0.name) && $0.name == "above" }) {
        built.visual.findEntity(named: "ceiling")?.isEnabled = false
    }
    let camera = PerspectiveCamera()
    camera.camera.fieldOfViewInDegrees = 75
    camera.camera.near = 0.05
    camera.camera.far = 2000
    renderer.entities.append(camera)
    renderer.activeCamera = camera
    renderer.cameraSettings.colorBackground = .color(CGColor(red: 0.2, green: 0.3, blue: 0.35, alpha: 1))     // where the real room would be: anything this colour is a hole
    let device = MTLCreateSystemDefaultDevice()!
    let width = 1400, height = 1000
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: width, height: height, mipmapped: false)
    desc.usage = [.renderTarget, .shaderRead]
    desc.storageMode = .shared

    for v in views where wanted.isEmpty || wanted.contains(v.name) {
        built.visual.findEntity(named: "ceiling")?.isEnabled = v.name != "above"
        camera.camera.fieldOfViewInDegrees = v.fov ?? 75
        camera.position = SIMD3(v.x, v.eye, -v.y)
        // the camera looks along -z: turn by the plan's yaw (north is -z, so yaw - pi/2 about y), then tilt
        let q = simd_quatf(angle: v.yaw - .pi / 2, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: v.pitch, axis: SIMD3(1, 0, 0))
        camera.orientation = q
        let texture = device.makeTexture(descriptor: desc)!
        let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: texture))
        // A few frames: the first has no lighting probes yet.
        for _ in 0..<3 {
            await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
                do {
                    try renderer.updateAndRender(deltaTime: 0.03, cameraOutput: output, onComplete: { _ in done.resume() })
                } catch {
                    print("render failed: \(error)")
                    done.resume()
                }
            }
        }
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        texture.getBytes(&bytes, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        // BGRA to an image, kept in sRGB
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let image = bytes.withUnsafeMutableBytes { raw -> CGImage? in
            CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: cs,
                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)?.makeImage()
        }
        let path = out.appendingPathComponent("\(v.name).png")
        if let image, let dest = CGImageDestinationCreateWithURL(path as CFURL, UTType.png.identifier as CFString, 1, nil) {
            CGImageDestinationAddImage(dest, image, nil)
            CGImageDestinationFinalize(dest)
        }
        print("wrote \(path.path)")
    }
}

// RealityKit needs the main run loop to keep turning while frames complete.
Task { @MainActor in
    do { try await run() } catch { print("failed: \(error)"); exit(1) }
    exit(0)
}
RunLoop.main.run()
