// A world's visual.g1h through the app's HouseBuilder and RealityKit, offscreen, to PNGs. Shows its geometry, colours and light. It can't show the headset's frame rate or passthrough.
//   world-preview <file.g1h> <views.json> <out dir>
// views.json: [{"name": "kitchen", "x": 1, "y": 2, "eye": 1.6, "yaw": 0, "pitch": 0, "fov": 75, "ceiling": true}], in MuJoCo's axes: yaw 0 east, pi/2 north.
import CoreGraphics
import Foundation
import ImageIO
import Metal
import RealityKit
import UniformTypeIdentifiers
@testable import G1HouseLogic
@testable import G1HouseScene

struct View: Decodable { var name: String; var x, y, eye, yaw, pitch: Float; var fov: Float?; var ceiling: Bool? }

@MainActor
func run() async throws {
    let args = CommandLine.arguments
    guard args.count >= 4 else { print("usage: world-preview <file.g1h> <views.json> <out dir>"); exit(2) }
    let out = URL(fileURLWithPath: args[3])
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    let views = try JSONDecoder().decode([View].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
    let asset = try HouseAsset.load(URL(fileURLWithPath: args[1]))
    let built = try await HouseBuilder.build(asset)
    print("\(asset.header.triangles) triangles, \(built.drawCalls) draw calls")
    let renderer = try RealityRenderer()
    renderer.entities.append(built.root)
    let camera = PerspectiveCamera()
    camera.camera.near = 0.05
    camera.camera.far = 400
    renderer.entities.append(camera)
    renderer.activeCamera = camera
    renderer.cameraSettings.colorBackground = .color(CGColor(red: 0.2, green: 0.3, blue: 0.35, alpha: 1))     // where the real room would be: anything this colour is a hole
    let device = MTLCreateSystemDefaultDevice()!
    let width = 1400, height = 1000
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: width, height: height, mipmapped: false)
    desc.usage = [.renderTarget, .shaderRead]
    desc.storageMode = .shared
    let ceiling = built.visual.findEntity(named: "ceiling")
    for v in views {
        ceiling?.isEnabled = v.ceiling ?? true
        camera.camera.fieldOfViewInDegrees = v.fov ?? 75
        camera.position = SIMD3(v.x, v.eye, -v.y)
        camera.orientation = simd_quatf(angle: v.yaw - .pi / 2, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: v.pitch, axis: SIMD3(1, 0, 0))
        let texture = device.makeTexture(descriptor: desc)!
        let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: texture))
        for _ in 0..<3 {        // the first frame has no lighting probes yet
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

Task { @MainActor in
    do { try await run() } catch { print("failed: \(error)"); exit(1) }
    exit(0)
}
RunLoop.main.run()
