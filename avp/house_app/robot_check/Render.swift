import CoreGraphics
import Foundation
import ImageIO
import Metal
import RealityKit
import simd
import UniformTypeIdentifiers

/// What the person sees, through the app's own RobotScene and RealityKit, offscreen: the eye at their head's pose in ARKit's world. Not the headset's optics, its light or its frame rate.
@MainActor
func renderRun(dir: URL, houseFile: URL, out: URL) async throws {
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    let house = try HouseAsset.load(houseFile)
    let moving = try HouseAsset.load(dir.appendingPathComponent("robot_render.g1h"))
    let script = try Script(assets: dir)
    let scene = try await RobotScene(house: house, moving: moving, meta: script.sim.meta)
    scene.world.isEnabled = true
    print("scene: \(scene.drawCalls) draw calls, \(scene.triangles) triangles")
    let renderer = try RealityRenderer()
    renderer.entities.append(scene.world)
    let camera = PerspectiveCamera()
    camera.camera.fieldOfViewInDegrees = 90
    camera.camera.near = 0.03
    camera.camera.far = 2000
    renderer.entities.append(camera)
    renderer.activeCamera = camera
    renderer.cameraSettings.colorBackground = .color(CGColor(red: 0.2, green: 0.3, blue: 0.35, alpha: 1))
    let device = MTLCreateSystemDefaultDevice()!
    let width = 1400, height = 1000
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: width, height: height, mipmapped: false)
    desc.usage = [.renderTarget, .shaderRead]
    desc.storageMode = .shared

    func shoot(_ name: String, pitch: Double = 0.35, from: V3? = nil) async throws {
        script.loop.publishNow()
        scene.update(from: script.loop)
        if let f = script.sim.frame { scene.apply(frame: f, floorY: 0) }
        var p = script.person
        p.pitch = pitch
        let h = p.head
        camera.position = SIMD3(Float(from?.x ?? h[0]), Float(from?.y ?? h[1]), Float(from?.z ?? h[2]))
        camera.orientation = simd_quatf(ix: Float(h[3]), iy: Float(h[4]), iz: Float(h[5]), r: Float(h[6]))
        let texture = device.makeTexture(descriptor: desc)!
        let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: texture))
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
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let image = bytes.withUnsafeMutableBytes { raw -> CGImage? in
            CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: cs,
                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)?.makeImage()
        }
        let path = out.appendingPathComponent("\(name).png")
        if let image, let dest = CGImageDestinationCreateWithURL(path as CFURL, UTType.png.identifier as CFString, 1, nil) {
            CGImageDestinationAddImage(dest, image, nil)
            CGImageDestinationFinalize(dest)
        }
        print("wrote \(path.path)")
    }

    script.sim.settle()
    script.run(seconds: 1)
    try await shoot("hall", pitch: 0.1)
    script.reach(1, to: script.sim.basePosition() + V3(0.25, 0.35, 0.25), seconds: 1)
    script.reach(0, to: script.sim.basePosition() + V3(-0.25, 0.35, 0.25), seconds: 1)
    script.run(seconds: 0.5)
    try await shoot("hands-out", pitch: 0.45)
    script.run(seconds: 3, moving: { dt in script.person.position.z -= 0.8 * dt })
    script.run(seconds: 1)
    try await shoot("walked-to-bedroom", pitch: 0.2)
    let st = script.sim.meta.stations["bedroom"]!
    script.leftAt = nil; script.rightAt = nil
    script.person = Person()
    script.run(seconds: 1, controls: { var c = RobotControls(); c.jump = (st.x, st.y - 0.2, st.yaw); return c }())
    script.run(seconds: 0.5)
    try await shoot("at-the-bed", pitch: 0.5)
    let pillow = bodyPos(script.sim, "pillow")
    script.stepUp(to: pillow)
    script.reach(1, to: bodyPos(script.sim, "pillow") + V3(0, 0, 0.02))
    script.run(seconds: 0.3)
    try await shoot("reaching-for-the-pillow", pitch: 0.55)
    script.closed[1] = true
    script.run(seconds: 0.2)
    script.reach(1, to: pillow + V3(0, -0.15, 0.25))
    try await shoot("holding-the-pillow", pitch: 0.4)
    // from the side, to see where its body is
    let head = script.person.head
    try await shoot("the-robot-from-outside", pitch: 0.1, from: V3(head[0], head[1], head[2]) + script.person.world(V3(0, 0, 1.7)) - script.person.world(V3(0, 0, 0)))
    print("eye over the floor \(head[1]) m in the room; house floor at \(script.sim.frame!.origin.z) m; shoulder mid over its own floor \(script.sim.basePosition().z)")
}
