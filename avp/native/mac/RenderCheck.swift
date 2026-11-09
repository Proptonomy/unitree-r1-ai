import CoreGraphics
import Foundation
import ImageIO
import Metal
import RealityKit
import simd

/// The app's RobotView drawn on the Mac by RealityKit's offscreen renderer, from where the person's eyes would be: are the meshes the right way out, the robot upright, ahead, facing away,
/// its left on their left, in its own colours. The lighting is a plain sky, not a room's: it says nothing about how it will look on a headset.
@MainActor
func renderCheck(assets: URL, out: String, tracks: String?, at: Double) async throws {
    let mirror = try Mirror(assets: assets)
    mirror.settle()
    // the person stands at the room's origin at 1.6 m, looking along -z
    let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
    if let tracks, tracks == "wave" || tracks == "face" {
        var c = ControlState(copyArms: tracks == "face", mode: .stay, facing: tracks == "face")
        c.wave = tracks == "wave"
        let hand = HandInput(pose: nil, tracked: false)
        while mirror.time < at {
            mirror.prepareTick(head: head, hands: [hand, hand], controls: c)
            c.wave = false
            for _ in 0..<mirror.substeps { mirror.substep() }
            mirror.finishTick()
        }
    } else if let tracks {
        let take = try Take(path: tracks)
        while mirror.time < at {
            let (head, hands) = take.at(mirror.time)
            mirror.prepareTick(head: head, hands: hands)
            for _ in 0..<mirror.substeps { mirror.substep() }
            mirror.finishTick()
        }
    }
    var poses = [Float](repeating: 0, count: 7 * Int(mirror.m.pointee.nbody))
    for b in 0..<Int(mirror.m.pointee.nbody) {
        for k in 0..<3 { poses[7 * b + k] = Float(mirror.d.pointee.xpos[3 * b + k]) }
        for k in 0..<4 { poses[7 * b + 3 + k] = Float(mirror.d.pointee.xquat[4 * b + k]) }
    }
    let view = RobotView()
    try await view.load(assets: assets)
    view.show(poses: poses)
    if mirror.frame == nil || tracks.map({ $0 != "wave" && $0 != "face" }) ?? true { mirror.place(head: head) }
    view.apply(frame: mirror.frame!)
    print("root at \(view.root.position), triangles \(view.triangles)")

    let renderer = try RealityRenderer()
    renderer.entities.append(view.root)
    let size = 1024
    let sky = try await skyEnvironment()
    renderer.lighting.resource = sky
    renderer.lighting.intensityExponent = 0

    let device = MTLCreateSystemDefaultDevice()!
    for (name, eye, look) in [("eye", SIMD3<Float>(0, 1.6, 0), SIMD3<Float>(0, 0.8, -1.1)),
                              ("front", SIMD3<Float>(0, 1.2, -2.8), SIMD3<Float>(0, 0.75, -1.1)),
                              ("side", SIMD3<Float>(2.0, 1.1, -1.1), SIMD3<Float>(0, 0.75, -1.1))] {
        let cam = PerspectiveCamera()
        cam.camera.fieldOfViewInDegrees = 60
        cam.look(at: look, from: eye, relativeTo: nil)
        renderer.entities.append(cam)
        renderer.activeCamera = cam
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: size, height: size, mipmapped: false)
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .shared
        let tex = device.makeTexture(descriptor: desc)!
        let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: tex))
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            do {
                try renderer.updateAndRender(deltaTime: 0.02, cameraOutput: output, onComplete: { _ in c.resume() })
            } catch {
                c.resume(throwing: error)
            }
        }
        try write(texture: tex, to: "\(out)/\(name).png")
        renderer.entities.removeAll { $0 === cam }
    }
}

@MainActor
private func skyEnvironment() async throws -> EnvironmentResource {
    let w = 512, h = 256
    var px = [UInt8](repeating: 255, count: 4 * w * h)
    for y in 0..<h {
        let t = Double(y) / Double(h - 1)
        let v = UInt8(max(0, min(255, 235 - 150 * t)))
        for x in 0..<w { px[4 * (y * w + x)] = v; px[4 * (y * w + x) + 1] = v; px[4 * (y * w + x) + 2] = v }
    }
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    return try await EnvironmentResource(equirectangular: ctx.makeImage()!, withName: "sky")
}

private func write(texture: MTLTexture, to path: String) throws {
    let w = texture.width, h = texture.height
    var px = [UInt8](repeating: 0, count: 4 * w * h)
    texture.getBytes(&px, bytesPerRow: 4 * w, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
    CGImageDestinationFinalize(dest)
}
