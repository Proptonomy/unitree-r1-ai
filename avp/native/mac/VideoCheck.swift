import CoreGraphics
import CoreText
import Foundation
import ImageIO
import Metal
import RealityKit
import simd

/// The app's WorldSim and WorldStage running together, offscreen on the Mac, as numbered PNGs for ffmpeg: a robot in each room of a world, copying a real recorded take.
/// It shows that worlds load, draw and simulate. It can't show the headset: not its displays, its passthrough, or the room safety, which needs ARKit and isn't in this path.
///     g1sim-check video <assets> <out dir> <world> <robot> --tracks file.avp [--from s] [--rooms n] [--seconds s]
@MainActor
func videoCheck(assets: URL, out: String, world: String, robot: String, tracks: String, from: Double, rooms: Int, seconds: Double) async throws {
    let library = AssetLibrary(root: assets)
    let sim = try openWorld(library, world: world, robot: robot).0
    let info = sim.worldInfo
    // The largest rooms: a laundry cupboard has nowhere to stand a camera.
    func area(_ p: [[Double]]) -> Double {
        guard p.count > 2 else { return 0 }
        return abs((0..<p.count).reduce(0.0) { $0 + p[$1][0] * p[($1 + 1) % p.count][1] - p[($1 + 1) % p.count][0] * p[$1][1] }) / 2
    }
    func inside(_ x: Double, _ y: Double, _ p: [[Double]]) -> Bool {
        var hit = false
        for i in 0..<p.count {
            let a = p[i], b = p[(i + 1) % p.count]
            if (a[1] > y) != (b[1] > y), x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] { hit.toggle() }
        }
        return hit
    }
    let candidates = (info?.spawns ?? []).filter { !$0.id.hasPrefix("chore") }.map { s in
        (s, (info?.rooms ?? []).first { inside(s.x, s.y, $0.polygon) }.map { area($0.polygon) } ?? 0)
    }
    let spawns = Array(candidates.sorted { $0.1 > $1.1 }.prefix(rooms).map(\.0))
    guard let first = spawns.first else { throw NSError(domain: "video", code: 1, userInfo: [NSLocalizedDescriptionKey: "no spawns in \(world)"]) }
    let take = try Take(path: tracks)
    sim.stand(x: first.x, y: first.y, yaw: first.yaw)
    sim.settle()

    let stage = WorldStage()
    try await stage.load(library: library, world: world, robot: robot, sim: sim)
    stage.root.isEnabled = true
    stage.view.root.isEnabled = true      // the app enables it when it first places the world
    stage.root.orientation = simd_quatf(angle: -.pi / 2, axis: SIMD3(1, 0, 0))
    stage.root.position = .zero
    print("\(world) \(robot): robot \(stage.view.triangles) triangles, world \(stage.header?.triangles ?? 0) triangles")

    let renderer = try RealityRenderer()
    renderer.entities.append(stage.root)
    if let image = HouseBuilder.environmentImage() {
        renderer.lighting.resource = try await EnvironmentResource(equirectangular: image, withName: "warm-room")
        renderer.lighting.intensityExponent = 0.5
    }
    let (width, height) = (1280, 720)
    let device = MTLCreateSystemDefaultDevice()!
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: width, height: height, mipmapped: false)
    desc.usage = [.renderTarget, .shaderRead]
    desc.storageMode = .shared
    let tex = device.makeTexture(descriptor: desc)!
    let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: tex))
    let cam = PerspectiveCamera()
    cam.camera.fieldOfViewInDegrees = 72
    cam.camera.near = 0.05
    cam.camera.far = 80
    renderer.entities.append(cam)
    renderer.activeCamera = cam
    func render() async throws {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            do {
                try renderer.updateAndRender(deltaTime: 0.04, cameraOutput: output, onComplete: { _ in c.resume() })
            } catch {
                c.resume(throwing: error)
            }
        }
    }
    var poses = [Float](repeating: 0, count: 7 * Int(sim.m.pointee.nbody))
    func showRobot() {
        for b in 0..<Int(sim.m.pointee.nbody) {
            for k in 0..<3 { poses[7 * b + k] = Float(sim.d.pointee.xpos[3 * b + k]) }
            for k in 0..<4 { poses[7 * b + 3 + k] = Float(sim.d.pointee.xquat[4 * b + k]) }
        }
        stage.view.show(poses: poses)
    }
    let controls = ControlState(copyArms: true, mode: .stay, view: .behind)
    var frame = 0, startMaxTilt = 0.0, tickSum = 0.0, ticks = 0
    var takeClock = from
    for (roomIndex, spawn) in spawns.enumerated() {
        if roomIndex > 0 {
            sim.stand(x: spawn.x, y: spawn.y, yaw: spawn.yaw)
            sim.settle()
        }
        let frames = Int(seconds * 25)
        let anchor = sim.basePosition()     // the camera belongs to the room: a robot that falls isn't followed through a wall
        // Where a camera has room: the clearest way out from the robot by the world's own colliders, with a preference for behind it.
        func clear(_ angle: Double) -> Double {
            let b = sim.basePosition()
            let start = 0.45
            var from = [b.x + cos(angle) * start, b.y + sin(angle) * start, 1.35]
            var along = [cos(angle), sin(angle), 0.0]
            var geom: Int32 = -1
            let hit = mj_ray(sim.m, sim.d, &from, &along, nil, true, -1, &geom, nil)
            return hit < 0 ? 9 : start + hit
        }
        let facing = sim.robot.yaw(sim.d)
        var bestAngle = facing + .pi, bestScore = -1.0
        for k in 0..<36 {
            let angle = facing + .pi * 2 * Double(k) / 36
            // the worst of this way and its neighbours, as the camera swings through them
            let room = min(clear(angle), clear(angle - 0.25), clear(angle + 0.25))
            // a window isn't a collider: the camera stays over a room, or it's looking in from the garden
            let base = sim.basePosition()
            let far = min(1.6, room - 0.25)
            guard far > 0.4, [angle - 0.25, angle, angle + 0.25].allSatisfy({ a in
                (info?.rooms ?? []).contains { inside(base.x + cos(a) * far, base.y + sin(a) * far, $0.polygon) }
            }) else { continue }
            let score = min(room, 1.7) + 0.35 * cos(angle - (facing + .pi))
            if score > bestScore { bestScore = score; bestAngle = angle }
        }
        let reach = max(0.7, min(1.6, min(clear(bestAngle), clear(bestAngle - 0.25), clear(bestAngle + 0.25)) - 0.25))
        for f in 0..<frames {
            for _ in 0..<2 {      // 50 Hz ticks, 25 frames a second
                let (h, hands) = take.at(takeClock)
                let t0 = Date()
                sim.prepareTick(head: h, hands: hands, controls: controls)
                for _ in 0..<sim.substeps { sim.substep() }
                sim.finishTick()
                tickSum += Date().timeIntervalSince(t0) * 1000
                ticks += 1
                takeClock += 0.02
            }
            showRobot()
            startMaxTilt = max(startMaxTilt, sim.tilt())
            let b = anchor
            let a = bestAngle + (Double(f) / Double(frames) - 0.5) * 0.5      // a slow arc, through the clear way
            let ex = b.x + cos(a) * reach, ey = b.y + sin(a) * reach
            let eye = SIMD3(Float(ex), 1.45, Float(-ey))
            let look = SIMD3(Float(b.x), 0.95, Float(-b.y))
            cam.look(at: look, from: eye, relativeTo: nil)
            let settle = (f == 0 ? 3 : 1)      // the first frames have no lighting probes yet
            for _ in 0..<settle { try await render() }
            let roomName = (info?.rooms ?? []).first { inside(spawn.x, spawn.y, $0.polygon) }?.label ?? spawn.label
            let caption = "\(info?.name ?? world), \(roomName) · \(robotTitle(robot)) copying a real recorded take · Robot World's code, on a Mac, offscreen · not the headset"
            try writeFrame(texture: tex, caption: caption, to: String(format: "%@/f%05d.png", out, frame))
            frame += 1
        }
        print(String(format: "  %@: %d frames so far, tilt so far %.1f deg, tick %.2f ms", spawn.label, frame, startMaxTilt, tickSum / Double(max(1, ticks))))
    }
}

private func robotTitle(_ id: String) -> String {
    ["g1": "Unitree G1", "r1": "Unitree R1", "h1": "Unitree H1", "h1_2": "Unitree H1-2", "t1": "Booster T1", "x1": "AgiBot X1", "bhl": "Berkeley Humanoid Lite"][id] ?? id
}

private func writeFrame(texture: MTLTexture, caption: String, to path: String) throws {
    let w = texture.width, h = texture.height
    var px = [UInt8](repeating: 0, count: 4 * w * h)
    texture.getBytes(&px, bytesPerRow: 4 * w, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.62))
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: 34))
    let font = CTFontCreateWithName("Helvetica" as CFString, 17, nil)
    let text = NSAttributedString(string: caption, attributes: [kCTFontAttributeName as NSAttributedString.Key: font, kCTForegroundColorAttributeName as NSAttributedString.Key: CGColor(red: 1, green: 1, blue: 1, alpha: 1)])
    let line = CTLineCreateWithAttributedString(text)
    ctx.textPosition = CGPoint(x: 12, y: 11)
    CTLineDraw(line, ctx)
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
    CGImageDestinationFinalize(dest)
}
