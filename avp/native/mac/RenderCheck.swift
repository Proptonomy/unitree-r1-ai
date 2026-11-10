import CoreGraphics
import Foundation
import ImageIO
import Metal
import RealityKit
import simd

/// A world and a robot as the app draws them (WorldStage), offscreen on the Mac by RealityKit's own renderer, to PNGs.
/// It can show geometry, materials, light and how a robot stands in a room. It can't show the headset's displays or passthrough, or Your Room's real light.
///     g1sim-check render <assets> <out dir> <world | your_room> <robot> [--task id] [--tracks file.avp --at s]
@MainActor
func renderCheck(assets: URL, out: String, world: String, robot: String, task taskID: String?, tracks: String?, at: Double, scene: String?) async throws {
    let library = AssetLibrary(root: assets)
    let sim: WorldSim
    if world == AssetLibrary.yourRoomID {
        sim = try makeSim(assets, robot: robot)
    } else {
        sim = try openWorld(library, world: world, robot: robot).0
    }
    let info = sim.worldInfo
    let task = taskID.flatMap { id in info?.tasks.first { $0.id == id } }
    let spawn = (task?.spawn).flatMap { s in info?.spawns.first { $0.id == s } } ?? info?.spawns.first
    if let spawn { sim.stand(x: spawn.x, y: spawn.y, yaw: spawn.yaw) }
    sim.settle()
    let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
    let none = HandInput(pose: nil, tracked: false)
    var c = ControlState(copyArms: scene == "face", mode: .stay, facing: scene == "face", view: .behind)
    c.wave = scene == "wave"
    if let tracks {
        let take = try Take(path: tracks)
        while sim.time < at {
            let (h, hands) = take.at(sim.time)
            sim.prepareTick(head: h, hands: hands)
            for _ in 0..<sim.substeps { sim.substep() }
            sim.finishTick()
        }
    } else {
        while sim.time < at {
            sim.prepareTick(head: head, hands: [none, none], controls: c)
            c.wave = false
            for _ in 0..<sim.substeps { sim.substep() }
            sim.finishTick()
        }
    }
    if sim.frame == nil { sim.place(head: head) }
    var poses = [Float](repeating: 0, count: 7 * Int(sim.m.pointee.nbody))
    for b in 0..<Int(sim.m.pointee.nbody) {
        for k in 0..<3 { poses[7 * b + k] = Float(sim.d.pointee.xpos[3 * b + k]) }
        for k in 0..<4 { poses[7 * b + 3 + k] = Float(sim.d.pointee.xquat[4 * b + k]) }
    }
    let stage = WorldStage()
    let t0 = Date()
    try await stage.load(library: library, world: world, robot: robot, sim: sim)
    stage.view.show(poses: poses)
    if let task { stage.showTask(task, sim: sim) }
    // In MuJoCo's own frame here: the root stays put, the cameras go where a person would stand.
    stage.root.isEnabled = true
    stage.view.root.isEnabled = true      // the app enables it when it first places the world
    stage.root.orientation = simd_quatf(angle: -.pi / 2, axis: SIMD3(1, 0, 0))       // z up to y up: x, y, z in MuJoCo become x, z, -y for RealityKit
    stage.root.position = .zero
    print(String(format: "loaded in %.1f s, robot %d triangles, world %d triangles, %d draw calls", Date().timeIntervalSince(t0), stage.view.triangles, stage.header?.triangles ?? 0, stage.built?.drawCalls ?? 0))

    let renderer = try RealityRenderer()
    renderer.entities.append(stage.root)
    if stage.built == nil {
        renderer.lighting.resource = try await plainRoomLight()
        renderer.lighting.intensityExponent = 0.3
    } else if let image = HouseBuilder.environmentImage() {
        renderer.lighting.resource = try await EnvironmentResource(equirectangular: image, withName: "warm-room")
        renderer.lighting.intensityExponent = 0.5
    }
    let size = 1280
    let b = sim.basePosition()
    let yaw = sim.robot.yaw(sim.d)
    func point(_ forward: Double, _ left: Double, _ up: Double) -> SIMD3<Float> {
        let x = b.x + cos(yaw) * forward - sin(yaw) * left, y = b.y + sin(yaw) * forward + cos(yaw) * left
        return SIMD3(Float(x), Float(up), Float(-y))
    }
    var views: [(String, SIMD3<Float>, SIMD3<Float>)] = [
        ("front", point(1.7, 0.35, 1.15), point(0, 0, 0.8)),
        ("eye", point(-1.1, 0, 1.6), point(0, 0, 0.85)),
        ("close", point(0.65, 0.2, 1.0), point(0, 0, 1.0)),
        ("feet", point(0.9, 0.5, 0.45), point(0, 0, 0.1)),
    ]
    for room in info?.spawns.prefix(5) ?? [] {
        let f = SIMD2(Float(cos(room.yaw)), Float(sin(room.yaw)))
        views.append(("room_\(room.id)", SIMD3(Float(room.x), 1.6, Float(-room.y)), SIMD3(Float(room.x) + f.x * 2, 1.3, Float(-room.y) - f.y * 2)))
    }
    if let r = task?.regions.first {
        // what the task shows: from over the robot's shoulder, towards where it goes
        let c = SIMD3(Float(r.center[0]), Float(r.center[2]), Float(-r.center[1]))
        views.append(("task", point(-0.5, 0.2, 1.65), c))
    }
    let device = MTLCreateSystemDefaultDevice()!
    func shoot(_ name: String, _ eye: SIMD3<Float>, _ look: SIMD3<Float>) async throws {
        let cam = PerspectiveCamera()
        cam.camera.fieldOfViewInDegrees = 72
        cam.camera.near = 0.05
        cam.camera.far = 80
        cam.look(at: look, from: eye, relativeTo: nil)
        renderer.entities.append(cam)
        renderer.activeCamera = cam
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: size, height: size * 3 / 4, mipmapped: false)
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .shared
        let tex = device.makeTexture(descriptor: desc)!
        let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: tex))
        for _ in 0..<3 {      // the first frames have no lighting probes yet
            try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
                do {
                    try renderer.updateAndRender(deltaTime: 0.02, cameraOutput: output, onComplete: { _ in c.resume() })
                } catch {
                    c.resume(throwing: error)
                }
            }
        }
        try write(texture: tex, to: "\(out)/\(name).png")
        renderer.entities.removeAll { $0 === cam }
    }
    for (name, eye, look) in views { try await shoot(name, eye, look) }

    // The app's own chain, as the session does it: the person at a real pose in a real room, the room's frame from WorldSim, RobotView.apply, the camera at their eye.
    // If the frame or the axes were wrong, here's where it would show: a world on its side, or a robot somewhere other than in front of them.
    for (name, view, pose) in [("app_behind", PersonView.behind, [0.4, 1.62, -0.3, 0, sin(0.35), 0, cos(0.35)]), ("app_inside", PersonView.inside, [0.4, 1.62, -0.3, 0, sin(0.35), 0, cos(0.35)])] as [(String, PersonView, [Double])] {
        var ctl = ControlState(copyArms: false, mode: .stay, view: view)
        ctl.mode = .stay
        sim.prepareTick(head: pose, hands: [none, none], controls: ctl)
        for _ in 0..<sim.substeps { sim.substep() }
        sim.finishTick()
        sim.place(head: pose)
        var now = [Float](repeating: 0, count: 7 * Int(sim.m.pointee.nbody))
        for b in 0..<Int(sim.m.pointee.nbody) {
            for k in 0..<3 { now[7 * b + k] = Float(sim.d.pointee.xpos[3 * b + k]) }
            for k in 0..<4 { now[7 * b + 3 + k] = Float(sim.d.pointee.xquat[4 * b + k]) }
        }
        stage.view.show(poses: now)
        stage.root.transform = .identity        // the app's root carries no turn of its own: the frame is all of it
        stage.view.apply(frame: sim.frame!)
        let q = simd_quatf(ix: Float(pose[3]), iy: Float(pose[4]), iz: Float(pose[5]), r: Float(pose[6]))
        let eye = SIMD3(Float(pose[0]), Float(pose[1]), Float(pose[2]))
        let pelvis = sim.basePosition()
        let inRoom = sim.frame!.toARKit.rotation * pelvis + sim.frame!.toARKit.position
        print(String(format: "%@: pelvis in the room at (%.2f, %.2f, %.2f), the person at (%.2f, %.2f, %.2f), looking along (%.2f, %.2f, %.2f)", name, inRoom.x, inRoom.y, inRoom.z, eye.x, eye.y, eye.z, q.act(SIMD3<Float>(0, 0, -1)).x, q.act(SIMD3<Float>(0, 0, -1)).y, q.act(SIMD3<Float>(0, 0, -1)).z))
        try await shoot(name, eye, eye + q.act(SIMD3<Float>(0, -0.25, -1)))
    }
}

/// For Your Room's previews only: a soft grey room standing in for whatever real one it'll be in.
@MainActor
private func plainRoomLight() async throws -> EnvironmentResource {
    let w = 512, h = 256
    var px = [UInt8](repeating: 255, count: 4 * w * h)
    for y in 0..<h {
        let t = Double(y) / Double(h - 1)
        let v = UInt8(max(0, min(255, 225 - 110 * t)))
        for x in 0..<w { px[4 * (y * w + x)] = v; px[4 * (y * w + x) + 1] = v; px[4 * (y * w + x) + 2] = v }
    }
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    return try await EnvironmentResource(equirectangular: ctx.makeImage()!, withName: "plain")
}

func write(texture: MTLTexture, to path: String) throws {
    let w = texture.width, h = texture.height
    var px = [UInt8](repeating: 0, count: 4 * w * h)
    texture.getBytes(&px, bytesPerRow: 4 * w, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
    CGImageDestinationFinalize(dest)
}
