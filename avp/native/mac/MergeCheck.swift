import Foundation
import Metal
import RealityKit
import simd

/// What the merged app's panel does, through the app's own WorldStage, offscreen: one world, robots switched in place, the house off and on, and no robot.
///     g1sim-check merge <assets> <out> <world> <robot,robot,...>
@MainActor
func mergeCheck(assets: URL, out: String, world: String, robots: [String]) async throws {
    let library = AssetLibrary(root: assets)
    let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
    let none = HandInput(pose: nil, tracked: false)
    func settled(_ robot: String, at: (Double, Double, Double)?) throws -> WorldSim {
        let (sim, info) = try openWorld(library, world: world, robot: robot)
        if let at { sim.stand(x: at.0, y: at.1, yaw: at.2) } else if let s = info.spawns.first { sim.stand(x: s.x, y: s.y, yaw: s.yaw) }
        sim.settle()
        var c = ControlState(copyArms: false, mode: .stay, view: .behind)
        c.wave = true
        for _ in 0..<60 {
            sim.prepareTick(head: head, hands: [none, none], controls: c)
            c.wave = false
            for _ in 0..<sim.substeps { sim.substep() }
            sim.finishTick()
        }
        return sim
    }
    func poses(_ sim: WorldSim) -> [Float] {
        var p = [Float](repeating: 0, count: 7 * Int(sim.m.pointee.nbody))
        for b in 0..<Int(sim.m.pointee.nbody) {
            for k in 0..<3 { p[7 * b + k] = Float(sim.d.pointee.xpos[3 * b + k]) }
            for k in 0..<4 { p[7 * b + 3 + k] = Float(sim.d.pointee.xquat[4 * b + k]) }
        }
        return p
    }
    var sim = try settled(robots[0], at: nil)
    let at = (sim.basePosition().x, sim.basePosition().y, sim.robot.yaw(sim.d))
    let stage = WorldStage()
    try await stage.load(library: library, world: world, robot: robots[0], sim: sim)
    stage.view.show(poses: poses(sim))
    stage.root.isEnabled = true
    stage.view.root.isEnabled = true      // the app enables it when it first places the world
    stage.root.orientation = simd_quatf(angle: -.pi / 2, axis: SIMD3(1, 0, 0))
    let renderer = try RealityRenderer()
    renderer.entities.append(stage.root)
    if let image = HouseBuilder.environmentImage() {
        renderer.lighting.resource = try await EnvironmentResource(equirectangular: image, withName: "warm-room")
        renderer.lighting.intensityExponent = 0.5
    }
    let device = MTLCreateSystemDefaultDevice()!
    let b = sim.basePosition(), yaw = sim.robot.yaw(sim.d)
    // the camera where the world has room for one: the clearest way out from the robot, as VideoCheck finds it
    func clear(_ angle: Double) -> Double {
        var from = [b.x + cos(angle) * 0.45, b.y + sin(angle) * 0.45, 1.35], along = [cos(angle), sin(angle), 0.0]
        var geom: Int32 = -1
        let hit = mj_ray(sim.m, sim.d, &from, &along, nil, true, -1, &geom, nil)
        return hit < 0 ? 9 : 0.45 + hit
    }
    let best = (0..<36).map { yaw + Double($0) * .pi / 18 }.max { min(clear($0), 2.2) + 0.3 * cos($0 - yaw) < min(clear($1), 2.2) + 0.3 * cos($1 - yaw) }!
    let reach = max(0.8, min(1.8, clear(best) - 0.3))
    let eye = SIMD3(Float(b.x + cos(best) * reach), 1.45, Float(-(b.y + sin(best) * reach)))
    let look = SIMD3(Float(b.x), 0.75, Float(-b.y))
    func shoot(_ name: String) async throws {
        let cam = PerspectiveCamera()
        cam.camera.fieldOfViewInDegrees = 70
        cam.look(at: look, from: eye, relativeTo: nil)
        renderer.entities.append(cam)
        renderer.activeCamera = cam
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: 1280, height: 800, mipmapped: false)
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .shared
        let tex = device.makeTexture(descriptor: desc)!
        let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: tex))
        for _ in 0..<3 {
            try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
                do { try renderer.updateAndRender(deltaTime: 0.02, cameraOutput: output, onComplete: { _ in c.resume() }) } catch { c.resume(throwing: error) }
            }
        }
        try write(texture: tex, to: "\(out)/\(name).png")
        renderer.entities.removeAll { $0 === cam }
        print("  \(name).png")
    }
    var n = 1
    try await shoot(String(format: "%02d_%@_house_on", n, robots[0]))
    for robot in robots.dropFirst() {
        n += 1
        let t0 = Date()
        sim = try settled(robot, at: at)
        try await stage.swapRobot(library: library, world: world, robot: robot, sim: sim)
        stage.view.show(poses: poses(sim))
        print(String(format: "switched to %@ in %.1f s, the house kept", robot, Date().timeIntervalSince(t0)))
        try await shoot(String(format: "%02d_%@_switched", n, robot))
    }
    n += 1
    stage.showHouse(false)
    try await shoot(String(format: "%02d_house_off", n))
    n += 1
    stage.showHouse(true)
    try await shoot(String(format: "%02d_house_back_on", n))
    n += 1
    stage.showRobot(false)
    try await shoot(String(format: "%02d_no_robot_tour", n))
}

/// ImmersionChooser, the crown's portal rule, the app's own code, frame by frame at 90 Hz: fails open at once, comes back only after 2 s clear.
func crownCheck() {
    var c = ImmersionChooser()
    var failures = [String]()
    func expect(_ ok: Bool, _ what: String) { print((ok ? "ok    " : "FAIL  ") + what); if !ok { failures.append(what) } }
    var t = 0.0
    func run(_ seconds: Double, opacity: Float, wanted: Bool = true, why: String = "nearSomething") -> (switches: [String], progressiveAt: Double?, mixedWithin: Double?) {
        var out = [String](), on: Double?, off: Double?
        let start = t
        while t < start + seconds {
            if let r = c.step(guardOpacity: opacity, wanted: wanted, why: why, now: t) {
                out.append(r)
                if c.progressive { on = on ?? t - start } else { off = off ?? t - start }
            }
            t += 1.0 / 90
        }
        return (out, on, off)
    }
    expect(!c.progressive, "starts in mixed")
    var r = run(1.5, opacity: 0, why: "scanning")
    expect(!c.progressive && r.switches.isEmpty, "the look around: mixed, the room everywhere")
    r = run(3, opacity: 1)
    expect(c.progressive && (r.progressiveAt.map { abs($0 - 2) < 0.05 } ?? false), String(format: "clear: the portal after %.2f s, not before", r.progressiveAt ?? -1))
    r = run(0.5, opacity: 0.6)
    expect(!c.progressive && (r.mixedWithin.map { $0 < 0.02 } ?? false), String(format: "something real near: mixed within one frame (%.3f s), reason %@", r.mixedWithin ?? -1, r.switches.first ?? "none"))
    r = run(1.5, opacity: 1)
    expect(!c.progressive, "1.5 s clear again: still mixed")
    r = run(0.2, opacity: 0.98)
    r = run(1.9, opacity: 1)
    expect(!c.progressive, "a dip resets the 2 s")
    r = run(0.3, opacity: 1)
    expect(c.progressive, "and 2 s unbroken brings the portal back")
    r = run(0.1, opacity: 1, wanted: false, why: "show my room")
    expect(!c.progressive && r.switches.first == "show my room", "Show my room: mixed at once")
    r = run(3, opacity: 1, wanted: false, why: "crown off")
    expect(!c.progressive, "crown off: stays mixed")
    if !failures.isEmpty { die("FAILED: \(failures.joined(separator: "; "))") }
    print("crown: PASS")
}
