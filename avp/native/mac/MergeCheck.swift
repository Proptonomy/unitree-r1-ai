import Foundation
import QuartzCore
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

/// What drawing costs while the robot walks, the app's own WorldStage and RobotView per frame (poses, the room's light, shadows) through RealityKit offscreen.
/// The headset's frame rate halved for 10 s while a G1 walked: this times the Mac's CPU side per frame and the whole frame, with and without each piece. NO_RELIGHT=1, NO_SHADOWS=1.
///     g1sim-check frames <assets> <world> <robot> [seconds]
@MainActor
func framesCheck(assets: URL, world: String, robot: String, seconds: Double) async throws {
    let library = AssetLibrary(root: assets)
    let (sim, info) = try openWorld(library, world: world, robot: robot)
    if let s = info.spawns.first { sim.stand(x: s.x, y: s.y, yaw: s.yaw) }
    sim.settle()
    let stage = WorldStage()
    try await stage.load(library: library, world: world, robot: robot, sim: sim)
    if ProcessInfo.processInfo.environment["NO_RELIGHT"] != nil { stage.view.probeNear = nil }
    stage.root.isEnabled = true
    stage.view.root.isEnabled = true
    stage.root.orientation = simd_quatf(angle: -.pi / 2, axis: SIMD3(1, 0, 0))
    let renderer = try RealityRenderer()
    renderer.entities.append(stage.root)
    let device = MTLCreateSystemDefaultDevice()!
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: 1280, height: 960, mipmapped: false)
    desc.usage = [.renderTarget, .shaderRead]
    desc.storageMode = .shared
    let tex = device.makeTexture(descriptor: desc)!
    let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: tex))
    let cam = PerspectiveCamera()
    renderer.entities.append(cam)
    renderer.activeCamera = cam
    let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
    let none = HandInput(pose: nil, tracked: false)
    var c = ControlState(copyArms: false, mode: .stay, view: .behind)
    // a walk through the rooms: a route to the furthest spawn
    if let far = info.spawns.max(by: { simd_length(V2($0.x, $0.y) - V2(sim.basePosition().x, sim.basePosition().y)) < simd_length(V2($1.x, $1.y) - V2(sim.basePosition().x, sim.basePosition().y)) }) {
        c.mode = .send
        sim.prepareTick(head: head, hands: [none, none], controls: c)       // into Send first: a mode change clears a route
        for _ in 0..<sim.substeps { sim.substep() }
        sim.finishTick()
        print("route to \(far.id): \(sim.send(to: V2(far.x, far.y)) ? "found" : "refused")")
    }
    var cpu = [Double](), whole = [Double](), relights = 0
    let frames = Int(seconds * 90)
    for f in 0..<frames {
        if f % 2 == 0 {     // 50 Hz physics under a 90 Hz display, near enough
            sim.prepareTick(head: head, hands: [none, none], controls: c)
            for _ in 0..<sim.substeps { sim.substep() }
            sim.finishTick()
        }
        var poses = [Float](repeating: 0, count: 7 * Int(sim.m.pointee.nbody))
        for b in 0..<Int(sim.m.pointee.nbody) {
            for k in 0..<3 { poses[7 * b + k] = Float(sim.d.pointee.xpos[3 * b + k]) }
            for k in 0..<4 { poses[7 * b + 3 + k] = Float(sim.d.pointee.xquat[4 * b + k]) }
        }
        let b = sim.basePosition(), yaw = sim.robot.yaw(sim.d)
        cam.look(at: SIMD3(Float(b.x), 0.8, Float(-b.y)), from: SIMD3(Float(b.x - cos(yaw) * 1.6), 1.5, Float(-(b.y - sin(yaw) * 1.6))), relativeTo: nil)
        let t0 = CACurrentMediaTime()
        stage.view.show(poses: poses)
        let t1 = CACurrentMediaTime()
        try await withCheckedThrowingContinuation { (k: CheckedContinuation<Void, Error>) in
            do { try renderer.updateAndRender(deltaTime: 1.0 / 90, cameraOutput: output, onComplete: { _ in k.resume() }) } catch { k.resume(throwing: error) }
        }
        let t2 = CACurrentMediaTime()
        cpu.append((t1 - t0) * 1000)
        whole.append((t2 - t0) * 1000)
        relights = stage.view.relightCount
    }
    func p(_ v: [Double], _ q: Double) -> Double { v.sorted()[min(v.count - 1, Int(Double(v.count) * q))] }
    print(String(format: "%@ %@ walking %.1f m: our CPU per frame median %.2f p95 %.2f max %.2f ms; whole frame median %.1f p95 %.1f max %.1f ms; relit %d times",
                 world, robot, simd_length(V2(sim.basePosition().x, sim.basePosition().y) - V2(info.spawns[0].x, info.spawns[0].y)), p(cpu, 0.5), p(cpu, 0.95), cpu.max() ?? 0, p(whole, 0.5), p(whole, 0.95), whole.max() ?? 0, relights))
}

/// PanelPlace and PanelWatch, the app's own: where the panel goes, a drag, and when it counts as lost.
func panelCheck() {
    var failures = [String]()
    func expect(_ ok: Bool, _ what: String) { print((ok ? "ok    " : "FAIL  ") + what); if !ok { failures.append(what) } }
    let head = SIMD3<Float>(0, 1.6, 0), ahead = SIMD3<Float>(0, 0, -1)
    let p = PanelPlace.spot(head: head, forward: ahead)
    let to = p - head
    let angle = atan2(-to.x, -to.z) * 180 / .pi      // positive: to the left
    expect(abs(angle - 35) < 0.5 && abs(simd_length(SIMD2(to.x, to.z)) - 0.7) < 0.01 && abs(to.y + 0.3) < 0.001,
           String(format: "a new panel: %.0f° to the left, %.2f m out, %.2f m below the eyes", angle, simd_length(SIMD2(to.x, to.z)), -to.y))
    let looking = PanelPlace.spot(head: head, forward: SIMD3(1, -0.4, 0))
    let to2 = looking - head
    expect(abs(atan2(to2.z, to2.x) * 180 / .pi + 35) < 0.5, "looking along +x (and down): the panel 35° to that side's left, level")
    let q = PanelPlace.facing(from: p, to: head)
    let normal = q.act(SIMD3<Float>(0, 0, 1))
    expect(simd_dot(normal, simd_normalize(head - p)) > 0.99, "it faces the person")
    expect(!PanelPlace.outOfView(panel: p, head: head, forward: ahead), "at its spot it's in view")
    expect(PanelPlace.outOfView(panel: head + SIMD3(0, -0.3, 0.7), head: head, forward: ahead), "behind them: out of view")
    expect(PanelPlace.outOfView(panel: head + SIMD3(0, 0, -2.6), head: head, forward: ahead), "2.6 m ahead: too far")
    expect(!PanelPlace.outOfView(panel: head + SIMD3(-0.7, 0, 0), head: head, forward: ahead), "90° to the side: still in view")
    let moved = PanelPlace.dragged(start: p, grab: p + SIMD3(0, -0.2, 0), hand: p + SIMD3(0.3, -0.1, 0.1))
    expect(simd_length(moved - (p + SIMD3(0.3, 0.1, 0.1))) < 1e-5, "a drag moves it by the hand's own move")
    var w = PanelWatch()
    var t = 0.0, shownAt: Double?
    while t < 5 { if w.step(outOfView: true, now: t), shownAt == nil { shownAt = t }; t += 1.0 / 90 }
    expect(shownAt.map { abs($0 - 3) < 0.02 } ?? false, String(format: "out of view: the pill after %.2f s", shownAt ?? -1))
    expect(!w.step(outOfView: false, now: t), "back in view: no pill")
    // Rejoin: inside, back with the robot when it arrives by itself or when they're 0.9 m from it for 1.2 s
    var r = Rejoin()
    var at: Double?
    t = 0
    while t < 3 { if r.step(inside: true, distance: 1.2, goingAlone: false, arrived: false, now: t), at == nil { at = t }; t += 1.0 / 90 }
    expect(at.map { abs($0 - 1.2) < 0.02 } ?? false, String(format: "walked 1.2 m off: back with it after %.2f s", at ?? -1))
    r = Rejoin()
    var fired = false
    for k in 0..<200 { fired = fired || r.step(inside: true, distance: 0.6, goingAlone: false, arrived: false, now: Double(k) / 90) }
    expect(!fired, "0.6 m off, a lagging walk: left alone")
    r = Rejoin()
    fired = false
    for k in 0..<200 { fired = fired || r.step(inside: true, distance: 3, goingAlone: true, arrived: false, now: Double(k) / 90) }
    expect(!fired, "while it walks off by itself: not yet")
    expect(r.step(inside: true, distance: 3, goingAlone: false, arrived: true, now: 3), "and when it arrives: back with it")
    r = Rejoin()
    fired = false
    for k in 0..<300 { fired = fired || r.step(inside: false, distance: 3, goingAlone: false, arrived: false, now: Double(k) / 90) }
    expect(!fired, "behind it: never")
    if !failures.isEmpty { die("FAILED: \(failures.joined(separator: "; "))") }
    print("panel: PASS")
}

/// The same chore again and again in one simulation, as the app's Again does (SimLoop's startTask: reset, stand at the spawn, settle, ease the arms in).
/// Something that survives the reset shows as a chore that passes the first time and not after. --fresh: a new simulation each time, to compare.
///     g1sim-check again <assets> <world> <robot> <task> [times] [--fresh]
func againCheck(assets: URL, world: String, robot: String, taskID: String, times: Int, fresh: Bool) throws {
    let library = AssetLibrary(root: assets)
    var (sim, info) = try openWorld(library, world: world, robot: robot)
    guard let task = info.tasks.first(where: { $0.id == taskID }) else { die("no \(taskID)") }
    for k in 0..<times {
        if fresh, k > 0 { (sim, info) = try openWorld(library, world: world, robot: robot) }
        sim.reset()
        let s = task.spawn.flatMap { n in info.spawns.first { $0.id == n } } ?? info.spawns[0]
        sim.stand(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { info.floors[$0].z } ?? 0)
        if ProcessInfo.processInfo.environment["FORGET"] != nil { sim.map.forgetPerson() }
        sim.settle(seconds: 0.5)
        sim.easeArmsIn()
        let state = SimTaskState(sim)
        var a = TaskAttempt(task: task)
        let p = ScriptedPerson(sim: sim, task: task)
        p.log = { _ in }
        var t = 0.0
        while t < task.seconds, a.phase == .running {
            let (head, hands, c) = p.tick()
            sim.prepareTick(head: head, hands: hands, controls: c)
            for _ in 0..<sim.substeps { sim.substep() }
            sim.finishTick()
            a.step(state: state, fell: sim.fell, dt: Humanoid.stepDt)
            t += Humanoid.stepDt
        }
        print(String(format: "%d: %@ in %.1f s, held it %@, slips %d lost %d, the %@ at the start (%.2f %.2f %.2f)", k + 1, "\(a.phase)", t, p.heldEver ? "yes" : "no", sim.hands.slips, sim.hands.lost,
                     task.needs.first ?? "", 0, 0, 0))
    }
}

/// Watching from behind: after standing the robot at each spawn, where does the person end up: on clear floor inside a room, or in a wall or outside?
///     g1sim-check behind <assets> [world...]
func behindCheck(assets: URL, only: [String]) throws {
    let library = AssetLibrary(root: assets)
    func inside(_ p: V2, _ rooms: [WorldInfo.RoomInfo]) -> Bool {
        rooms.contains { r in
            let poly = r.polygon
            var c = false
            var j = poly.count - 1
            for i in 0..<poly.count {
                if (poly[i][1] > p.y) != (poly[j][1] > p.y), p.x < (poly[j][0] - poly[i][0]) * (p.y - poly[i][1]) / (poly[j][1] - poly[i][1]) + poly[i][0] { c.toggle() }
                j = i
            }
            return c
        }
    }
    var good = 0, total = 0
    for info in library.worlds where only.isEmpty || only.contains(info.id) {
        let (sim, _) = try openWorld(library, world: info.id, robot: "g1")
        var bad: [String] = []
        for s in info.spawns {
            sim.stand(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { info.floors[$0].z } ?? 0)
            let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
            sim.prepareTick(head: head, hands: [HandInput(pose: nil, tracked: false), HandInput(pose: nil, tracked: false)], controls: ControlState(copyArms: false, mode: .stay, view: .behind))
            guard let f = sim.frame else { continue }
            let p = f.fromARKit(V3(0, 1.6, 0))
            let at = V2(p.x, p.y)
            total += 1
            if sim.walker.clear.at(at) >= 0.2 && inside(at, info.rooms) { good += 1 } else { bad.append(s.id) }
        }
        print("\(info.id): \(info.spawns.count - bad.count) of \(info.spawns.count) put the person on clear floor" + (bad.isEmpty ? "" : "; not: " + bad.joined(separator: ", ")))
    }
    print("behind: \(good) of \(total)")
}
