import CoreGraphics
import CoreText
import Foundation
import ImageIO
import Metal
import RealityKit
import simd

/// The game, played on the Mac by worldCheck's scripted person: a shift in a real world, every chore started the way SimLoop starts a task, scored by GameDirector from
/// TaskAttempt alone, recorded by PlayRecorder with the game's meta, and drawn offscreen by RealityKit with the game's marks in the room.
/// It can't show the headset: not its displays, its passthrough, its sound, the panel (SwiftUI), or the room safety (opacity is held at 1 here).
///     g1sim-check game <assets> <out dir> <world> <robot> [--chores a,b,c] [--level 0|1|2] [--recordings dir] [--fps n] [--no-video]
@MainActor
func gameCheck(assets: URL, out: String, world: String, robot: String, chores: [String]?, level: ShiftLevel, recordings: URL?, fps: Double, video: Bool, tutorial: Bool = false) async throws {
    let library = AssetLibrary(root: assets)
    let (sim, info) = try openWorld(library, world: world, robot: robot)
    let reach = library.reach(world: world)
    let planned = ShiftPlanner.shift(world: info, robot: robot, level: level, reach: reach, chores: chores)
    guard tutorial || planned != nil, let shift = planned ?? ShiftPlanner.shift(world: info, robot: robot, level: level, reach: [:], chores: Array(info.tasks.prefix(3).map(\.id))) else {
        die("no shift: \(world) has too few chores \(robot) can reach, or --chores names one it hasn't")
    }
    if tutorial {
        print("tutorial in \(world); the app opens it in \(GameDirector.tutorialWorld(library.worlds, reach: library.reach, built: { library.model(robot: "g1", world: $0) != nil }) ?? "none")")
    } else {
        print("shift \(shift.id): \(shift.chores.map { "\($0.task) \(Int($0.seconds)) s" }.joined(separator: ", "))")
        print("briefing: \(shift.briefing)")
    }
    let store = GameStore(folder: URL(fileURLWithPath: out).appendingPathComponent("progress"))
    let director = GameDirector(store: store)
    director.speechOn = false
    director.marks.soundOn = false
    for s in GameSound.allCases {
        let samples = s.samples
        guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite && abs($0) <= 1 }) else { die("FAIL sound \(s.rawValue)") }
        try s.writeWAV(to: URL(fileURLWithPath: "\(out)/sound_\(s.rawValue).wav"))
    }
    print("sounds: \(GameSound.allCases.count) synthesised, WAVs in \(out)")

    let stage = WorldStage()
    try await stage.load(library: library, world: world, robot: robot, sim: sim)
    stage.root.isEnabled = true
    stage.view.root.isEnabled = true      // the app enables it when it first places the world
    stage.root.orientation = simd_quatf(angle: -.pi / 2, axis: SIMD3(1, 0, 0))
    stage.root.position = .zero
    director.attach(world: stage.view.root, info: info) { name in
        let i = Int(mj_name2id(sim.m, Int32(mjOBJ_BODY.rawValue), name))
        return i >= 0 ? i : nil
    }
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
    // GAME_FOV, GAME_LOOK (0 the robot .. 1 the chore's thing): a wider shot, a robot kept mid-frame, for a small robot in a small room
    let env = ProcessInfo.processInfo.environment
    cam.camera.fieldOfViewInDegrees = env["GAME_FOV"].flatMap(Float.init) ?? 70
    let lookShare = env["GAME_LOOK"].flatMap(Float.init)
    cam.camera.near = 0.05
    cam.camera.far = 80
    renderer.entities.append(cam)
    renderer.activeCamera = cam
    var rendered = 0
    func render(_ dt: Float) async throws {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            do { try renderer.updateAndRender(deltaTime: TimeInterval(dt), cameraOutput: output, onComplete: { _ in c.resume() }) } catch { c.resume(throwing: error) }
        }
        rendered += 1
    }
    var poses = [Float](repeating: 0, count: 7 * Int(sim.m.pointee.nbody))
    func readPoses() {
        for b in 0..<Int(sim.m.pointee.nbody) {
            for k in 0..<3 { poses[7 * b + k] = Float(sim.d.pointee.xpos[3 * b + k]) }
            for k in 0..<4 { poses[7 * b + 3 + k] = Float(sim.d.pointee.xquat[4 * b + k]) }
        }
    }
    // A camera that follows the play from behind and above the robot's shoulder, looking at what the chore's about; eased, so it doesn't jump. MuJoCo's x, y, z; RealityKit's is x, z, -y.
    var eye: SIMD3<Float>?, look: SIMD3<Float>?
    func camera(focus: SIMD3<Float>) -> SIMD3<Float> {
        let b = sim.basePosition()
        let f = SIMD2(Float(Double(focus.x) - b.x), Float(Double(focus.y) - b.y))
        let dir = simd_length(f) > 0.2 ? simd_normalize(f) : SIMD2(Float(cos(sim.robot.yaw(sim.d))), Float(sin(sim.robot.yaw(sim.d))))
        // about where the player's eyes are: just behind the robot's head, a little to the side, never further back than the floor around it is clear.
        // Backed into a corner (a chore stood against a wall), swing round to the side with the most floor rather than film the inside of the wall.
        func room(_ d: SIMD2<Float>) -> Float {         // the floor straight back from the robot, up to the first thing in the way: not through a wall into the next room
            var back: Float = 0.2
            while back < 0.75, sim.walker.clear.at(V2(b.x - Double(d.x * (back + 0.05)), b.y - Double(d.y * (back + 0.05)))) >= 0.15 { back += 0.05 }
            return back
        }
        var view = dir, back = room(dir)
        if back < 0.45 {
            for deg in [35, -35, 70, -70, 105, -105] as [Float] {
                let a = deg * .pi / 180, d = SIMD2(dir.x * cos(a) - dir.y * sin(a), dir.x * sin(a) + dir.y * cos(a))
                let r = room(d)
                if r > back + 0.1 { view = d; back = r }
                if back >= 0.45 { break }
            }
        }
        let side = SIMD2(-view.y, view.x) * 0.15
        func open(_ p: SIMD3<Float>) -> Bool { sim.walker.clear.at(V2(Double(p.x), Double(p.y))) >= 0.12 }
        let head = Float(sim.robot.def.geometry.shoulderZ) + 0.6          // a little over its head: 1.7 m for the G1, lower for a smaller robot
        var e = SIMD3(Float(b.x) - view.x * back + side.x, Float(b.y) - view.y * back + side.y, back < 0.45 ? head + 0.45 : head)
        // nowhere behind it is floor: look down past its head from just above it
        if !open(e) { e = SIMD3(Float(b.x) - view.x * 0.08, Float(b.y) - view.y * 0.08, Float(sim.robot.def.geometry.shoulderZ) + 0.75) }
        // the thing alone would leave the robot under the picture, a small robot most of all: look between the two, so both are in it
        let chest = SIMD3(Float(b.x), Float(b.y), Float(sim.robot.def.geometry.shoulderZ) - 0.2)
        let toward = SIMD3(focus.x, focus.y, max(0.5, focus.z))
        let l = chest + (toward - chest) * (lookShare ?? (back < 0.45 ? 0.3 : 0.7))
        eye = eye.map { $0 + (e - $0) * 0.15 } ?? e
        if !open(eye!) { eye = e }          // easing across a wall would film its inside: cut instead
        look = look.map { $0 + (l - $0) * 0.2 } ?? l
        cam.look(at: SIMD3(look!.x, look!.z, -look!.y), from: SIMD3(eye!.x, eye!.z, -eye!.y), relativeTo: nil)
        return eye!
    }

    // SimLoop's task path, by hand: startTask resets the world and stands the robot at the chore's spawn, an attempt runs, PlayRecorder writes it with the game's meta.
    var attempt: TaskAttempt?
    var recorder: PlayRecorder?
    var person: ScriptedPerson?
    var lastFolder: String?
    var fellAt: Double?
    let state = SimTaskState(sim)
    func finishAttempt() {
        guard let a = attempt else { return }
        recorder?.finish(success: a.phase == .succeeded, seconds: a.elapsed, score: a.score, falls: a.falls, assistSeconds: sim.assistSeconds, outcome: "\(a.phase)", count: a.count,
                         extra: director.tally.recordingExtra(attempt: a, finishing: true))
        lastFolder = recorder?.folder.path
        recorder = nil
    }
    func startTask(_ id: String) {
        guard let task = info.tasks.first(where: { $0.id == id }) else { return }
        attempt?.abandon()
        finishAttempt()
        sim.reset()
        if let s = task.spawn.flatMap({ n in info.spawns.first { $0.id == n } }) ?? info.spawns.first {
            sim.stand(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { info.floors[$0].z } ?? 0)
        }
        sim.settle(seconds: 0.5)
        sim.easeArmsIn()
        let a = TaskAttempt(task: task)
        attempt = a
        if let recordings {
            recorder = try? PlayRecorder(in: recordings, world: info.id, task: task, taskJSON: library.rawTask(world: info.id, id: task.id), robot: robot,
                                         modelHash: library.modelHash(robot: robot, world: info.id), person: "scripted", source: 1, sim: sim, extra: director.tally.recordingExtra(attempt: a, finishing: false))
        }
        let p = ScriptedPerson(sim: sim, task: task)
        p.log = { print("    " + $0) }
        p.begin()
        person = p
        eye = nil
        print("  chore \(task.id) started from \(task.spawn ?? "?"), recording \(recorder?.folder.lastPathComponent ?? "off")")
    }

    let dt = Humanoid.stepDt
    var now = 0.0
    // The tutorial's person: stands, holds a hand out, pinches, walks 1.5 m, then presses Show My Room and back. The safety's opacity is played by this check
    // (it fades to 0 and back at 2 a second): on the Mac there's no room and no RoomGuard.
    var opacity: Float = 1, wantsRoom = false, roomShownAt: Double?
    var tutorialStep = ""
    var walkX = 0.0
    if tutorial {
        let s0 = info.spawns.first!
        sim.stand(x: s0.x, y: s0.y, yaw: s0.yaw)
        sim.settle(seconds: 0.5)
        director.startTutorial(now: now)
    } else {
        director.start(shift, now: now)
    }
    func tutorialInput() -> (head: [Double], hands: [HandInput], controls: ControlState) {
        var c = ControlState(copyArms: true, mode: .follow, view: .inside)
        c.assist = true
        let step = director.tutorial?.step
        if step == .walk { walkX += 0.35 * dt }
        let head: [Double] = [0, 1.6, -walkX, 0, 0, 0, 1]
        let none = HandInput(pose: nil, tracked: false)
        switch step {
        case .reach?, .pinch?:
            let hand = spHand(side: 1, wrist: V3(0.18, 1.4, -walkX - 0.5), along: V3(0, 0, -1), pinch: step == .pinch)
            return (head, [none, hand], c)
        default:
            return (head, [none, none], c)
        }
    }
    let limit = tutorial ? 90 : shift.totalSeconds + Double(shift.chores.count) * (ShiftRun.betweenSeconds + 5) + ShiftRun.briefingSeconds + 10
    let frameEvery = max(1, Int((1 / fps / dt).rounded()))
    var tick = 0, frameNo = 0
    var stills: [String: Int] = [:]          // which moments got a still
    let framesDir = "\(out)/frames"
    try? FileManager.default.removeItem(atPath: framesDir)
    try FileManager.default.createDirectory(atPath: framesDir, withIntermediateDirectories: true)
    var lastPhase = ""
    var heldWas = false
    var lastFrameAt = 0.0
    var wantStill: [(String, Int)] = []      // name, ticks from now
    while now < limit {
        // the person's half, then the physics: SimLoop's order
        if tutorial, fellAt == nil {
            let (head, hands, controls) = tutorialInput()
            sim.prepareTick(head: head, hands: hands, controls: controls)
        } else if let a = attempt, a.phase == .running, let p = person, fellAt == nil {
            let (head, hands, controls) = p.tick()
            recorder?.add(t: a.elapsed, sim: sim, head: head, hands: hands)
            sim.prepareTick(head: head, hands: hands, controls: controls)
        } else {
            sim.prepareIdleTick()
        }
        for _ in 0..<sim.substeps { sim.substep() }
        sim.finishTick()
        if var a = attempt {
            let was = a.phase
            a.step(state: state, fell: sim.fell, dt: dt)
            attempt = a
            if was == .running, a.phase != .running { finishAttempt() }
        }
        if sim.fell, fellAt == nil { fellAt = now; attempt?.noteFall(); print(String(format: "    %.1f s FELL", now)) }
        if let f = fellAt, now - f > 3 { sim.standAgain(); sim.settle(); sim.easeArmsIn(); fellAt = nil }       // SimLoop: up again 3 s after a fall, the task going on
        director.tally.observe(sim: sim, attempt: attempt)
        tick += 1
        now += dt
        // the main thread's half, about four times a second as SimStats is published
        if tick % 12 == 0 || attempt.map({ $0.phase != .running }) == true && tick % 3 == 0 {
            var stats = SimStats()
            if let a = attempt {
                stats.taskID = a.task.id; stats.taskPhase = a.phase; stats.taskElapsed = a.elapsed; stats.taskScore = a.score
                stats.taskCounted = a.count.counted; stats.taskNeeded = a.count.needed; stats.taskFalls = a.falls; stats.taskSeconds = a.task.seconds
            }
            stats.recordingFolder = lastFolder
            stats.fell = sim.fell
            readPoses()
            stage.view.show(poses: poses)
            let focus = director.run?.chore.flatMap { c in info.tasks.first { $0.id == c.task } }.map { t -> SIMD3<Float> in
                let held = director.tally.snapshot.holding.contains(t.needs.first)
                if held || t.needs.isEmpty, let r = t.regions.first { return SIMD3(Float(r.center[0]), Float(r.center[1]), Float(r.center[2])) }
                let p = state.position(t.needs.first ?? "")
                return SIMD3(Float(p.x), Float(p.y), Float(p.z))
            } ?? {
                // nothing to look at: ahead of the robot, as a person standing behind it looks
                let b = sim.basePosition(), y = sim.robot.yaw(sim.d)
                return SIMD3(Float(b.x + 1.6 * cos(y)), Float(b.y + 1.6 * sin(y)), 1.0)
            }()
            let viewer = camera(focus: focus)
            if tutorial {
                // Show My Room, as the player would press it: on, the room fades in; off once it's shown, the world comes back
                if director.tutorial?.step == .showRoom {
                    if roomShownAt == nil { roomShownAt = now; wantsRoom = true }
                    if wantsRoom, opacity <= 0.05, now - roomShownAt! > 1.5 { wantsRoom = false }
                }
                opacity = max(0, min(1, opacity + Float(now - lastFrameAt) * (wantsRoom ? -2 : 2)))
                stage.root.components.set(OpacityComponent(opacity: opacity))
                let st = director.tutorial?.step.map { "\($0)" } ?? "done"
                if st != tutorialStep {
                    print(String(format: "%6.1f s  tutorial: %@  | %@", now, st, director.caption))
                    wantStill.append(("t\(director.tutorial?.step.map { $0.rawValue + 1 } ?? 5)_\(st)", st == "done" ? 5 : 40))
                    tutorialStep = st
                }
            }
            let cmds = director.frame(GameSignals(stats: stats, tally: director.tally.snapshot.tally, opacity: opacity), poses: poses, viewer: viewer, wantsRoom: wantsRoom, now: now, dt: Float(now - lastFrameAt), world: stage.view.root)
            lastFrameAt = now
            for c in cmds {
                switch c {
                case .startTask(let id): startTask(id)
                case .stopTask:
                    attempt?.abandon()
                    finishAttempt()
                }
            }
            let phase = director.run.map { "\($0.phase)" } ?? "none"
            if phase != lastPhase {
                print(String(format: "%6.1f s  %@  | %@", now, phase, director.caption))
                lastPhase = phase
                if phase.hasPrefix("briefing") { wantStill.append(("1_briefing", 60)) }
                if phase.hasPrefix("between"), let r = director.run?.results.last {
                    wantStill.append((r.done ? "4_done_\(r.task)" : "4_failed_\(r.task)", 15))
                    print("    -> \(r.task): \(r.outcome.rawValue), \(String(format: "%.1f", r.seconds)) of \(Int(r.limit)) s, \(r.counted)/\(r.needed), falls \(r.falls), drops \(r.tally.drops), grip over \(String(format: "%.1f", r.tally.gripOverSeconds)) s, peak grip \(String(format: "%.0f", r.tally.peakGripN)) N, assist \(String(format: "%.1f", r.tally.assistSeconds)) s: \(r.points) points")
                }
                if phase.hasPrefix("playing") { wantStill.append(("2_reach_\(director.run?.chore?.task ?? "")", 150)) }
                if phase == "over" { wantStill.append(("5_over", 10)) }
            }
            let held = director.tally.snapshot.holding.contains { $0 != nil }
            if held, !heldWas, let c = director.run?.chore { wantStill.append(("3_carry_\(c.task)", 50)) }
            heldWas = held
        }
        // pictures: a video frame at the asked rate, and stills at the moments that matter
        wantStill = wantStill.map { ($0.0, $0.1 - 1) }
        let due = wantStill.filter { $0.1 <= 0 }.map(\.0).filter { stills[$0] == nil }
        wantStill.removeAll { $0.1 <= 0 }
        if (video && tick % frameEvery == 0) || !due.isEmpty {
            readPoses()
            stage.view.show(poses: poses)
            try await render(Float(dt) * Float(video ? frameEvery : 1))
            if rendered < 3 { try await render(0.02); try await render(0.02) }     // the first frames have no lighting probes yet
            let caption = gameCaption(director, info: info, robot: robot, now: now)
            if video, tick % frameEvery == 0 {
                try writeGameFrame(texture: tex, caption: caption, to: String(format: "%@/f%05d.png", framesDir, frameNo))
                frameNo += 1
            }
            for name in due {
                try writeGameFrame(texture: tex, caption: caption, to: "\(out)/\(name).png")
                stills[name] = tick
            }
        }
        if director.run?.phase == .over, wantStill.isEmpty { break }
        if tutorial, director.tutorial == nil, wantStill.isEmpty { break }
    }
    if tutorial {
        let p = store.load()
        print("\nTUTORIAL \(p.tutorialDone ? "done" : "NOT done") in \(String(format: "%.1f", now)) s; the robot's first apartment unlocked: \(firstOpen(p, library: library, robot: robot))")
        if !p.tutorialDone { die("FAIL: the tutorial didn't finish") }
        if video { print("\(frameNo) video frames in \(framesDir)") }
        print("stills: \(stills.keys.sorted().joined(separator: ", "))")
        return
    }
    guard let record = director.run?.record ?? director.lastRecord else { die("FAIL: the shift didn't finish in \(Int(limit)) s") }
    print("\nRESULT \(world) / \(robot) / \(shift.level.title): \(record.results.filter(\.done).count) of \(record.results.count) chores done, \(record.total) points, \(record.stars) stars, \(String(format: "%.1f", record.seconds)) s")
    for r in record.results {
        let lines = GameScore.points(r).lines.map { "\($0.label) \($0.points)" }.joined(separator: ", ")
        print("  \(r.task): \(r.outcome.rawValue) [\(lines)] recording \(r.recording ?? "none")")
    }
    // the score never says done where the physics didn't: each done chore's recording says success, each other one says it didn't
    for r in record.results {
        guard let folder = r.recording, let data = FileManager.default.contents(atPath: folder + "/meta.json"),
              let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { if recordings != nil { die("FAIL: \(r.task) has no recording") }; continue }
        let success = meta["success"] as? Bool ?? false
        let game = meta["game"] as? [String: Any]
        if success != r.done { die("FAIL: \(r.task) scored \(r.outcome.rawValue) but its recording says success \(success)") }
        if game?["run_id"] as? String != record.runID || game?["points"] as? Int != r.points { die("FAIL: \(r.task)'s meta.game doesn't match the run: \(String(describing: game))") }
    }
    let progress = store.load()
    print("progress: \(progress.shiftsPlayed) shift, best \(progress.bests[shift.id].map { "\($0.points) points, \($0.stars) stars" } ?? "none"); next apartment unlocked: \(nextUnlocked(progress, library: library, robot: robot, after: world))")
    if video { print("\(frameNo) video frames in \(framesDir)") }
    print("stills: \(stills.keys.sorted().joined(separator: ", "))")
}

/// The robot's first playable apartment, and whether the progress opens it.
private func firstOpen(_ p: GameProgress, library: AssetLibrary, robot: String) -> String {
    let order = ShiftPlanner.playOrder(library.worlds, robot: robot, reach: library.reach, built: { library.model(robot: robot, world: $0) != nil }).map(\.id)
    guard let first = order.first else { return "none: no apartment has a shift for \(robot)" }
    return "\(first) \(p.unlocked(world: first, level: .standard, order: order) ? "yes" : "no")"
}

private func nextUnlocked(_ p: GameProgress, library: AssetLibrary, robot: String, after world: String) -> String {
    let order = ShiftPlanner.playOrder(library.worlds, robot: robot, reach: library.reach, built: { library.model(robot: robot, world: $0) != nil }).map(\.id)
    guard let i = order.firstIndex(of: world), i + 1 < order.count else { return "none after \(world)" }
    return "\(order[i + 1]) \(p.unlocked(world: order[i + 1], level: .standard, order: order) ? "yes" : "no")"
}

@MainActor
private func gameCaption(_ d: GameDirector, info: WorldInfo, robot: String, now: Double) -> String {
    let run = d.run
    let chores = run.map { r in "\(r.results.filter(\.done).count)/\(r.shift.chores.count) done, \(r.total) pts" } ?? (d.tutorial != nil ? "tutorial" : "")
    let room = d.tutorial?.step == .showRoom ? " · (the world faded out: on the headset the real room shows here)" : ""
    return "\(info.name) · \(robot) · \(chores) · \(d.caption)\(room)"
}

/// Under every frame: whose pictures these are. FRAME_NOTE adds to it, e.g. the speed a video will be played at.
private let gameFrameLabel = "Robot World's code, on a Mac, offscreen · not the headset · a scripted player, not a person" + (ProcessInfo.processInfo.environment["FRAME_NOTE"].map { " · " + $0 } ?? "")

private func writeGameFrame(texture: MTLTexture, caption: String, to path: String) throws {
    let w = texture.width, h = texture.height
    var px = [UInt8](repeating: 0, count: 4 * w * h)
    texture.getBytes(&px, bytesPerRow: 4 * w, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.62))
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: 56))
    func line(_ s: String, size: CGFloat, y: CGFloat, alpha: CGFloat) {
        let font = CTFontCreateWithName("Helvetica" as CFString, size, nil)
        let text = NSAttributedString(string: s, attributes: [kCTFontAttributeName as NSAttributedString.Key: font, kCTForegroundColorAttributeName as NSAttributedString.Key: CGColor(red: 1, green: 1, blue: 1, alpha: alpha)])
        ctx.textPosition = CGPoint(x: 12, y: y)
        CTLineDraw(CTLineCreateWithAttributedString(text), ctx)
    }
    line(caption, size: 17, y: 30, alpha: 1)
    line(gameFrameLabel, size: 13, y: 10, alpha: 0.8)
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
    CGImageDestinationFinalize(dest)
}

/// The game's rules without a world: scoring never passes what the check didn't, the game's own time limit stops a chore, progression, the tutorial's steps.
///     g1sim-check game-logic
func gameLogicCheck() {
    var failures: [String] = []
    func expect(_ ok: Bool, _ what: String) { print((ok ? "ok    " : "FAIL  ") + what); if !ok { failures.append(what) } }
    let chores = [ShiftChore(task: "a", title: "A", seconds: 60), ShiftChore(task: "b", title: "B", seconds: 40), ShiftChore(task: "c", title: "C", seconds: 30)]
    let shift = GameShift(world: "w1", worldName: "Flat", robot: "g1", level: .standard, chores: chores)
    func sig(_ id: String?, _ p: TaskAttempt.Phase, _ e: Double, progress: Int = 0, falls: Int = 0, tally: ChoreTally = ChoreTally(), opacity: Float = 1) -> GameSignals {
        GameSignals(taskID: id, phase: p, elapsed: e, progress: progress, counted: progress == 100 ? 1 : 0, needed: 1, falls: falls, recordingFolder: "/r/\(id ?? "-")", tally: tally, fell: false, opacity: opacity)
    }
    // a failed chore's points are below any passed one's, and carry no bonus
    let failed = ChoreResult(task: "a", title: "A", outcome: .timeUp, seconds: 60, limit: 60, progress: 99, counted: 0, needed: 1, falls: 0, tally: ChoreTally(), recording: nil)
    let passed = ChoreResult(task: "a", title: "A", outcome: .done, seconds: 59.9, limit: 60, progress: 100, counted: 1, needed: 1, falls: 2, tally: ChoreTally(drops: 3, gripOverSeconds: 5, peakGripN: 80, assistSeconds: 9, pickups: 1), recording: nil)
    expect(failed.points < passed.points && GameScore.points(failed).lines.count == 1, "99% but not passed: \(failed.points) points, no bonus; a sloppy pass: \(passed.points)")
    expect(GameScore.stars([failed, failed, failed], of: 3) == 0, "nothing done: no stars")

    // a run: briefing, waits for the world to be back before starting, a pass, a game time limit, a chore that never starts
    var run = ShiftRun(shift: shift, now: 0, runID: "test")
    var (cmds, events) = run.step(sig(nil, .running, 0, opacity: 0.4), now: 7)
    expect(cmds.isEmpty, "the first chore waits while the safety has the world faded")
    (cmds, events) = run.step(sig(nil, .running, 0), now: 7.1)
    expect(cmds == [.startTask("a")], "then asks for chore a")
    (cmds, events) = run.step(sig("a", .running, 0.1), now: 7.5)
    expect(events == [.choreStarted(index: 0)], "a starts")
    (cmds, events) = run.step(sig("a", .running, 20, progress: 100), now: 27)
    expect(events.isEmpty && run.results.isEmpty, "a check that's true but not yet held a second isn't done")
    (cmds, events) = run.step(sig("a", .succeeded, 21, progress: 100), now: 28)
    expect(events == [.choreDone(index: 0)] && run.results[0].done, "a's attempt succeeded: done")
    (cmds, events) = run.step(sig("a", .succeeded, 21, progress: 100), now: 32.1)
    expect(cmds == [.startTask("b")], "b next")
    (cmds, events) = run.step(sig("b", .running, 0), now: 32.5)
    (cmds, events) = run.step(sig("b", .running, 31), now: 63)
    expect(events == [.lastSeconds], "ten seconds left on b")
    (cmds, events) = run.step(sig("b", .running, 40.02), now: 72)
    expect(cmds == [.stopTask], "the game's 40 s limit stops b (its task allows longer)")
    (cmds, events) = run.step(sig("b", .abandoned, 40.02, progress: 60), now: 72.3)
    expect(run.results.count == 2 && run.results[1].outcome == .timeUp && !run.results[1].done, "b: out of time, not done, \(run.results[1].points) points")
    (cmds, events) = run.step(sig("b", .abandoned, 40), now: 76.4)
    expect(cmds == [.startTask("c")], "c next")
    (cmds, events) = run.step(sig("b", .abandoned, 40), now: 97)
    expect(run.results.count == 3 && run.results[2].outcome == .stopped && run.results[2].points == 0, "c never started: stopped, 0 points")
    (cmds, events) = run.step(sig("b", .abandoned, 40), now: 101.1)
    guard case .shiftOver(let rec)? = events.last else { failures.append("no shift over"); return }
    expect(rec.stars == 0 && rec.total == run.total, "1 of 3: no stars, total \(rec.total)")

    // progression: tutorial opens the first apartment; a star opens the next; two stars open the next level
    var p = GameProgress()
    let order = ["w1", "w2"]
    expect(!p.unlocked(world: "w1", level: .standard, order: order), "nothing before the tutorial")
    p.tutorialDone = true
    expect(p.unlocked(world: "w1", level: .standard, order: order) && !p.unlocked(world: "w2", level: .standard, order: order), "the tutorial opens the first apartment only")
    var one = rec
    one.stars = 1
    p.add(one)
    expect(p.unlocked(world: "w2", level: .standard, order: order) && !p.unlocked(world: "w1", level: .tight, order: order), "a star opens the next apartment, not the next level")
    one.stars = 2; one.total += 1
    p.add(one)
    expect(p.unlocked(world: "w1", level: .tight, order: order), "two stars open Against the clock")
    var custom = rec
    custom.shift.custom = true
    custom.stars = 3
    var q = GameProgress(); q.tutorialDone = true
    q.add(custom)
    expect(!q.unlocked(world: "w2", level: .standard, order: order), "a hand-picked shift unlocks nothing")

    // the play order is per robot: an apartment where it reaches under 3 chores (a3_301's laundry, 2026-11) or that isn't built for it is skipped,
    // so the tutorial never opens a dead end, and one robot's gap doesn't lock the next apartment for it
    func flat(_ id: String, rooms: Int, tasks: Int) -> WorldInfo {
        let t = (0..<tasks).map { #"{"id":"t\#($0)","title":"T\#($0)","room":"r","needs":[],"seconds":60,"success":{"type":"moved_to","bodies":["b"],"region":{"center":[0,0,0],"half":[1,1,1]}}}"# }
        let room = #"{"id":"r","label":"R","kind":"room","polygon":[]}"#
        let json = #"{"format":1,"id":"\#(id)","name":"\#(id)","kind":"floorplan","floors":[],"rooms":[\#(Array(repeating: room, count: rooms).joined(separator: ","))],"spawns":[],"movables":[],"tasks":[\#(t.joined(separator: ","))]}"#
        return try! JSONDecoder().decode(WorldInfo.self, from: Data(json.utf8))
    }
    let flats = [flat("small", rooms: 6, tasks: 3), flat("mid", rooms: 8, tasks: 4), flat("big", rooms: 10, tasks: 4), flat("two", rooms: 5, tasks: 2)]
    let reachJSON: [String: [String: [String: String]]] = ["small": ["t2": ["g1": "it can't reach where it goes", "h1": "it can't reach the laundry"]],
                                                             "big": ["t0": ["h1": "too high"], "t1": ["h1": "too high"]]]
    let builtFor: [String: Set<String>] = ["g1": ["small", "mid", "big", "two"], "h1": ["small", "mid", "big", "two"], "t1": ["small", "big", "two"]]
    func playOrder(_ robot: String) -> [String] {
        ShiftPlanner.playOrder(flats, robot: robot, reach: { reachJSON[$0] ?? [:] }, built: { builtFor[robot]?.contains($0) ?? false }).map(\.id)
    }
    expect(ShiftPlanner.apartments(flats).map(\.id) == ["small", "mid", "big"], "every apartment is still listed: \(ShiftPlanner.apartments(flats).map(\.id))")
    expect(playOrder("g1") == ["mid", "big"], "G1 skips small (2 of 3 reachable): \(playOrder("g1"))")
    expect(playOrder("h1") == ["mid"], "H1 skips small and big: \(playOrder("h1"))")
    expect(playOrder("t1") == ["small", "big"], "T1 reaches all of small, and mid isn't built for it: \(playOrder("t1"))")
    for robot in ["g1", "h1", "t1"] {
        let o = playOrder(robot)
        let first = flats.first { $0.id == o.first }
        expect(first.flatMap { ShiftPlanner.shift(world: $0, robot: robot, level: .standard, reach: reachJSON[$0.id] ?? [:]) }?.chores.count == 3,
               "\(robot): the first apartment open after the tutorial has a 3-chore shift it can reach")
    }
    var g = GameProgress(); g.tutorialDone = true
    let gOrder = playOrder("g1")
    expect(g.unlocked(world: "mid", level: .standard, order: gOrder) && !g.unlocked(world: "big", level: .standard, order: gOrder), "G1: the tutorial opens mid, not big")
    var mid = rec
    mid.shift.world = "mid"; mid.shift.robot = "g1"; mid.stars = 1
    g.add(mid)
    expect(g.unlocked(world: "big", level: .standard, order: gOrder), "G1: a star in mid opens big, past the apartment it couldn't play")
    expect(GameDirector.tutorialWorld(flats, reach: { reachJSON[$0] ?? [:] }, built: { builtFor["g1"]!.contains($0) }) == "mid", "the tutorial is in the G1's first playable apartment")

    // the tutorial: each step on what was seen; Show My Room waits for the player and needs the room really shown and then the world back
    var t = Tutorial(now: 0)
    func ts(_ hand: Bool = false, _ pinch: Bool = false, _ m: Double = 0, _ op: Float = 1, _ room: Bool = false) -> Tutorial.Signals {
        Tutorial.Signals(handSeen: hand, pinched: pinch, travelled: m, opacity: op, wantsRoom: room)
    }
    var passedSteps: [Tutorial.Step] = []
    var now = 0.0
    func feed(_ s: Tutorial.Signals, _ secs: Double) { for _ in 0..<Int(secs / 0.1) { now += 0.1; if let x = t.update(s, now: now, dt: 0.1) { passedSteps.append(x) } } }
    feed(ts(true), 2)
    expect(passedSteps.isEmpty, "a hand seen at once still waits for its line to be said (\(Tutorial.minSeconds) s)")
    feed(ts(true), 2.5)
    feed(ts(true, true), 4.5)
    feed(ts(false, false, 0.5), 2)
    feed(ts(false, false, 1.6), 3)
    expect(passedSteps == [.reach, .pinch, .walk], "reach, pinch, walk passed on what was seen: \(passedSteps)")
    feed(ts(), 30)
    expect(t.step == .showRoom, "Show My Room isn't skipped by the clock")
    feed(ts(false, false, 0, 1, true), 0.5)
    expect(t.step == .showRoom, "pressing it isn't enough while the world's still showing")
    feed(ts(false, false, 0, 0.1, true), 1)
    feed(ts(false, false, 0, 1, false), 0.5)
    expect(t.done, "room shown, then the world back: done")
    // at a keyboard (the Mac app): three steps, no Show My Room to wait for, its own words, and still a line's time per step
    t = Tutorial(now: 0, desktop: true)
    now = 0; passedSteps = []
    expect(t.steps == [.reach, .pinch, .walk] && t.number(.walk) == 3, "desktop: reach, pinch, walk, 3 of 3")
    expect(t.line(.pinch).contains("Click"), "desktop: the pinch step says click: \(t.line(.pinch))")
    feed(ts(true), 4.5)
    feed(ts(true, true), 4.5)
    feed(ts(false, false, 0.5), 2)
    feed(ts(false, false, 1.6), 3)
    expect(passedSteps == [.reach, .pinch, .walk] && t.done, "desktop: done after walking, nothing waits on a room: \(passedSteps)")
    if failures.isEmpty { print("game logic: all ok") } else { die("game logic: \(failures.count) failed") }
}
