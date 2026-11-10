import QuartzCore
import RealityKit
import SplatWorldCore
import SwiftUI

/// Robot World: pick a world, pick a robot, pick a task, walk around and work. Everything runs on the headset, no Mac and no network. Simulation only: nothing here talks to a robot.
@main
struct RobotWorldApp: App {
    @State private var model = AppModel()

    var body: some SwiftUI.Scene {
        WindowGroup {
            MenuView().environment(model)
        }
        .defaultSize(width: 760, height: 620)

        // Mixed, and nothing else: only here can the app give way to the real room whenever the safety says so. A world that hides the room does it by being opaque in front of it.
        // Mixed, and in a world the crown's portal too: RoomSession picks one each frame (ImmersionChooser), mixed whenever the safety wants the room.
        ImmersiveSpace(id: "room") {
            RoomSpace().environment(model)
        }
        .immersionStyle(selection: Bindable(model).immersionStyle, in: .mixed, model.progressiveStyle)

        // A world drawn as a splat: RealityKit can't draw one, so this space is a CompositorLayer and the panel stays in the window. Mixed too, for the same reason.
        ImmersiveSpace(id: "splat", for: String.self) { _ in
            SplatSpace.content(making: { SplatHost.shared.space })
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

struct RoomSpace: View {
    @Environment(AppModel.self) private var model
    @State private var session = RoomSession()

    var body: some View {
        RealityView { content, attachments in
            content.add(session.stage.root)
            content.add(session.room.root)
            content.add(session.floorTarget)
            content.add(session.marker)
            content.add(session.escapeShell)
            let panelRoot = Entity()
            panelRoot.position = SIMD3(-0.4, 1.1, -0.55)      // until the head is known: off to the left, low. Without surroundings permission it stays here
            content.add(panelRoot)
            if let panel = attachments.entity(for: "panel") { panelRoot.addChild(panel); session.panelView = panel }
            panelRoot.addChild(session.grabBar)
            session.panel = panelRoot
            // the pill that brings a lost panel back, and holds Show my room meanwhile: in their view, low
            let pillRoot = Entity()
            pillRoot.isEnabled = false
            content.add(pillRoot)
            if let pill = attachments.entity(for: "pill") { pillRoot.addChild(pill) }
            session.pill = pillRoot
            session.subscription = content.subscribe(to: SceneEvents.Update.self) { [session] _ in session.frame(model: model) }
        } update: { _, _ in
            session.floorTarget.isEnabled = !model.inWorld && model.walk == .send
            session.room.root.isEnabled = !model.inWorld && model.roomHidesIt
        } attachments: {
            Attachment(id: "panel") { SpacePanel().environment(model) }
            Attachment(id: "pill") { MenuPill().environment(model) }
        }
        // A pinch held for a second, on anything (the house, the panel's surroundings, or the shell that's always round the person): Show my room. A safety
        // escape for when the panel can't be found, as G1 House's tour has it, here in every view, house on or off, crown or not.
        .simultaneousGesture(
            LongPressGesture(minimumDuration: 1).targetedToAnyEntity().onEnded { _ in session.holdPinch(model: model) }
        )
        // the grab bar under the panel: pinch and drag it, as a window's
        .simultaneousGesture(
            DragGesture(minimumDistance: 0).targetedToEntity(session.grabBar).onChanged { v in
                session.drag(to: v.convert(v.location3D, from: .local, to: .scene))
            }.onEnded { _ in session.endDrag() }
        )
        .gesture(
            SpatialTapGesture().targetedToAnyEntity().onEnded { tap in
                session.tapped(tap.entity, at: tap.convert(tap.location3D, from: .local, to: .scene), model: model)
            }
        )
        .upperLimbVisibility(.visible)
        // Not in the RealityView's own make: nothing it holds shows until that returns, and the panel has to say what's happening while a world loads, or that it didn't.
        .task {
            let started = CACurrentMediaTime()
            DiagLog.shared.say("loading \(model.worldID) with \(model.robotID)")
            do {
                try await session.open(model: model)
                DiagLog.shared.say(String(format: "loaded in %.1f s, built %@", CACurrentMediaTime() - started, session.stage.built == nil ? "no" : "yes"))
            } catch {
                DiagLog.shared.say("load failed after \(CACurrentMediaTime() - started) s: \(error)")
                model.problem = "This world didn't load: \(error.localizedDescription)"
                model.loading = false
            }
        }
        .task {
            if model.inWorld {
                await session.sensors.run()
            } else {
                let room = session.room
                model.tracking.onMesh = { update in await room.apply(update) }
                await model.tracking.run()
            }
        }
        .task {
            while !Task.isCancelled {
                model.refreshStatus()
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
        .onImmersionChange { _, new in
            if let a = new.amount { model.crownAmount = a }
        }
        .onAppear {
            model.spaceOpen = true
            model.immersionStyle = .mixed       // starts as the room, as the safety does
        }
        .onDisappear {
            model.keepCrownAmount()
            model.immersionStyle = .mixed
            model.spaceOpen = false
            session.close()
            model.endLoop()
        }
    }
}

/// One open space, on the main thread each display frame: copy the latest poses, place the world, ask the safety how much of it may hide the room, move the panel. Nothing that can stall.
@MainActor
final class RoomSession {
    let stage = WorldStage()
    let room = RoomMesh()
    let sensors = RoomSensors(hands: true)
    var panel: Entity?
    var panelView: Entity?
    var pill: Entity?
    private var panelPlaced = false
    private var panelWatch = PanelWatch()
    private var dragStart: (panel: SIMD3<Float>, grab: SIMD3<Float>)?
    private var lastHead: SIMD3<Float>?, lastForward: SIMD3<Float>?
    private var lastTaskID: String?
    /// A window's bar: pinch it and drag.
    let grabBar: ModelEntity = {
        var material = UnlitMaterial(color: PlatformColor(white: 0.95, alpha: 0.85))
        material.blending = .transparent(opacity: 0.85)
        let e = ModelEntity(mesh: .generateBox(width: 0.13, height: 0.012, depth: 0.006, cornerRadius: 0.006), materials: [material])
        e.name = "grab"
        e.components.set(CollisionComponent(shapes: [.generateBox(size: [0.2, 0.05, 0.04])]))
        e.components.set(InputTargetComponent(allowedInputTypes: .all))
        e.components.set(HoverEffectComponent())
        return e
    }()

    func drag(to hand: SIMD3<Float>) {
        guard let panel else { return }
        if dragStart == nil { dragStart = (panel.position, hand) }
        guard let start = dragStart else { return }
        panel.position = PanelPlace.dragged(start: start.panel, grab: start.grab, hand: hand)
        if let head = lastHead { panel.orientation = PanelPlace.facing(from: panel.position, to: head) }
        panelPlaced = true
    }

    func endDrag() { dragStart = nil }

    /// Back where a new panel goes: the pill's Menu.
    func recallPanel() {
        guard let panel, let head = lastHead, let forward = lastForward else { return }
        panel.position = PanelPlace.spot(head: head, forward: forward)
        panel.orientation = PanelPlace.facing(from: panel.position, to: head)
        panelPlaced = true
        panelWatch = PanelWatch()
        pill?.isEnabled = false
    }
    var subscription: EventSubscription?
    private var loop: SimLoop?
    private var gate = WorldGate()
    private var pendingJump: (x: Double, y: Double, yaw: Double, floor: Double)?
    private var rejoin = Rejoin()
    private var pendingRejoin = false
    private var upperNoted = false
    private var appliedFloor: Float = 0
    private var floorY: Float = 0
    private var opacitySet: Float = -1
    private var markerUntil = 0.0
    private var lastFrame = CACurrentMediaTime()
    private var inWorld = false
    private var pendingTask: String?
    private var splatting = false
    private var shownTask: String?
    private var lastSafetyRow = 0.0
    private var chooser = ImmersionChooser()
    /// This frame function's own time on the main thread, per second: one of the things that halves the frame rate if it grows.
    private var frameCPU = (sum: 0.0, n: 0, max: 0.0)
    private var sim: WorldSim?

    /// The real floor as something to look at and pinch, invisible, for Tap to send in Your Room. A world has its own (HouseBuilder's targets).
    let floorTarget: Entity = {
        let e = Entity()
        e.components.set(CollisionComponent(shapes: [.generateBox(size: [40, 0.01, 40])]))
        e.components.set(InputTargetComponent(allowedInputTypes: .indirect))
        e.isEnabled = false
        return e
    }()
    /// A ring where it was sent.
    let marker: ModelEntity = {
        var material = UnlitMaterial(color: PlatformColor(red: 0.85, green: 0.47, blue: 0.29, alpha: 0.9))
        material.blending = .transparent(opacity: 0.9)
        let e = ModelEntity(mesh: .generateCylinder(height: 0.004, radius: 0.12), materials: [material])
        e.isEnabled = false
        return e
    }()

    func open(model: AppModel, splat: Bool = false) async throws {
        RoomJump.shared.session = self
        splatting = splat
        guard let library = model.library else { throw NSError(domain: "RobotWorld", code: 1, userInfo: [NSLocalizedDescriptionKey: "G1Assets is missing"]) }
        model.loading = true
        inWorld = model.inWorld
        let world = model.currentWorld
        let worldID = model.worldID, robotID = model.physicsRobot
        let tour = model.tour
        if tour {
            model.copyArms = false; model.walk = .stay; model.viewChoice = .behind; model.touch = false
        }
        let sim = try await Task.detached(priority: .userInitiated) { () -> WorldSim in
            guard let url = library.model(robot: robotID, world: worldID) else {
                throw NSError(domain: "RobotWorld", code: 2, userInfo: [NSLocalizedDescriptionKey: "\(robotID) hasn't been built for this world"])
            }
            let clear = worldID == AssetLibrary.yourRoomID ? nil : try? Clearance(data: Data(contentsOf: library.worldFolder(worldID).appendingPathComponent("physics/clearance.bin")))
            let s = try WorldSim(model: url, robotFolder: library.robotFolder(robotID), world: world, clearance: clear)
            s.setFootFriction(1.2)
            s.armAccelLimit = WorldSim.gentleArmAccel
            if tour { s.ahead = 0 }
            return s
        }.value
        if splat, let file = model.splatFile {
            // Every body of the robot's render.json that this world's model has, by name, as WorldStage does it for RealityKit.
            let folder = library.robotFolder(robotID)
            struct Names: Decodable { let bodies: [String] }
            let names = try JSONDecoder().decode(Names.self, from: Data(contentsOf: folder.appendingPathComponent("render.json"))).bodies
            var index = [String: Int]()
            for n in names {
                let i = Int(mj_name2id(sim.m, Int32(mjOBJ_BODY.rawValue), n))
                if i >= 0 { index[n] = i }
            }
            SplatHost.shared.prepare(splat: file, robot: SplatSpace.Robot(folder: folder, bodyIndex: index))
        } else {
            try await stage.load(library: library, world: worldID, robot: robotID, sim: sim)
            stage.showRobot(!model.tour)
            stage.showHouse(model.houseOn)
            attachGame(model: model, sim: sim, world: world)
        }
        let loop = model.makeLoop(sim: sim, sensors: inWorld ? sensors : nil)
        self.loop = loop
        self.sim = sim
        loop.start()
        if let g = model.pendingGame, !splat {
            model.pendingGame = nil
            pendingTask = nil
            model.game.begin(g, now: CACurrentMediaTime())
        }
        // Not yet: while the world's hidden, looking round the room, a clock would be running on something they can't see.
        if !model.game.active { pendingTask = splat ? nil : model.currentTask?.id }      // a splat draws no movables, so no tasks
        model.loading = false
    }

    private var switching = false

    /// Another robot, or none, without leaving the space: the house stays, the new robot stands where the old one stood, and the world moves only under a fade.
    func switchRobot(to robotID: String, model: AppModel) async {
        guard let library = model.library, let old = sim, !switching, !splatting, robotID != model.robotID else { return }
        switching = true
        defer { switching = false }
        let worldID = model.worldID, world = model.currentWorld
        let physics = robotID == AppModel.noRobot ? "g1" : robotID
        let b = old.basePosition(), yaw = old.robot.yaw(old.d)
        let floor = world?.floors.map(\.z).filter { $0 <= b.z - 0.3 }.max() ?? 0
        model.loading = true
        defer { model.loading = false }
        model.endLoop()
        loop = nil
        do {
            let fresh = try await Task.detached(priority: .userInitiated) { () -> WorldSim in
                guard let url = library.model(robot: physics, world: worldID) else {
                    throw NSError(domain: "RobotWorld", code: 2, userInfo: [NSLocalizedDescriptionKey: "\(physics) hasn't been built for this world"])
                }
                let clear = worldID == AssetLibrary.yourRoomID ? nil : try? Clearance(data: Data(contentsOf: library.worldFolder(worldID).appendingPathComponent("physics/clearance.bin")))
                let s = try WorldSim(model: url, robotFolder: library.robotFolder(physics), world: world, clearance: clear)
                s.setFootFriction(1.2)
                s.armAccelLimit = WorldSim.gentleArmAccel
                s.stand(x: b.x, y: b.y, yaw: yaw, floor: floor)
                s.settle(seconds: 0.5)
                if physics != robotID { s.ahead = 0 }      // no robot: the person stands where it does
                return s
            }.value
            try await stage.swapRobot(library: library, world: worldID, robot: physics, sim: fresh)
            model.robotID = robotID
            if model.tour { model.copyArms = false; model.walk = .stay; model.viewChoice = .behind; model.touch = false }
            stage.showRobot(!model.tour)
            attachGame(model: model, sim: fresh, world: world)
            let loop = model.makeLoop(sim: fresh, sensors: inWorld ? sensors : nil)
            self.loop = loop
            sim = fresh
            gate.newSource()
            shownTask = nil
            opacitySet = -1
            loop.start()
            DiagLog.shared.say("switched to \(robotID)")
        } catch {
            model.problem = "Couldn't switch: \(error.localizedDescription)"
            let loop = model.makeLoop(sim: old, sensors: inWorld ? sensors : nil)
            self.loop = loop
            loop.start()
        }
    }

    private func attachGame(model: AppModel, sim: WorldSim, world: WorldInfo?) {
        model.game.attach(world: stage.view.root, info: world) { n in
            let i = Int(mj_name2id(sim.m, Int32(mjOBJ_BODY.rawValue), n))
            return i >= 0 ? i : nil
        }
    }

    func setHouse(_ on: Bool, model: AppModel) {
        model.houseOn = on
        stage.showHouse(on)
        if !on, model.viewChoice == .inside { model.viewChoice = .behind }      // the world above the real floor makes no sense without it
        opacitySet = -1
    }

    func close() {
        subscription?.cancel()
        subscription = nil
        loop = nil
    }

    /// Something to look at and pinch wherever they look, house or no house: six invisible walls 2.5 m round the head, kept there. Taps on it do nothing;
    /// a held pinch on it shows the room. Anything nearer (the house's floor, the panel) is hit first.
    let escapeShell: Entity = {
        let e = Entity()
        e.name = "shell"
        let r: Float = 2.5, t: Float = 0.05
        var shapes: [ShapeResource] = []
        for axis in 0..<3 {
            for sign: Float in [-1, 1] {
                var size = SIMD3<Float>(repeating: 2 * r), at = SIMD3<Float>(repeating: 0)
                size[axis] = t
                at[axis] = sign * r
                shapes.append(ShapeResource.generateBox(size: size).offsetBy(translation: at))
            }
        }
        e.components.set(CollisionComponent(shapes: shapes))
        e.components.set(InputTargetComponent(allowedInputTypes: .indirect))
        return e
    }()
    private var lastHoldPinch = -100.0
    private var heldPinchSince: Double?

    /// The held pinch: the room, at once. The tap that ends it is ignored for 2 s, as G1 House does, or it would also jump or send the robot.
    func holdPinch(model: AppModel) {
        lastHoldPinch = CACurrentMediaTime()
        guard model.inWorld, !model.wantsRoom else { return }
        model.wantsRoom = true
        DiagLog.shared.say("a held pinch: Show my room")
    }

    func tapped(_ entity: Entity, at p: SIMD3<Float>, model: AppModel) {
        if CACurrentMediaTime() - lastHoldPinch < 2 { return }
        if entity === floorTarget {
            showMarker(at: p)
            model.send { $0.sendTo = V3(Double(p.x), Double(p.y), Double(p.z)) }
            return
        }
        guard inWorld, ["floor", "tread", "blocker"].contains(entity.name), let plan = stage.plan, let frame = loop?.currentFrame.frame else {
            if entity.name == "wall" { model.note = "That's a wall. Look at the floor and pinch." }
            return
        }
        let target = frame.fromARKit(V3(Double(p.x), Double(p.y), Double(p.z)))
        if model.walk == .send {
            showMarker(at: p)
            model.send { $0.sendTo = V3(Double(p.x), Double(p.y), Double(p.z)) }
            return
        }
        let head = sensors.headNow().map { h in frame.fromARKit(V3(h[0], h[1], h[2])) } ?? target
        switch plan.decide(from: SIMD2(Float(head.x), Float(head.y)), target: SIMD2(Float(target.x), Float(target.y))) {
        case .go(let spot, let height):
            jump(x: Double(spot.x), y: Double(spot.y), yaw: nil, floor: Double(height))
            model.note = nil
        case .refused(let why):
            switch why {
            case .outside: model.note = "That's outside."
            case .throughWall: model.note = "There's a wall in the way."
            case .wall: model.note = "That's a wall."
            case .furniture: model.note = "No room to stand there."
            }
        }
    }

    /// Through a short fade into the real room, and the robot with them.
    func jump(x: Double, y: Double, yaw: Double?, floor: Double = 0) {
        pendingJump = (x, y, yaw ?? .nan, floor)
        gate.beginFade(now: CACurrentMediaTime())
    }

    private func showMarker(at p: SIMD3<Float>) {
        marker.position = SIMD3(p.x, p.y + 0.005, p.z)
        marker.isEnabled = true
        markerUntil = CACurrentMediaTime() + 5
    }

    /// Once a second: why the world is or isn't showing. Goes in timing.jsonl, and onto the panel while the look around is what it's waiting for.
    private func logSafety(sample: RoomSensors.Sample, out: SafetyOutput, multiplier: Float, model: AppModel) {
        let area = sample.grid.seenArea, directions = gate.roomGuard.safety.directionsSeen, config = gate.roomGuard.safety.config
        switch out.reason {
        case .scanning:
            model.safetyDetail = String(format: "Seen %.1f of %.0f m², looked %d of %d ways (or %.0f m² on its own)", area, config.scanArea, directions, config.scanDirections, config.scanEnoughArea)
        case .nearSomething:
            // A hotel room leaves little floor with 0.7 m clear all round: say what, where, and what they can do, rather than nothing.
            let what = gate.roomGuard.nearestWords(sample.reading).map { "Nearest: \($0)." } ?? ""
            model.safetyDetail = String(format: "%@ The world shows where nothing real is within %.1f m of you, from %.0f cm above the floor to above your head. Step somewhere more open, or switch off Fade near real objects and watch your step.", what, config.fadeStart, BodyBand.aboveFloor * 100)
        default:
            model.safetyDetail = ""
        }
        var row: [String: Any] = ["kind": "safety", "at": Date().timeIntervalSince1970, "opacity": out.opacity * multiplier, "guard_opacity": out.opacity, "fade": multiplier, "reason": "\(out.reason)",
                                  "scanned": gate.roomGuard.scanned, "seen_m2": area, "directions": directions, "floor_y": gate.roomGuard.floorY, "head": sample.head != nil, "tracked": sample.tracked, "running": sample.running,
                                  "denied": sample.denied, "failed": sample.failed, "failure": sample.failure ?? "", "providers": sensors.providerStates, "frame": loop?.currentFrame.frame != nil, "splat": splatting,
                                  "frame_cpu_ms": frameCPU.n > 0 ? frameCPU.sum / Double(frameCPU.n) : 0, "frame_cpu_max_ms": frameCPU.max, "frame_hz": FrameRate.shared.hz,
                                  "style": chooser.progressive ? "progressive" : "mixed", "crown": model.crown, "small_room": model.smallRoom, "fade_start": config.fadeStart, "amount": model.crownAmount ?? -1, "house": model.houseOn, "robot": model.robotID]
        if splatting {
            let (s, fps) = SplatHost.shared.stats
            row.merge(["splat_loaded": s.loaded, "splat_failure": s.failure ?? "", "splat_drawn": s.framesDrawn, "splat_room_only": s.framesRoomOnly, "splat_no_head": s.framesNoHead, "splat_count": s.splats,
                       "splat_sort_s": s.lastSortSeconds, "splat_opacity": s.lastOpacity, "splat_fps": fps, "splat_since_drawn": SplatHost.shared.sinceDrawn(now: ProcessInfo.processInfo.systemUptime) ?? -1]) { _, new in new }
        }
        model.logRow(row)
        frameCPU = (0, 0, 0)
    }

    func frame(model: AppModel) {
        let cpuStart = CACurrentMediaTime()
        defer {
            let ms = (CACurrentMediaTime() - cpuStart) * 1000
            frameCPU.sum += ms; frameCPU.n += 1; frameCPU.max = max(frameCPU.max, ms)
        }
        FrameRate.shared.frame()
        let now = CACurrentMediaTime()
        let dt = Float(min(now - lastFrame, 0.1))
        lastFrame = now
        guard let loop else { return }
        stage.view.update(from: loop)
        if !splatting, let sim {
            let running = model.stats.taskPhase == .running ? model.stats.taskID : nil
            if running != shownTask {
                shownTask = running
                stage.showTask(running.flatMap { id in model.currentWorld?.tasks.first { $0.id == id } }, sim: sim)
            }
            stage.view.showTaskDots(model.stats.holding.allSatisfy { $0 == nil })
        }
        if marker.isEnabled, now > markerUntil { marker.isEnabled = false }
        var head: SIMD3<Float>?, forward: SIMD3<Float>?
        var opacity: Float = 1
        if inWorld {
            let sample = sensors.sample(now: now)
            head = sample.head
            forward = sample.forward
            let reading = sample.reading
            gate.setNearFade(model.smallRoom && model.crown && !splatting ? AppModel.smallRoomFade : nil)
            let fade = gate.step(reading, wantsRoom: model.wantsRoom, watchRoom: model.fadeNearRealObjects, now: now)
            let out = fade.out
            floorY = gate.roomGuard.floorY
            model.safetyReason = out.reason
            if now - lastSafetyRow >= 1 {
                lastSafetyRow = now
                logSafety(sample: sample, out: out, multiplier: fade.multiplier, model: model)
            }
            if fade.moveNow, let j = pendingJump {
                pendingJump = nil
                loop.controls.change { $0.jump = (j.x, j.y, j.yaw, j.floor) }
            }
            // Be the robot: back with it, through a fade, when it's arrived somewhere by itself or they've walked where it can't follow
            if !splatting, pendingJump == nil, !pendingRejoin,
               rejoin.step(inside: model.viewChoice == .inside && model.walk == .follow, distance: model.stats.distanceToPerson, goingAlone: model.stats.goingAlone, arrived: model.stats.arrived, now: now) {
                pendingRejoin = true
                gate.beginFade(now: now)
                DiagLog.shared.say(String(format: "rejoin: %.2f m from it, alone %@", model.stats.distanceToPerson, model.stats.goingAlone ? "yes" : "no"))
            }
            if fade.moveNow, pendingRejoin {
                pendingRejoin = false
                loop.controls.change { $0.reanchor = true }
            }
            // The house off, nothing of the world hides the room: the robot shows as in Your Room. The safety still runs, so turning it back on starts from where it is.
            // Small room: the house only ever inside the crown's small portal. Mixed (the room everywhere) shows none of it, so the shorter fade never covers a whole room.
            let small = model.smallRoom && model.crown && !splatting
            opacity = !model.houseOn ? 1 : small && !chooser.progressive ? 0 : fade.opacity
            model.opacity = opacity
            let wanted = model.crown && model.houseOn && !model.wantsRoom && !splatting
            let why = !model.crown ? "crown off" : !model.houseOn ? "house off" : model.wantsRoom ? "show my room" : "\(out.reason)"
            if let reason = chooser.step(guardOpacity: out.opacity, wanted: wanted, why: why, now: now) {
                model.immersionStyle = chooser.progressive ? model.progressiveStyle : .mixed
                model.logRow(["kind": "style", "at": Date().timeIntervalSince1970, "style": chooser.progressive ? "progressive" : "mixed", "reason": reason, "amount": model.crownAmount ?? -1])
                DiagLog.shared.say("style \(chooser.progressive ? "progressive" : "mixed"): \(reason)")
            }
            if let task = pendingTask, opacity > 0.9 {
                pendingTask = nil
                loop.controls.change { $0.startTask = task }
            }
        } else if let h = model.tracking.headNow() {
            head = SIMD3(Float(h[0]), Float(h[1]), Float(h[2]))
            let q = simd_quatf(ix: Float(h[3]), iy: Float(h[4]), iz: Float(h[5]), r: Float(h[6]))
            forward = q.act(SIMD3<Float>(0, 0, -1))
            floorY = model.tracking.floorY ?? 0
        }
        let (roomFrame, version) = loop.currentFrame
        // Inside, the person's shoulders are on its shoulders and the world's height follows from that. Behind, its floor is theirs.
        let floorOffset: Float = model.viewChoice == .behind ? floorY : 0
        // In a world the room's frame only changes under a fade, whatever changed it: a Reset, a task, a fall, the view. The robot's already there; the world waits until it's dark.
        let mayMove = !inWorld || gate.mayApply(version: version, now: now)
        // the real floor's estimate moves by a little as the headset sees more: only a change over 2 cm moves the world (G1 House's refloor), the rest would be a world creeping in view
        if mayMove, let roomFrame, version != gate.appliedVersion || abs(floorOffset - appliedFloor) > 0.02 {
            gate.applied(version: version)
            appliedFloor = floorOffset
            stage.view.apply(frame: roomFrame, floorY: floorOffset)
            floorTarget.position = SIMD3(0, floorOffset, 0)
        }
        if splatting {
            // The root's transform, RealityKit or not. No frame yet: nothing of the world.
            SplatHost.shared.set(poses: stage.view.poses, placement: stage.view.root.transformMatrix(relativeTo: nil))
            SplatHost.shared.fresh.set(roomFrame == nil ? 0 : opacity)
        }
        if inWorld {
            let off = opacity <= 0.001 || roomFrame == nil
            if stage.root.isEnabled == off { stage.root.isEnabled = !off }
            if !off, abs(opacity - opacitySet) > 0.002 || (opacity >= 1 && opacitySet < 1) {
                if let built = stage.built, stage.houseShown {
                    HouseBuilder.fade(built, entity: stage.root, opacity: opacity)      // the sky and meadow go first, or at half opacity they show through the walls
                } else {
                    stage.root.components.set(OpacityComponent(opacity: opacity))
                }
                // Fully shown, no OpacityComponent at all: one on the root, even at 1, can send everything under it down RealityKit's blended path
                if opacity >= 1 { stage.root.components.remove(OpacityComponent.self) }
                opacitySet = opacity
            }
            stage.built?.targets.isEnabled = stage.houseShown && !off && opacity > 0.25
        }
        if let head { escapeShell.position = head }
        // In the splat space there's no RealityView and no gesture: a held pinch is read from the hands themselves. Nothing there is picked up, so a pinch means nothing else.
        if splatting, inWorld {
            let pinched = sensors.handsNow().contains { h in
                guard h.tracked, let j = h.pose?.joints, j.count >= 7 * 10 else { return false }
                let thumb = V3(j[7 * 4], j[7 * 4 + 1], j[7 * 4 + 2]), index = V3(j[7 * 9], j[7 * 9 + 1], j[7 * 9 + 2])
                return simd_length(thumb - index) < 0.02
            }
            if pinched {
                if heldPinchSince == nil { heldPinchSince = now }
                if now - (heldPinchSince ?? now) >= 1 { heldPinchSince = .infinity; holdPinch(model: model) }
            } else {
                heldPinchSince = nil
            }
        }
        // Up the stairs there's no upper floor in a plan: say so, rather than let them wonder where it went (G1 House's DockPanel)
        if inWorld, let head, let plan = stage.plan, let f = roomFrame {
            let at = f.fromARKit(V3(Double(head.x), Double(head.y), Double(head.z)))
            let up = plan.floorHeight(at: SIMD2(Float(at.x), Float(at.y))) > 1.0
            if up != upperNoted {
                upperNoted = up
                model.note = up ? "There's no upper floor in this model: this is as high as it goes." : nil
            }
        }
        // The panel is a window in the room: put once, off to the side and low, then only where it's dragged. Lost (behind them, or far) for 3 s: the pill, in view.
        if let head, let forward, let panel {
            lastHead = head
            lastForward = forward
            if !panelPlaced {
                panelPlaced = true
                panel.position = PanelPlace.spot(head: head, forward: forward)
                panel.orientation = PanelPlace.facing(from: panel.position, to: head)
            }
            if let view = panelView {      // the bar just under the panel, whatever its height now
                let bounds = view.visualBounds(relativeTo: panel)
                if bounds.extents.y > 0 { grabBar.position = SIMD3(0, bounds.min.y - 0.025, 0) }
            }
            let lost = dragStart == nil && panelWatch.step(outOfView: PanelPlace.outOfView(panel: panel.position, head: head, forward: forward), now: now)
            if let pill {
                if pill.isEnabled != lost { pill.isEnabled = lost }
                if lost {
                    let f = PanelPlace.level(forward)
                    pill.position = head + f * 0.55 - SIMD3(0, 0.32, 0)
                    pill.orientation = PanelPlace.facing(from: pill.position, to: head)
                }
            }
        }
        if inWorld, !splatting, model.game.active || model.game.lastRecord != nil {
            let viewer = head.flatMap { h in roomFrame.map { f -> SIMD3<Float> in let p = f.fromARKit(V3(Double(h.x), Double(h.y), Double(h.z))); return SIMD3(Float(p.x), Float(p.y), Float(p.z)) } }
            for c in model.game.frame(GameSignals(stats: model.stats, tally: model.game.tally.snapshot.tally, opacity: opacity), poses: stage.view.poses, viewer: viewer,
                                      wantsRoom: model.wantsRoom, now: now, dt: dt, world: stage.view.root) {
                switch c {
                case .startTask(let id): loop.controls.change { $0.startTask = id }
                case .stopTask: loop.controls.change { $0.stopTask = true }
                }
            }
        }
        // a task folds the panel, as its clock starts
        if model.stats.taskID != lastTaskID {
            if model.stats.taskID != nil, model.panelOpen { model.panelOpen = false }
            lastTaskID = model.stats.taskID
        }
    }
}

/// So the panel can ask the session for a teleport: it has the fade.
@MainActor
final class RoomJump {
    static let shared = RoomJump()
    func switchRobot(_ id: String, model: AppModel) { Task { await session?.switchRobot(to: id, model: model) } }
    func setHouse(_ on: Bool, model: AppModel) { session?.setHouse(on, model: model) }
    func recallPanel() { session?.recallPanel() }
    weak var session: RoomSession?
    func go(_ s: WorldInfo.Spawn, in world: WorldInfo) {
        session?.jump(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { world.floors[$0].z } ?? 0)
    }
}
