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

enum WalkChoice: String, CaseIterable, Identifiable {
    case follow = "With me", stay = "Stay", send = "Tap to send"
    var id: String { rawValue }
    var mode: WalkMode {
        switch self {
        case .follow: return .follow
        case .stay: return .stay
        case .send: return .send
        }
    }
}

enum ViewChoice: String, CaseIterable, Identifiable {
    case inside = "Be the robot", behind = "Watch it"
    var id: String { rawValue }
    var view: PersonView { self == .inside ? .inside : .behind }
}

@MainActor @Observable
final class AppModel {
    let library: AssetLibrary?
    let worlds: [WorldInfo]
    let robots: [RobotDefinition]
    var worldID = AssetLibrary.yourRoomID
    var robotID = "g1"
    var taskID: String?

    var bench = "Timing the simulation…"
    var benchDone = false
    var spaceOpen = false
    var loading = false
    var copyArms = true { didSet { send { [copyArms] in $0.copyArms = copyArms } } }
    var walk = WalkChoice.follow { didSet { send { [mode = walk.mode] in $0.mode = mode } } }
    var viewChoice = ViewChoice.behind { didSet { send { [view = viewChoice.view] in $0.view = view } } }
    var facing = false { didSet { send { [facing] in $0.facing = facing } } }
    var touch = true { didSet { send { [touch] in $0.touch = touch } } }
    var assist = true { didSet { send { [assist] in $0.assist = assist } } }
    var roomHidesIt = true
    /// The world's house drawn, or not: off, the robot in the real room, in the world's physics.
    var houseOn = true
    /// game-feel's shifts and tutorial (G1Sim/Game): the game asks for chores, never moves the world or fades anything.
    let game = GameDirector()
    var pendingGame: GameStart?
    /// "Turn with the crown": in a world, the Digital Crown sets how much of it surrounds you. On by default; the room shows everywhere whenever the safety says.
    var crown = true
    var immersionStyle: any ImmersionStyle = .mixed
    /// The crown's amount as last read, kept for the next world: a style's initial amount is fixed when the space opens.
    var crownAmount: Double?
    /// "Small room" (off by default, the owner's call): the crown's portal kept under a third, the house shown only inside it, and the real-object fade from
    /// 45 cm (gone at 25) instead of 70 (40). A portal that small leaves most of the real room in view around it.
    var smallRoom = false { didSet { restyle() } }
    static let smallRoomFade: (start: Float, clear: Float) = (0.45, 0.25)
    static let smallRoomMax = 1.0 / 3
    private(set) var progressiveStyle = ProgressiveImmersionStyle(immersion: 0.15...1.0, initialAmount: 0.6)
    private func restyle() {
        let top = smallRoom ? Self.smallRoomMax : 1.0
        let amount = min(max(crownAmount ?? (smallRoom ? 0.25 : 0.6), 0.15), top)
        progressiveStyle = ProgressiveImmersionStyle(immersion: 0.15...top, initialAmount: amount)
        if immersionStyle is ProgressiveImmersionStyle { immersionStyle = progressiveStyle }      // in the portal now: the new range at once
    }
    func keepCrownAmount() { restyle() }
    static let noRobot = "none"
    var tour: Bool { robotID == Self.noRobot }
    /// A world with a splat.spz can draw it instead of its meshes.
    var useSplat = false        // off until a splat world has been seen to work on a headset: the first run drew nothing
    private(set) var splatSession: RoomSession?
    /// G1 House's rule: on at every launch, because guests will wear it. It can be switched off, and then the panel says so all the time. Tracking loss and the rest stay on either way.
    var fadeNearRealObjects = true
    var wantsRoom = false
    var paused = false
    var panelOpen = true
    var showNumbers = false
    var status = ""
    var headline = ""
    var problem: String?
    var note: String?
    var trackingNote = ""
    var safetyReason = RoomReason.none
    var safetyDetail = ""       // how far the look around has got, while that's what's holding the world back
    var opacity: Float = 1
    var stats = SimStats()

    let tracking = Tracking()
    private(set) var loop: SimLoop?
    private var timingLog: FileHandle?
    private let logLock = NSLock()

    init() {
        let root = Bundle.main.url(forResource: "G1Assets", withExtension: nil)
        library = root.map { AssetLibrary(root: $0) }
        worlds = library?.worlds ?? []
        robots = library?.robots ?? []
        if let first = worlds.first { worldID = first.id; viewChoice = .inside }
    }

    var currentWorld: WorldInfo? { worlds.first { $0.id == worldID } }
    var currentRobot: RobotDefinition? { robots.first { $0.id == robotID } }
    /// The robot whose physics run: the tour runs the G1's, unseen, standing still, so teleports and the frame work as they do with a robot.
    var physicsRobot: String { tour ? "g1" : robotID }
    var currentTask: WorldTask? { taskID.flatMap { id in currentWorld?.tasks.first { $0.id == id } } }
    var inWorld: Bool { worldID != AssetLibrary.yourRoomID }
    var splatFile: URL? {
        guard inWorld, let url = library?.worldFolder(worldID).appendingPathComponent("splat.spz"), FileManager.default.fileExists(atPath: url.path) else { return nil }
        return url
    }
    var drawsSplat: Bool { useSplat && splatFile != nil }
    /// What a splat world is doing, large, in the window: the only place that space can say anything.
    var splatLine: String {
        let (s, fps) = SplatHost.shared.stats
        if let failure = s.failure { return "The photographs failed: \(failure)" }
        if safetyReason != .none, opacity < 0.99 { return headline }
        if !s.loaded { return "Loading the photographs…" }
        if s.framesDrawn == 0 { return "Loaded, but nothing has been drawn yet" }
        return String(format: "Showing the photographs, %.0f frames a second", fps)
    }
    func built(_ robot: String, in world: String) -> Bool { library?.model(robot: robot == Self.noRobot ? "g1" : robot, world: world) != nil && !(robot == Self.noRobot && world == AssetLibrary.yourRoomID) }

    func send(_ change: (inout ControlState) -> Void) {
        loop?.controls.change(change)
    }

    func runBench() async {
        guard !benchDone else { return }
        guard let library else {
            bench = "G1Assets is missing from the app"
            return
        }
        let result = await Task.detached(priority: .userInitiated) { () -> String in
            do {
                let report = try Bench.run(library: library)
                if let json = try? JSONEncoder().encode(report) {
                    try? json.write(to: Self.documents.appendingPathComponent("bench.json"))
                }
                return report.text
            } catch {
                return "Failed: \(error.localizedDescription)"
            }
        }.value
        bench = result
        benchDone = true
    }

    nonisolated private static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    /// The simulation for one open space. Loaded off the main thread; its own thread starts when the stage has its meshes.
    func makeLoop(sim: WorldSim, sensors: RoomSensors?) -> SimLoop {
        let loop = SimLoop(mirror: sim)
        let tracking = self.tracking
        loop.worldID = worldID
        loop.robotID = physicsRobot
        loop.modelHash = library?.modelHash(robot: physicsRobot, world: worldID) ?? ""
        let library = self.library, world = worldID
        loop.taskJSON = { id in library?.rawTask(world: world, id: id) }
        loop.recordTo = Self.documents
        loop.recordingsTo = Self.documents.appendingPathComponent("recordings")
        loop.controls.change { [copyArms, mode = walk.mode, view = viewChoice.view, facing, touch, assist] in
            $0.copyArms = copyArms; $0.mode = mode; $0.view = view; $0.facing = facing; $0.touch = touch; $0.assist = assist
        }
        if let sensors {
            loop.input = { TickInput(head: sensors.headNow(), hands: sensors.handsNow()) }
        } else {
            loop.input = { TickInput(head: tracking.headNow(), hands: tracking.handsNow()) }
        }
        let url = Self.documents.appendingPathComponent("timing.jsonl")
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        let log = try? FileHandle(forWritingTo: url)
        _ = try? log?.seekToEnd()
        timingLog = log
        let robot = robotID
        let lock = logLock
        let realFloor = !inWorld      // inside a world Tracking doesn't run: its floor is in the safety rows
        loop.onReport = { s in
            let row: [String: Any] = ["at": Date().timeIntervalSince1970, "world": world, "robot": robot, "sim_s": s.simTime, "realtime": s.realtime, "tick_ms": s.tickComputeMs, "tick_max_ms": s.tickComputeMaxMs,
                                      "prepare_ms": s.prepareMs, "substep_ms": s.substepMs, "late_ticks": s.lateTicks, "dropped_s": s.droppedSeconds, "stalls": s.stalls, "stalled_s": s.stalledSeconds, "arms_stopped": s.armsStopped,
                                      "falls": s.falls, "tilt_deg": s.tiltDeg, "seen": s.seen, "wrist_err_cm": s.wristErrorCm, "thermal": ProcessInfo.processInfo.thermalState.rawValue, "frame_hz": FrameRate.shared.hz,
                                      "walking": s.walking, "walk_speed": s.walkSpeed, "to_person_m": s.distanceToPerson, "push_n": s.pushN, "assist_nm": s.assistNm, "assist_s": s.assistSeconds, "pacing": s.pacing, "tier": s.tier,
                                      "task": s.taskID ?? "", "score": s.taskScore, "floor_y": realFloor ? (tracking.floorY.map { Double($0) } ?? NSNull()) as Any : NSNull()]
            if let data = try? JSONSerialization.data(withJSONObject: row) {
                lock.lock(); defer { lock.unlock() }
                log?.write(data)
                log?.write(Data("\n".utf8))
            }
        }
        let tally = game.tally
        loop.tap = { sim, a in tally.observe(sim: sim, attempt: a) }
        loop.recordingExtra = { a, finishing in tally.recordingExtra(attempt: a, finishing: finishing) }
        self.loop = loop
        paused = false
        return loop
    }

    /// The simulation and safety for a splat world, before its space opens: the space's content needs the robot's bodies.
    func openSplat() async throws {
        let session = RoomSession()
        try await session.open(model: self, splat: true)
        splatSession = session
        spaceOpen = true
    }

    func endSplat() {
        splatSession?.close()
        splatSession = nil
        spaceOpen = false
        endLoop()
    }

    /// One row in timing.jsonl, from the main thread, beside the simulation's.
    func logRow(_ row: [String: Any]) {
        guard let log = timingLog, let data = try? JSONSerialization.data(withJSONObject: row) else { return }
        logLock.lock(); defer { logLock.unlock() }
        log.write(data)
        log.write(Data("\n".utf8))
    }

    func endLoop() {
        loop?.stop()
        loop = nil
        try? timingLog?.close()
        timingLog = nil
    }

    func refreshStatus() {
        trackingNote = tracking.note
        guard let loop else { status = ""; headline = ""; return }
        let s = loop.currentStats
        stats = s
        if s.armsStopped, copyArms, !armsStopNoted {     // the simulation switched it off: the toggle says so
            armsStopNoted = true
            copyArms = false
        }
        if !s.armsStopped { armsStopNoted = false }
        if inWorld, safetyReason != .none, opacity < 0.99 {
            headline = safetyReason.text.replacingOccurrences(of: "G1 House", with: "Robot World").replacingOccurrences(of: "the house", with: "the world").replacingOccurrences(of: "The house", with: "The world")
        } else if paused {
            headline = "Paused"
        } else if s.fell {
            headline = s.armsStopped ? "It kept falling. Arm copying is off" : "It fell. Up again in a moment"
        } else if s.armsStopped && !copyArms {
            headline = "It kept falling, so I stopped copying your arms"
        } else if let held = s.holding.compactMap({ $0 }).first {
            headline = "Holding the \(held)"
        } else if s.pushN > 1 {
            headline = "You're pushing it"
        } else if s.routeRefused {
            headline = "There's no way there"
        } else if s.walking {
            headline = String(format: "Walking, %.1f m/s", s.walkSpeed)
        } else {
            headline = walk == .send ? "Look at the floor and pinch" : "Standing"
        }
        var text = String(format: "Real time %.2f · tick %.1f ms of 20 · %.0f fps · %@", s.realtime, s.tickComputeMs, FrameRate.shared.hz, s.pacing)
        if s.tier > 0 { text += " · saving effort \(s.tier)" }
        if s.lateTicks > 0 { text += " · late \(s.lateTicks)" }
        if s.stalls > 0 { text += " · suspended \(s.stalls)" }
        text += String(format: "\nL %@ %.1f cm · R %@ %.1f cm · tilt %.0f° · %.1f m away", s.seen[0] ? "seen" : "lost", s.wristErrorCm[0], s.seen[1] ? "seen" : "lost", s.wristErrorCm[1], s.tiltDeg, s.distanceToPerson)
        if s.assistSeconds > 0 { text += String(format: " · balance help %.0f s", s.assistSeconds) }
        status = text
    }
    private var armsStopNoted = false
}

/// Measured from the render callback, for the panel and the timing log.
final class FrameRate: @unchecked Sendable {
    static let shared = FrameRate()
    private let lock = NSLock()
    private var last = 0.0
    private var count = 0
    private var value = 0.0
    var hz: Double {
        lock.lock(); defer { lock.unlock() }
        return value
    }
    func frame() {
        let now = CACurrentMediaTime()
        lock.lock(); defer { lock.unlock() }
        count += 1
        if now - last >= 1 {
            value = Double(count) / (now - last)
            last = now
            count = 0
        }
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

    func tapped(_ entity: Entity, at p: SIMD3<Float>, model: AppModel) {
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
        if mayMove, let roomFrame, version != gate.appliedVersion || floorOffset != appliedFloor {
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

struct SpacePanel: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        if !model.panelOpen {
            FoldedPanel().environment(model)
        } else {
            fullPanel
        }
    }

    @ViewBuilder private var fullPanel: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 10) {
            if model.loading {
                HStack { ProgressView(); Text("Building the world…") }
            }
            if model.game.active {
                GameHUD(director: model.game, quit: { if !model.game.quit(now: CACurrentMediaTime()).isEmpty { model.send { $0.stopTask = true } } },
                        skipStep: { model.game.skipTutorialStep(now: CACurrentMediaTime()) })
            } else if let rec = model.game.lastRecord {
                GameResult(record: rec, best: model.game.lastWasBest, again: { model.game.start(rec.shift, now: CACurrentMediaTime()) }, done: { model.game.dismissResult() })
            } else if let id = model.stats.taskID {
                TaskCard(id: id).environment(model)
            }
            HStack(spacing: 8) {
                Text(model.headline.isEmpty ? "Starting…" : model.headline).font(.callout.weight(.semibold)).lineLimit(2)
                Spacer(minLength: 8)
                Button { withAnimation { m.panelOpen.toggle() } } label: {
                    Image(systemName: model.panelOpen ? "chevron.down" : "chevron.up")
                }
                .buttonBorderShape(.circle)
                .accessibilityLabel(model.panelOpen ? "Fold the panel" : "Open the panel")
            }
            if model.inWorld, model.safetyReason != .none, model.opacity < 0.99 {
                Text(model.headline).font(.title2.bold()).fixedSize(horizontal: false, vertical: true)
                if !model.safetyDetail.isEmpty { Text(model.safetyDetail).font(.body.monospacedDigit()) }
            }
            if let problem = model.problem { Text(problem).font(.title3.bold()).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
            if let note = model.note { Text(note).font(.caption).foregroundStyle(.secondary) }
            if model.currentRobot?.isMime == false {
                // Always in view, not under Numbers: how long an invisible hand has held it up, which a real robot wouldn't have had.
                Label(model.assist ? String(format: "Balance help: %.0f s so far", model.stats.assistSeconds) : "Balance help off: as a real robot", systemImage: model.assist ? "hand.raised" : "figure.stand")
                    .font(.callout.monospacedDigit()).foregroundStyle(model.assist && model.stats.assistSeconds > 0 ? .orange : .secondary)
            }
            if !model.drawsSplat {
                HStack(spacing: 8) {
                    Menu {
                        ForEach(model.robots.filter { model.built($0.id, in: model.worldID) }, id: \.id) { r in
                            Button(r.name) { RoomJump.shared.switchRobot(r.id, model: model) }
                        }
                        if model.inWorld { Button("No robot: just the house") { RoomJump.shared.switchRobot(AppModel.noRobot, model: model) } }
                    } label: {
                        Label(model.tour ? "No robot" : (model.currentRobot?.name ?? "Robot"), systemImage: "figure.stand")
                    }
                    .disabled(model.loading)
                    if model.inWorld {
                        Toggle("House", isOn: Binding(get: { model.houseOn }, set: { RoomJump.shared.setHouse($0, model: model) }))
                            .toggleStyle(.button)
                    }
                }
                if model.inWorld {
                    Toggle(isOn: $m.crown) {
                        Text(model.crown ? String(format: "Turn with the crown%@", model.crownAmount.map { String(format: ": %.0f%%", $0 * 100) } ?? "") : "Turn with the crown")
                    }
                    .font(.callout)
                    if model.crown {
                        Toggle("Small room", isOn: $m.smallRoom).font(.callout)
                        if model.smallRoom {
                            Text("Small room is on: the house only in a portal up to a third, fading from 45 cm of anything real instead of 70. Watch your step.")
                                .font(.caption).foregroundStyle(.orange)
                        }
                    }
                }
                if model.inWorld, !model.houseOn {
                    Text(model.tour ? "The house is off and there's no robot: only your room." : "House off: the robot in your room. It still bumps into the world's walls, which aren't drawn.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if model.inWorld {
                Button(model.wantsRoom ? "Back to the world" : "Show my room") { m.wantsRoom.toggle() }
                    .buttonStyle(.borderedProminent)
                    .tint(model.wantsRoom ? .accentColor : .orange)
            }
            if model.panelOpen {
                Picker("You", selection: $m.viewChoice) {
                    ForEach(ViewChoice.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                Picker("Walking", selection: $m.walk) {
                    ForEach(WalkChoice.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                Toggle("Copy my arms", isOn: $m.copyArms)
                if model.viewChoice == .behind { Toggle("Face me, like a mirror", isOn: $m.facing) }
                if model.currentRobot?.isMime == false {
                    Toggle("I can push it", isOn: $m.touch)
                    Toggle("Help it balance", isOn: $m.assist)
                }
                if model.inWorld {
                    Toggle("Fade near real objects", isOn: $m.fadeNearRealObjects)
                    if !model.fadeNearRealObjects { Text("Real objects won't fade the world. Watch your step.").font(.caption).foregroundStyle(.orange) }
                } else {
                    Toggle("The real room hides it", isOn: $m.roomHidesIt)
                }
                if let world = model.currentWorld, !world.spawns.isEmpty {
                    Menu("Go to…") {
                        ForEach(world.spawns.filter { !$0.id.hasPrefix("station_") }) { s in
                            Button(s.label) { RoomJump.shared.go(s, in: world) }
                        }
                    }
                }
                if let world = model.currentWorld, !world.tasks.isEmpty, !model.drawsSplat {
                    Menu(model.stats.taskID == nil ? "Start a task…" : "Another task…") {
                        ForEach(world.tasks) { t in
                            Button(t.title) { model.send { $0.startTask = t.id } }
                        }
                    }
                }
                HStack(spacing: 8) {
                    Button("Come here") { model.send { $0.comeHere = true } }
                        .disabled(model.walk == .follow)
                    Button("Wave") { model.send { $0.wave = true } }
                    if model.currentRobot?.isMime == false {
                        Button("Shove") { model.send { $0.shove = true } }
                    }
                }
                HStack(spacing: 8) {
                    Button(model.paused ? "Resume" : "Pause") {
                        model.paused.toggle()
                        model.loop?.setPaused(model.paused)
                    }
                    Button("Reset") { model.loop?.requestReset() }
                    Button("Back to the menu", role: .destructive) { Task { await dismissSpace() } }
                }
                if model.inWorld, !model.drawsSplat, !model.game.active {
                    DisclosureGroup("Play a shift") {
                        GameMenu(director: model.game, worlds: model.worlds.filter { $0.id == model.worldID }, robots: model.robots,
                                 reach: { model.library?.reach(world: $0) ?? [:] }, built: { model.built($0, in: $1) }, robot: $m.robotID,
                                 play: { shift in
                                     if shift.robot != model.robotID { RoomJump.shared.switchRobot(shift.robot, model: model) }
                                     model.game.begin(.shift(shift), now: CACurrentMediaTime())
                                 },
                                 tutorial: { model.game.begin(.tutorial, now: CACurrentMediaTime()) })
                    }
                    .font(.callout)
                }
                DisclosureGroup("Numbers", isExpanded: $m.showNumbers) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(model.status).monospacedDigit()
                        Text(model.trackingNote).foregroundStyle(.secondary)
                    }
                    .font(.caption)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .font(.caption)
            }
        }
        .font(.callout)
        .padding(18)
        .frame(width: 380, alignment: .leading)
        .glassBackgroundEffect()
    }
}

/// The panel folded: a pill with the robot, the task's clock and score, Show my room, and a button to open it again.
struct FoldedPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var m = model
        HStack(spacing: 10) {
            Text(model.tour ? "No robot" : (model.currentRobot?.name ?? "Robot")).font(.callout.weight(.semibold)).lineLimit(1)
            if model.stats.taskID != nil, model.stats.taskPhase == .running {
                Text(clock(max(0, model.stats.taskSeconds - model.stats.taskElapsed))).font(.callout.monospacedDigit().weight(.bold))
                Text("\(model.stats.taskScore)").font(.callout.monospacedDigit())
            } else if model.inWorld, model.safetyReason != .none, model.opacity < 0.99 {
                Text(model.headline).font(.caption).lineLimit(1).foregroundStyle(.orange)
            }
            if model.inWorld {
                Button(model.wantsRoom ? "World" : "My room") { m.wantsRoom.toggle() }
                    .tint(model.wantsRoom ? .accentColor : .orange)
            }
            Button { withAnimation { m.panelOpen = true } } label: { Image(systemName: "chevron.up") }
                .buttonBorderShape(.circle)
                .accessibilityLabel("Open the panel")
        }
        .padding(.horizontal, 14).padding(.vertical, 8)
        .glassBackgroundEffect()
    }

    private func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded(.up))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// When the panel's out of view: a small Menu in view, and Show my room, since that's safety.
struct MenuPill: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var m = model
        HStack(spacing: 10) {
            Button { RoomJump.shared.recallPanel() } label: { Label("Menu", systemImage: "slider.horizontal.3") }
            if model.inWorld {
                Button(model.wantsRoom ? "Back to the world" : "Show my room") { m.wantsRoom.toggle() }
                    .tint(model.wantsRoom ? .accentColor : .orange)
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 8)
        .glassBackgroundEffect()
    }
}

/// A task as it goes: the clock, how far, and at the end what happened.
struct TaskCard: View {
    @Environment(AppModel.self) private var model
    let id: String

    var body: some View {
        let s = model.stats
        VStack(alignment: .leading, spacing: 6) {
            Text(s.taskTitle).font(.headline).lineLimit(2)
            switch s.taskPhase {
            case .running:
                HStack {
                    Text(clock(max(0, s.taskSeconds - s.taskElapsed))).font(.title.monospacedDigit().weight(.bold))
                        .foregroundStyle(s.taskSeconds - s.taskElapsed < 15 ? .orange : .primary)
                    Spacer()
                    Text("\(s.taskScore)").font(.title.monospacedDigit().weight(.bold))
                }
                ProgressView(value: Double(s.taskScore), total: 100)
                Text("\(s.taskCounted) of \(s.taskNeeded) done").font(.caption).foregroundStyle(.secondary)
            case .succeeded:
                Label(String(format: "Done in %@", clock(s.taskElapsed)), systemImage: "checkmark.seal.fill").font(.title2.weight(.bold)).foregroundStyle(.green)
                finishButtons(s)
            case .timedOut:
                Label("Time's up: \(s.taskScore) of 100", systemImage: "clock.fill").font(.title2.weight(.bold)).foregroundStyle(.orange)
                finishButtons(s)
            case .abandoned:
                Text("Stopped").foregroundStyle(.secondary)
            }
            if s.taskFalls > 0 { Text("Fell \(s.taskFalls) time\(s.taskFalls == 1 ? "" : "s")").font(.caption).foregroundStyle(.orange) }
        }
        .padding(12)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 14))
    }

    @ViewBuilder private func finishButtons(_ s: SimStats) -> some View {
        if s.recordingFolder != nil { Text("Recorded for training.").font(.caption).foregroundStyle(.secondary) }
        HStack {
            Button("Again") { model.send { $0.startTask = id } }
            Button("Stop") { model.send { $0.stopTask = true } }
        }
    }

    private func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded(.up))
        return String(format: "%d:%02d", s / 60, s % 60)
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

/// Pick a world, a robot, a task.
struct MenuView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("Robot World").font(.extraLargeTitle2.bold())
                if model.loading { Text("Building the world…").font(.title.bold()) }
                if let problem = model.problem { Text(problem).font(.title2.bold()).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
                if model.spaceOpen, model.splatSession == nil, model.inWorld, !model.loading, model.safetyReason != .none, model.opacity < 0.99 {
                    Text(model.headline).font(.title.bold()).fixedSize(horizontal: false, vertical: true)
                    if !model.safetyDetail.isEmpty { Text(model.safetyDetail).font(.title3.monospacedDigit()) }
                }
                if model.splatSession != nil {
                    Text(model.splatLine).font(.largeTitle.bold()).fixedSize(horizontal: false, vertical: true)
                    if !model.safetyDetail.isEmpty { Text(model.safetyDetail).font(.title3.monospacedDigit()) }
                }
                Text("Simulated robots in places you can walk through. Everything runs on this headset. No real robot is involved.").foregroundStyle(.secondary)

                section("World") {
                    choice(title: "Your room", detail: "No world around you: the robot stands in your real room.", selected: model.worldID == AssetLibrary.yourRoomID) {
                        m.worldID = AssetLibrary.yourRoomID
                        m.taskID = nil
                        m.viewChoice = .behind
                        if model.tour { m.robotID = "g1" }
                    }
                    ForEach(model.worlds) { w in
                        choice(title: w.name, detail: "\(w.rooms.count) rooms · \(w.tasks.count) task\(w.tasks.count == 1 ? "" : "s") · hides your real room", selected: model.worldID == w.id) {
                            m.worldID = w.id
                            m.taskID = nil
                            m.viewChoice = .inside
                        }
                    }
                }
                section("Robot") {
                    if model.inWorld {
                        choice(title: "No robot", detail: "A tour of the house: walk it, pinch the floor to jump, Go to a room.", selected: model.tour) { m.robotID = AppModel.noRobot }
                    }
                    ForEach(model.robots, id: \.id) { r in
                        let ok = model.built(r.id, in: model.worldID)
                        choice(title: r.name + (r.isMime ? "  (mime)" : ""), detail: ok ? r.note : "Not built for this world", selected: model.robotID == r.id) {
                            if ok { m.robotID = r.id }
                        }
                        .disabled(!ok)
                    }
                }
                if model.currentRobot?.isMime == false {
                    Toggle("Help it balance", isOn: $m.assist)
                    Text(model.assist ? "An invisible hand steadies it past 14° of lean, and a soft spring holds it where it stands while you work: a real robot has neither. Off shows how it really behaves. How long it helped goes in the recording." : "Off: no hand, no spring. It falls when it would really fall.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                if model.splatFile != nil {
                    section("Drawing") {
                        Toggle("As the real photographs (a splat)", isOn: $m.useSplat)
                        Text(model.useSplat ? "Objects you can pick up aren't drawn in a splat, so there are no tasks this way." : "As meshes, with its tasks.").font(.footnote).foregroundStyle(.secondary)
                    }
                }
                if !model.drawsSplat {
                    section("Shifts") {
                        GameMenu(director: model.game, worlds: model.worlds, robots: model.robots, reach: { model.library?.reach(world: $0) ?? [:] },
                                 built: { model.built($0, in: $1) }, robot: $m.robotID,
                                 play: { shift in
                                     m.pendingGame = .shift(shift); m.worldID = shift.world; m.robotID = shift.robot; m.taskID = nil; m.viewChoice = .inside
                                     Task { await reopen() }
                                 },
                                 tutorial: {
                                     m.pendingGame = .tutorial; m.worldID = GameDirector.tutorialWorld(model.worlds) ?? model.worldID; m.taskID = nil; m.viewChoice = .inside
                                     Task { await reopen() }
                                 })
                    }
                }
                if let world = model.currentWorld, !world.tasks.isEmpty, !model.drawsSplat {
                    section("Task") {
                        choice(title: "Just walk around", detail: "No clock, no score.", selected: model.taskID == nil) { m.taskID = nil }
                        let reach = model.library?.reach(world: world.id) ?? [:]
                        ForEach(world.tasks) { t in
                            let why = reach[t.id]?[model.robotID] ?? ""
                            choice(title: t.title, detail: why.isEmpty ? "\(Int(t.seconds)) seconds" : "\(Int(t.seconds)) seconds. Probably not with this robot: \(why).", selected: model.taskID == t.id) { m.taskID = t.id }
                        }
                    }
                }
                if model.inWorld {
                    // G1 House's list, which the safety's behaviour depends on (house-walk)
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Before you walk").font(.headline)
                        Text("A world covers your real room, so:")
                        Text("• Use one clear room, on one level. No stairs, balcony or open door to a drop nearby.")
                        Text("• Nobody moving around you, and no pets. The headset's map of your room lags behind things that move.")
                        Text("• Things under about 25 cm, like cables, low stools and bags, don't fade the world. Clear them first.")
                        Text("• Walk slowly. The world fades when you come within 0.7 m of something real, move fast or back up, or if tracking is lost. Show my room is always on the panel.")
                        Text("• Turn the Digital Crown to see less of the world and more of your room. Pressing it takes you out at any time.")
                    }
                    .font(.callout)
                    .padding(12)
                    .background(.orange.opacity(0.15), in: RoundedRectangle(cornerRadius: 12))
                }
                Button {
                    Task {
                        if model.spaceOpen {
                            await dismissSpace()
                            if model.splatSession != nil { model.endSplat() }
                        } else if model.drawsSplat {
                            do {
                                try await model.openSplat()
                                if case .error = await openSpace(id: "splat", value: model.worldID) {
                                    model.endSplat()
                                    model.problem = "The space didn't open. Is another app's space open?"
                                }
                            } catch {
                                model.endSplat()
                                model.problem = error.localizedDescription
                            }
                        } else if case .error = await openSpace(id: "room") {
                            model.problem = "The space didn't open. Is another app's space open?"
                        }
                    }
                } label: {
                    Text(model.spaceOpen ? "Close it" : "Go").font(.title2.bold()).frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(!model.benchDone || (!model.spaceOpen && !model.built(model.robotID, in: model.worldID)))
                if let problem = model.problem { Text(problem).foregroundStyle(.red) }
                if model.spaceOpen { Text(model.status).font(.footnote).monospacedDigit() }
                if model.splatSession != nil { SpacePanel().environment(model) }
                Text(model.bench).font(.caption2).monospacedDigit().foregroundStyle(.tertiary)
            }
            .padding(32)
        }
        .task { await model.runBench() }
        .task(id: model.splatSession != nil) {
            guard let session = model.splatSession else { return }
            await session.sensors.run()
        }
        // What RealityKit's update event does for the room space. If this stops, the world goes and the room shows: FreshOpacity.
        .task(id: model.splatSession != nil) {
            guard let session = model.splatSession else { return }
            var ticks = 0
            var slowFor = 0.0
            while !Task.isCancelled, model.splatSession === session {
                session.frame(model: model)
                ticks += 1
                if ticks % 15 == 0 { model.refreshStatus() }
                let (stats, fps) = SplatHost.shared.stats
                slowFor = stats.loaded && fps > 0 && fps < 40 ? slowFor + 0.011 : 0
                if stats.failure != nil || slowFor > 10 {
                    // Back to its meshes, and say why: nothing in this space could.
                    let why = stats.failure.map { "The photographs couldn't be drawn: \($0)" } ?? String(format: "The photographs ran at %.0f frames a second, so this is the mesh version.", fps)
                    DiagLog.shared.say(why)
                    await dismissSpace()
                    model.endSplat()
                    model.useSplat = false
                    model.problem = why
                    _ = await openSpace(id: "room")
                    return
                }
                if let gone = SplatHost.shared.sinceDrawn(now: ProcessInfo.processInfo.systemUptime), gone > 2 {
                    // The system closed it, with the Crown or by taking it off: the simulation goes with it.
                    await dismissSpace()
                    model.endSplat()
                    return
                }
                try? await Task.sleep(for: .milliseconds(11))
            }
        }
    }

    /// The space again, for the world and robot just chosen: closed if it's open, then opened.
    private func reopen() async {
        if model.spaceOpen {
            await dismissSpace()
            try? await Task.sleep(for: .milliseconds(400))
        }
        if case .error = await openSpace(id: "room") { model.problem = "The space didn't open. Is another app's space open?" }
    }

    @ViewBuilder private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.title3.weight(.semibold))
            content()
        }
    }

    private func choice(title: String, detail: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.body.weight(.medium))
                    Text(detail).font(.footnote).foregroundStyle(.secondary).lineLimit(2)
                }
                Spacer()
                Image(systemName: selected ? "checkmark.circle.fill" : "circle").foregroundStyle(selected ? Color.accentColor : .secondary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.bordered)
        .buttonBorderShape(.roundedRectangle(radius: 14))
    }
}
