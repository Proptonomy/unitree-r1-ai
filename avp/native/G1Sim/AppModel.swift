import QuartzCore
import RealityKit
import SwiftUI
#if os(visionOS)
import SplatWorldCore
#endif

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
    var importedSkills: [SkillProgram] = []
    var importedSkillSources: [String: String] = [:]
    let onlineSkills = OnlineSkillLibrary(cache: FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?.appendingPathComponent("robot-world/online-skills-v1.json"))
    var selectedSkill = SkillProgram.examples[0].name
    var skillProblem: String?
    var skillPrograms: [SkillProgram] { SkillProgram.examples.filter { p in !importedSkills.contains { $0.name == p.name } } + importedSkills }
    var canPlaySkill: Bool { spaceOpen && loop != nil && !loading && !tour && !drawsSplat && !game.active && !paused }

    func playSkill() {
        guard canPlaySkill, let program = skillPrograms.first(where: { $0.name == selectedSkill }) else { return }
        skillProblem = nil
        taskID = nil
        copyArms = false
        walk = .stay
        viewChoice = .behind
        send { $0.startSkill = program }
    }

    func importSkill(from url: URL) {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        do {
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            let program = try SkillProgram.load(file.read(upToCount: 65_537) ?? Data())
            addImportedSkill(program)
        } catch { skillProblem = error.localizedDescription }
    }

    func addImportedSkill(_ program: SkillProgram, provenance: String? = nil) {
        importedSkills.removeAll { $0.name == program.name }
        importedSkills.append(program)
        importedSkillSources[program.name] = provenance
        selectedSkill = program.name
        skillProblem = nil
    }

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
    #if os(visionOS)
    let game = GameDirector()
    #else
    let game = GameDirector(store: GameStore(folder: AppModel.documents.appendingPathComponent("game")))
    #endif
    var pendingGame: GameStart?
    /// "Turn with the crown": in a world, the Digital Crown sets how much of it surrounds you. On by default; the room shows everywhere whenever the safety says.
    var crown = true
    #if os(visionOS)
    var immersionStyle: any ImmersionStyle = .mixed
    #endif
    /// The crown's amount as last read, kept for the next world: a style's initial amount is fixed when the space opens.
    var crownAmount: Double?
    /// "Small room" (off by default, the owner's call): the crown's portal kept under a third, the house shown only inside it, and the real-object fade from
    /// 45 cm (gone at 25) instead of 70 (40). A portal that small leaves most of the real room in view around it.
    var smallRoom = false { didSet { restyle() } }
    static let smallRoomFade: (start: Float, clear: Float) = (0.45, 0.25)
    static let smallRoomMax = 1.0 / 3
    #if os(visionOS)
    private(set) var progressiveStyle = ProgressiveImmersionStyle(immersion: 0.15...1.0, initialAmount: 0.6)
    private func restyle() {
        let top = smallRoom ? Self.smallRoomMax : 1.0
        let amount = min(max(crownAmount ?? (smallRoom ? 0.25 : 0.6), 0.15), top)
        progressiveStyle = ProgressiveImmersionStyle(immersion: 0.15...top, initialAmount: amount)
        if immersionStyle is ProgressiveImmersionStyle { immersionStyle = progressiveStyle }      // in the portal now: the new range at once
    }
    func keepCrownAmount() { restyle() }
    #else
    private func restyle() {}       // a Mac has no crown and no immersion
    #endif
    static let noRobot = "none"
    var tour: Bool { robotID == Self.noRobot }
    /// A world with a splat.spz can draw it instead of its meshes.
    var useSplat = false        // off until a splat world has been seen to work on a headset: the first run drew nothing
    #if os(visionOS)
    private(set) var splatSession: RoomSession?
    #else
    var splatSession: AnyObject? { nil }        // a Mac draws no splats
    #endif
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

    #if os(visionOS)
    let tracking = Tracking()
    #endif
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
    #if os(visionOS)
    var splatLine: String {
        let (s, fps) = SplatHost.shared.stats
        if let failure = s.failure { return "The photographs failed: \(failure)" }
        if safetyReason != .none, opacity < 0.99 { return headline }
        if !s.loaded { return "Loading the photographs…" }
        if s.framesDrawn == 0 { return "Loaded, but nothing has been drawn yet" }
        return String(format: "Showing the photographs, %.0f frames a second", fps)
    }
    #else
    var splatLine: String { "" }
    #endif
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

    #if os(visionOS)
    nonisolated static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    /// The simulation for one open space, its person from the headset: the room's sensors in a world, Tracking in Your Room.
    func makeLoop(sim: WorldSim, sensors: RoomSensors?) -> SimLoop {
        let tracking = self.tracking
        let input: () -> TickInput
        if let sensors {
            input = { TickInput(head: sensors.headNow(), hands: sensors.handsNow()) }
        } else {
            input = {
                let live = tracking.headNow(requireTracked: true)
                return TickInput(head: live ?? tracking.headNow(), hands: tracking.handsNow(), headTracked: live != nil)
            }
        }
        let realFloor = !inWorld      // inside a world Tracking doesn't run: its floor is in the safety rows
        return makeLoop(sim: sim, input: input, floorY: { realFloor ? tracking.floorY.map { Double($0) } : nil })
    }
    #else
    /// On a Mac: this project's cache, never ~/Documents, which may sync to iCloud. Worlds from real floor plans, and what's recorded in them, stay on this Mac.
    /// MacApp runs with its home there (CFFIXED_USER_HOME), so the engine's and the house's own logs land in the same folder.
    nonisolated static var documents: URL {
        let home = getpwuid(getuid()).map { String(cString: $0.pointee.pw_dir) } ?? NSHomeDirectory()
        let url = URL(fileURLWithPath: home).appendingPathComponent(".cache/r1ai/avp_native/mac_home/Documents")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
    #endif

    /// The simulation for one open space. Loaded off the main thread; its own thread starts when the stage has its meshes.
    /// input: the person, asked once per tick on the simulation thread. floorY: the real floor's height for the timing log, nil where there's none.
    func makeLoop(sim: WorldSim, input: @escaping () -> TickInput, floorY: @escaping () -> Double? = { nil }) -> SimLoop {
        let loop = SimLoop(mirror: sim)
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
        loop.input = input
        let url = Self.documents.appendingPathComponent("timing.jsonl")
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        let log = try? FileHandle(forWritingTo: url)
        _ = try? log?.seekToEnd()
        timingLog = log
        let robot = robotID
        let lock = logLock
        loop.onReport = { s in
            let row: [String: Any] = ["at": Date().timeIntervalSince1970, "world": world, "robot": robot, "sim_s": s.simTime, "realtime": s.realtime, "tick_ms": s.tickComputeMs, "tick_max_ms": s.tickComputeMaxMs,
                                      "prepare_ms": s.prepareMs, "substep_ms": s.substepMs, "late_ticks": s.lateTicks, "dropped_s": s.droppedSeconds, "stalls": s.stalls, "stalled_s": s.stalledSeconds, "arms_stopped": s.armsStopped,
                                      "falls": s.falls, "tilt_deg": s.tiltDeg, "seen": s.seen, "wrist_err_cm": s.wristErrorCm, "thermal": ProcessInfo.processInfo.thermalState.rawValue, "frame_hz": FrameRate.shared.hz,
                                      "walking": s.walking, "walk_speed": s.walkSpeed, "to_person_m": s.distanceToPerson, "push_n": s.pushN, "assist_nm": s.assistNm, "assist_s": s.assistSeconds, "pacing": s.pacing, "tier": s.tier,
                                      "task": s.taskID ?? "", "score": s.taskScore, "floor_y": floorY().map { $0 as Any } ?? NSNull()]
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

    #if os(visionOS)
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
    #endif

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
        #if os(visionOS)
        trackingNote = tracking.note
        #endif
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
