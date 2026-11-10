import Foundation
import simd

// Robot World's game: a shift of chores in an apartment, played with a simulated robot. Every chore is an ordinary task attempt, recorded as training data.
// Pure logic here, no RealityKit or SwiftUI, so the Mac's g1sim-check runs the same code the headset does.
//
// The score rests on the physics checks only (TaskAttempt, i.e. avp/training/tasks.py). A chore counts as done only when its attempt says .succeeded.
// Bonuses are added only to done chores, so nothing here can make a failed chore look passed.

/// How hard a shift is. Each level unlocks from the one before, per apartment.
enum ShiftLevel: Int, Codable, CaseIterable, Comparable {
    case standard = 0       // 3 chores, each with its task's own time
    case tight = 1          // the same chores, 70% of the time
    case fullHouse = 2      // every chore the robot can reach (up to 5), 60% of the time

    static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }

    var title: String {
        switch self {
        case .standard: return "Standard"
        case .tight: return "Against the clock"
        case .fullHouse: return "Full house"
        }
    }

    var timeScale: Double {
        switch self {
        case .standard: return 1
        case .tight: return 0.7
        case .fullHouse: return 0.6
        }
    }
}

/// One chore of a shift: a task in the world, and the time the game gives it. The game's limit is never longer than the task's own.
struct ShiftChore: Codable, Equatable {
    var task: String
    var title: String
    var seconds: Double
}

/// What you pick before you play.
struct GameShift: Codable, Equatable, Identifiable {
    var world: String
    var worldName: String
    var robot: String
    var level: ShiftLevel
    var chores: [ShiftChore]
    /// Chores picked by hand rather than by the planner: kept apart in the bests, and they don't unlock anything.
    var custom = false
    var id: String { "\(world)|\(robot)|\(level.rawValue)" + (custom ? "|" + chores.map(\.task).joined(separator: "+") : "") }
    var totalSeconds: Double { chores.map(\.seconds).reduce(0, +) }

    /// A short briefing, said or shown at the start. Plain words; no story the player has to read.
    var briefing: String {
        let list = chores.enumerated().map { "\($0.offset + 1). \($0.element.title)" }.joined(separator: ". ")
        let minutes = Int((totalSeconds / 60).rounded(.up))
        return "Shift in \(worldName), \(chores.count) chores, about \(minutes) minute\(minutes == 1 ? "" : "s"). \(list). Keep it on its feet and don't drop anything."
    }
}

/// Builds shifts from what's in the library: which apartments, in which order, which chores a robot can probably reach.
enum ShiftPlanner {
    static let minChores = 3, maxChores = 5

    /// Apartments in play order: real floor plans first, smallest first, then everything else. Needs at least 3 tasks.
    static func apartments(_ worlds: [WorldInfo]) -> [WorldInfo] {
        worlds.filter { $0.tasks.count >= minChores && $0.id != AssetLibrary.yourRoomID }
            .sorted { ($0.kind == "floorplan" ? 0 : 1, $0.rooms.count, $0.id) < ($1.kind == "floorplan" ? 0 : 1, $1.rooms.count, $1.id) }
    }

    /// The apartments this robot can play, in play order: built for it, and with a Standard shift (3 chores task_reach.py thinks it can reach).
    /// The unlock chain runs over this list, not over every apartment, so whichever robot is picked the first one open has a shift it can earn a star in,
    /// and an apartment it can't play never stands between it and the next. A star there from any robot still counts, as before.
    /// reach and built: by world id (the app's AssetLibrary.reach and AppModel.built for this robot).
    static func playOrder(_ worlds: [WorldInfo], robot: String, reach: (String) -> [String: [String: String]], built: (String) -> Bool) -> [WorldInfo] {
        apartments(worlds).filter { built($0.id) && shift(world: $0, robot: robot, level: .standard, reach: reach($0.id)) != nil }
    }

    /// The chores a robot is thought able to do here: task_reach.py's estimate says nothing against it.
    static func reachable(_ world: WorldInfo, robot: String, reach: [String: [String: String]]) -> [WorldTask] {
        world.tasks.filter { (reach[$0.id]?[robot] ?? "").isEmpty }
    }

    /// Carry one thing somewhere before clearing a surface: a single body to a place is the easier kind. Otherwise the world's order.
    static func easyFirst(_ tasks: [WorldTask]) -> [WorldTask] {
        func kind(_ t: WorldTask) -> Int {
            if case .leaf(let type, _, _, _) = t.success, type == "moved_to" || type == "placed_in" { return 0 }
            return 1
        }
        return tasks.enumerated().sorted { (kind($0.element), $0.offset) < (kind($1.element), $1.offset) }.map(\.element)
    }

    /// The shift for a level, or nil if the robot can't reach enough chores here. Standard and Tight take 3, easy ones first; Full house up to 5.
    /// chores: a given list instead, in that order (a check, or a player's own pick); each must be in the world.
    static func shift(world: WorldInfo, robot: String, level: ShiftLevel, reach: [String: [String: String]], chores pick: [String]? = nil) -> GameShift? {
        let tasks: [WorldTask]
        if let pick {
            tasks = pick.compactMap { id in world.tasks.first { $0.id == id } }
            guard tasks.count == pick.count, (minChores...maxChores).contains(tasks.count) else { return nil }
        } else {
            tasks = easyFirst(reachable(world, robot: robot, reach: reach))
            guard tasks.count >= minChores else { return nil }
        }
        let n = pick != nil ? tasks.count : level == .fullHouse ? min(maxChores, tasks.count) : minChores
        let chores = tasks.prefix(n).map { t in
            ShiftChore(task: t.id, title: t.title, seconds: max(20, (t.seconds * level.timeScale).rounded()))
        }
        return GameShift(world: world.id, worldName: world.name, robot: robot, level: level, chores: Array(chores), custom: pick != nil)
    }
}

/// What the physics showed while a chore ran, beyond the task's check: counted on the simulation thread by GameTally.
struct ChoreTally: Codable, Equatable {
    var drops = 0                   // a thing let go outside every goal region that then fell more than 15 cm
    var gripOverSeconds = 0.0       // seconds a grip carried more than GripLimits
    var peakGripN = 0.0
    var slips = 0                   // WorldHands let a held thing slip: over its limits 3 ticks running
    var lostGrips = 0               // slipped so far it was let go
    var assistSeconds = 0.0         // the invisible balance hand, this chore only. A real robot has none
    var pickups = 0
}

/// "Steady grip": staying under the grip limits avp/training's realism switch uses (sim/household's TaskHands._limit, GRIP_N, GRIP_NM, PALM_MU):
/// the force the grip's weld carries, read from MuJoCo's efc_force. Over them, training's hand would slip; here it's counted, not enforced.
enum GripLimits {
    static let newtons = 35.0       // pulled or sideways: the Dex5's palm-down rating
    static let newtonMetres = 5.0   // about the hand: the wrist motor's rating in the model
    static let palmMu = 0.8         // pressing down, the palm holds it sideways too
    static var json: [String: Any] { ["grip_n": newtons, "grip_nm": newtonMetres, "palm_mu": palmMu, "source": "sim/household TaskHands._limit"] }

    /// efc_force rows of a grip's weld, as training reads them: 0-2 force (+z the hand pressing down), 3-5 torque.
    static func over(force f: SIMD3<Double>, torque: Double) -> Bool {
        let push = max(0, f.z)
        let pull = simd_length(SIMD3(f.x, f.y, min(0, f.z)))
        return pull > newtons + palmMu * push || torque > newtonMetres
    }
}

/// How one chore ended, as the game scores it.
struct ChoreResult: Codable, Equatable {
    enum Outcome: String, Codable { case done, timeUp = "time_up", stopped, fell }
    var task: String
    var title: String
    var outcome: Outcome
    var seconds: Double
    var limit: Double
    var progress: Int               // TaskAttempt.score at the end: 100 only if it succeeded
    var counted: Int
    var needed: Int
    var falls: Int
    var tally: ChoreTally
    var recording: String?
    var points: Int { GameScore.points(self).total }
    var done: Bool { outcome == .done }
}

/// The score. Base points only for a chore the physics check passed; partial progress is shown but scores at a quarter and earns no bonus.
enum GameScore {
    struct Line: Codable, Equatable { var label: String; var points: Int }
    struct Breakdown: Codable, Equatable {
        var lines: [Line]
        var total: Int { lines.map(\.points).reduce(0, +) }
    }

    static let donePoints = 100, timeBonusMax = 50, cleanBonus = 25

    static func points(_ r: ChoreResult) -> Breakdown {
        guard r.done else {
            return Breakdown(lines: [Line(label: "Partly done (\(r.counted) of \(r.needed))", points: r.progress / 4)])
        }
        var lines = [Line(label: "Done", points: donePoints)]
        let left = max(0, r.limit - r.seconds) / max(r.limit, 1)
        let time = Int((left * Double(timeBonusMax)).rounded())
        if time > 0 { lines.append(Line(label: "Time to spare", points: time)) }
        if r.tally.drops == 0 { lines.append(Line(label: "Nothing dropped", points: cleanBonus)) }
        if r.falls == 0 { lines.append(Line(label: "Stayed on its feet", points: cleanBonus)) }
        if r.tally.gripOverSeconds < 0.5, r.tally.slips == 0 { lines.append(Line(label: "Steady grip", points: cleanBonus)) }
        if r.tally.assistSeconds < 0.5 { lines.append(Line(label: "No balance help", points: cleanBonus)) }
        return Breakdown(lines: lines)
    }

    /// 0 to 3. One for half the chores done, two for all, three for all done clean (no falls, nothing dropped) with time to spare overall.
    static func stars(_ results: [ChoreResult], of total: Int) -> Int {
        let done = results.filter(\.done).count
        guard total > 0, done * 2 >= total else { return 0 }
        guard done == total else { return 1 }
        let clean = results.allSatisfy { $0.falls == 0 && $0.tally.drops == 0 }
        let spare = results.map { $0.limit - $0.seconds }.reduce(0, +) / max(results.map(\.limit).reduce(0, +), 1)
        return clean && spare >= 0.25 ? 3 : 2
    }
}

/// A finished shift, kept for personal bests and the result screen.
struct ShiftRecord: Codable, Equatable {
    var shift: GameShift
    var runID: String
    var results: [ChoreResult]
    var total: Int
    var stars: Int
    var seconds: Double
    var finished: Date
}

/// Progress on this device: personal bests, what's unlocked, the tutorial. A JSON file in Documents/game/, nowhere else.
struct GameProgress: Codable, Equatable {
    struct Best: Codable, Equatable { var points: Int; var stars: Int; var seconds: Double; var when: Date }
    var bests: [String: Best] = [:]         // GameShift.id
    var tutorialDone = false
    var shiftsPlayed = 0
    var choresDone = 0

    func best(_ shift: GameShift) -> Best? { bests[shift.id] }

    /// The first apartment is open once the tutorial's done (or skipped); each next one when any shift in the one before got a star.
    /// Within an apartment, a level opens with two stars at the level below, for any robot.
    /// order: ShiftPlanner.playOrder for the robot being played, so the chain never asks for a star the robot can't earn.
    func unlocked(world: String, level: ShiftLevel, order: [String]) -> Bool {
        guard let i = order.firstIndex(of: world) else { return false }
        if level == .standard {
            if i == 0 { return tutorialDone }
            return stars(world: order[i - 1], atLeast: .standard) >= 1
        }
        return stars(world: world, level: ShiftLevel(rawValue: level.rawValue - 1)!) >= 2
    }

    /// The R1 AIR, the owner's own robot, is the hard way to play an apartment: small, fists for hands, no crouch, and it falls more. Marked as hard in the menu
    /// and kept in its own bests (a shift's id has its robot), but never locked: being able to play with your own robot matters more than the unlock.
    static let challengeRobots: Set<String> = ["r1_air"]
    func robotUnlocked(_ robot: String, world: String) -> Bool { true }

    func stars(world: String, level: ShiftLevel) -> Int {
        bests.filter { $0.key.hasPrefix(world + "|") && $0.key.hasSuffix("|\(level.rawValue)") }.map(\.value.stars).max() ?? 0
    }

    func stars(world: String, atLeast level: ShiftLevel) -> Int {
        ShiftLevel.allCases.filter { $0 >= level }.map { stars(world: world, level: $0) }.max() ?? 0
    }

    /// True if this was a new best.
    @discardableResult
    mutating func add(_ r: ShiftRecord) -> Bool {
        shiftsPlayed += 1
        choresDone += r.results.filter(\.done).count
        let old = bests[r.shift.id]
        let better = old.map { r.total > $0.points || (r.total == $0.points && r.seconds < $0.seconds) } ?? true
        if better { bests[r.shift.id] = Best(points: r.total, stars: max(r.stars, old?.stars ?? 0), seconds: r.seconds, when: r.finished) }
        else if let old, r.stars > old.stars { bests[r.shift.id]?.stars = r.stars }
        return better
    }
}

/// Where progress lives. On the headset Documents/game/progress.json; on the Mac wherever the check says.
struct GameStore {
    let folder: URL

    static var documents: GameStore? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first.map { GameStore(folder: $0.appendingPathComponent("game")) }
    }

    private var file: URL { folder.appendingPathComponent("progress.json") }
    private static let coder: (JSONEncoder, JSONDecoder) = {
        let e = JSONEncoder(), d = JSONDecoder()
        e.dateEncodingStrategy = .iso8601
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        d.dateDecodingStrategy = .iso8601
        return (e, d)
    }()

    func load() -> GameProgress {
        guard let data = try? Data(contentsOf: file), let p = try? Self.coder.1.decode(GameProgress.self, from: data) else { return GameProgress() }
        return p
    }

    func save(_ p: GameProgress) {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if let data = try? Self.coder.0.encode(p) { try? data.write(to: file, options: .atomic) }
    }

    /// Every finished shift, one line each, for the player and for anyone checking the scores against the recordings.
    func append(_ r: ShiftRecord) {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        guard var line = try? Self.coder.0.encode(r) else { return }
        line = (try? JSONSerialization.data(withJSONObject: JSONSerialization.jsonObject(with: line), options: [.sortedKeys])) ?? line
        line.append(0x0A)
        let url = folder.appendingPathComponent("shifts.jsonl")
        if let h = try? FileHandle(forWritingTo: url) {
            _ = try? h.seekToEnd()
            h.write(line)
            try? h.close()
        } else {
            try? line.write(to: url)
        }
    }
}

/// What the game asks of the session, and what it tells the marks and the sound.
enum GameCommand: Equatable {
    case startTask(String)
    case stopTask
}

enum GameEvent: Equatable {
    case briefing(String)
    case choreStarted(index: Int)
    case choreDone(index: Int)
    case choreFailed(index: Int, ChoreResult.Outcome)
    case pickup
    case drop
    case fell
    case lastSeconds            // ten seconds left on a chore
    case shiftOver(ShiftRecord)
}

/// What the run needs to know each frame, read from SimStats and the tally. Plain values so a Mac check can feed it.
struct GameSignals {
    var taskID: String?
    var phase: TaskAttempt.Phase
    var elapsed: Double
    var progress: Int
    var counted: Int
    var needed: Int
    var falls: Int
    var recordingFolder: String?
    var tally: ChoreTally
    var fell: Bool
    var opacity: Float          // the room-safety's: the world is only this visible
}

/// One shift as it's played: briefing, each chore started from its spawn, scored when its attempt ends, a short pause, the next; then the result.
/// The game never moves the world itself: a chore starts with the session's own startTask, which only moves under the safety's fade, and it waits for the world to be back before starting the next.
struct ShiftRun {
    enum Phase: Equatable {
        case briefing(until: Double)
        case starting(Int, since: Double)   // asked for chore i, waiting for its attempt to run
        case playing(Int, startedAt: Double)
        case between(Int, until: Double)    // chore i just ended: its result shows, then the next
        case over
    }

    let shift: GameShift
    let runID: String
    private(set) var phase: Phase
    private(set) var results: [ChoreResult] = []
    private(set) var record: ShiftRecord?
    private var lastDrops = 0, lastPickups = 0, lastFalls = 0
    private var warned = false
    private var stopRequested = false
    private let started: Double
    static let briefingSeconds = 6.0, betweenSeconds = 4.0, startTimeout = 20.0

    init(shift: GameShift, now: Double, runID: String = UUID().uuidString.prefix(8).lowercased()) {
        self.shift = shift
        self.runID = runID
        phase = .briefing(until: now + Self.briefingSeconds)
        started = now
    }

    var index: Int? {
        switch phase {
        case .starting(let i, _), .playing(let i, _), .between(let i, _): return i
        default: return nil
        }
    }

    var chore: ShiftChore? { index.map { shift.chores[$0] } }
    var total: Int { results.map(\.points).reduce(0, +) }

    /// Seconds left on the game's clock for the chore being played. The task's own clock may be longer; the game stops it at its limit.
    func timeLeft(_ s: GameSignals) -> Double? {
        guard case .playing(let i, _) = phase else { return nil }
        return max(0, shift.chores[i].seconds - s.elapsed)
    }

    /// For the recording's meta["game"]: what this attempt was part of.
    func recordingContext() -> [String: Any] {
        var c: [String: Any] = ["mode": "shift", "run_id": runID, "shift_id": shift.id, "world": shift.world, "robot": shift.robot, "level": shift.level.rawValue,
                                "level_title": shift.level.title, "chores": shift.chores.map(\.task), "grip_limits": GripLimits.json]
        if let i = index { c["chore_index"] = i; c["time_limit_s"] = shift.chores[i].seconds }
        return c
    }

    /// One frame. Returns what to ask the session for, and what happened.
    mutating func step(_ s: GameSignals, now: Double) -> (commands: [GameCommand], events: [GameEvent]) {
        var cmds: [GameCommand] = [], events: [GameEvent] = []
        switch phase {
        case .briefing(let until):
            if now >= until, s.opacity > 0.9 { begin(0, now: now, &cmds, &events) }
        case .starting(let i, let since):
            if s.taskID == shift.chores[i].task, s.phase == .running, s.elapsed < 3 {
                phase = .playing(i, startedAt: now)
                lastDrops = 0; lastPickups = 0; lastFalls = 0; warned = false; stopRequested = false
                events.append(.choreStarted(index: i))
            } else if now - since > Self.startTimeout {
                // never got going (the world didn't come back, the task isn't in this build): it's scored as not done, honestly, and the shift goes on
                finish(i, s, outcome: .stopped, now: now, &events)
            }
        case .playing(let i, _):
            let c = shift.chores[i]
            if s.tally.pickups > lastPickups { events.append(.pickup) }
            if s.tally.drops > lastDrops { events.append(.drop) }
            if s.falls > lastFalls { events.append(.fell) }
            lastPickups = s.tally.pickups; lastDrops = s.tally.drops; lastFalls = s.falls
            if !warned, c.seconds - s.elapsed <= 10, s.phase == .running { warned = true; events.append(.lastSeconds) }
            if s.taskID == c.task, s.phase != .running {
                let outcome: ChoreResult.Outcome
                switch s.phase {
                case .succeeded: outcome = .done
                case .timedOut: outcome = .timeUp
                default: outcome = stopRequested ? .timeUp : .stopped
                }
                finish(i, s, outcome: outcome, now: now, &events)
            } else if s.taskID != c.task, s.taskID != nil {
                finish(i, s, outcome: .stopped, now: now, &events)      // someone started another task from the panel
            } else if s.elapsed >= c.seconds, !stopRequested {
                stopRequested = true        // the game's limit, shorter than the task's: stop it, and it's recorded as abandoned at this time
                cmds.append(.stopTask)
            }
        case .between(let i, let until):
            if now >= until, s.opacity > 0.9 {
                if i + 1 < shift.chores.count { begin(i + 1, now: now, &cmds, &events) } else { end(now: now, &events) }
            }
        case .over:
            break
        }
        return (cmds, events)
    }

    /// The player gives up: what's done stays done.
    mutating func quit(_ s: GameSignals, now: Double) -> [GameEvent] {
        var events: [GameEvent] = []
        switch phase {
        case .playing(let i, _), .starting(let i, _): finish(i, s, outcome: .stopped, now: now, &events)
        default: break
        }
        if phase != .over { end(now: now, &events) }
        return events
    }

    private mutating func begin(_ i: Int, now: Double, _ cmds: inout [GameCommand], _ events: inout [GameEvent]) {
        phase = .starting(i, since: now)
        cmds.append(.startTask(shift.chores[i].task))
    }

    private mutating func finish(_ i: Int, _ s: GameSignals, outcome: ChoreResult.Outcome, now: Double, _ events: inout [GameEvent]) {
        let c = shift.chores[i]
        let mine = s.taskID == c.task
        var out = outcome
        if out != .done, mine, s.fell { out = .fell }
        let r = ChoreResult(task: c.task, title: c.title, outcome: out, seconds: mine ? min(s.elapsed, c.seconds) : 0, limit: c.seconds, progress: mine ? s.progress : 0,
                            counted: mine ? s.counted : 0, needed: mine ? s.needed : 0, falls: mine ? s.falls : 0, tally: mine ? s.tally : ChoreTally(), recording: mine ? s.recordingFolder : nil)
        results.append(r)
        events.append(r.done ? .choreDone(index: i) : .choreFailed(index: i, r.outcome))
        phase = .between(i, until: now + Self.betweenSeconds)
    }

    private mutating func end(now: Double, _ events: inout [GameEvent]) {
        let r = ShiftRecord(shift: shift, runID: runID, results: results, total: total, stars: GameScore.stars(results, of: shift.chores.count),
                            seconds: results.map(\.seconds).reduce(0, +), finished: Date())
        record = r
        phase = .over
        events.append(.shiftOver(r))
    }
}

/// The first-apartment tutorial: four things, about 15 s each, in order. Each passes on what the simulation and the safety actually saw, never on a timer alone.
struct Tutorial {
    enum Step: Int, CaseIterable {
        case reach, pinch, walk, showRoom

        var title: String {
            switch self {
            case .reach: return "Reach"
            case .pinch: return "Pinch"
            case .walk: return "Walk there"
            case .showRoom: return "Show My Room"
            }
        }

        var say: String {
            switch self {
            case .reach: return "Hold a hand out in front of you. The robot's arm follows yours."
            case .pinch: return "Touch your thumb and index finger together. The robot's hand closes; let go to open it."
            case .walk: return "Walk a few steps. The robot comes with you. Watch the floor: the world fades near real things."
            case .showRoom: return "Press Show My Room on the panel to see your real room, then press it again to come back."
            }
        }

        /// At a keyboard and mouse (the Mac app): the same steps in its own words. Show My Room has none: there's no room.
        var desktopSay: String {
            switch self {
            case .reach: return "Move the pointer over the world: the robot's arm follows your hand."
            case .pinch: return "Click and hold to close the robot's hand; let go to open it."
            case .walk: return "Hold W to walk a few steps. The robot comes with you."
            case .showRoom: return ""
            }
        }
    }

    /// What the tutorial reads each frame.
    struct Signals {
        var handSeen: Bool
        var pinched: Bool
        var travelled: Double       // metres the robot's moved since the step began
        var opacity: Float          // the safety's opacity
        var wantsRoom: Bool         // the player's own Show My Room, read only
    }

    /// minSeconds: no step passes sooner, so its spoken line is heard before the next starts. A minute at most, unless Show My Room waits.
    static let stepSeconds = 15.0, minSeconds = 4.0, holdSeconds = 0.6, walkMetres = 1.0
    private(set) var step: Step? = .reach
    private(set) var stepStarted: Double
    private(set) var passed: [Step] = []
    private(set) var skipped: [Step] = []
    private var heldFor = 0.0
    private var sawRoom = false
    private var travelledAtStart: Double?

    /// desktop: at a keyboard and mouse, with no real room, so no Show My Room step and the lines in desktop words. The headset's default is all four.
    let desktop: Bool
    var steps: [Step] { desktop ? [.reach, .pinch, .walk] : Step.allCases }
    func line(_ s: Step) -> String { desktop ? s.desktopSay : s.say }
    /// 1-based, of steps.count.
    func number(_ s: Step) -> Int { (steps.firstIndex(of: s) ?? 0) + 1 }

    init(now: Double, desktop: Bool = false) {
        stepStarted = now
        self.desktop = desktop
    }

    var done: Bool { step == nil }
    func timeLeft(now: Double) -> Double { max(0, Self.stepSeconds - (now - stepStarted)) }

    /// Returns the step just passed, if any. A step that runs out of time is skipped, not failed: the tutorial isn't scored.
    mutating func update(_ s: Signals, now: Double, dt: Double) -> Step? {
        guard let st = step else { return nil }
        var ok = false
        switch st {
        case .reach:
            heldFor = s.handSeen ? heldFor + dt : 0
            ok = heldFor >= Self.holdSeconds
        case .pinch:
            heldFor = s.pinched ? heldFor + dt : 0
            ok = heldFor >= Self.holdSeconds
        case .walk:
            if travelledAtStart == nil { travelledAtStart = s.travelled }
            ok = s.travelled - (travelledAtStart ?? 0) >= Self.walkMetres
        case .showRoom:
            if s.wantsRoom && s.opacity < 0.5 { sawRoom = true }
            ok = sawRoom && !s.wantsRoom && s.opacity > 0.9
        }
        if ok, now - stepStarted >= Self.minSeconds {
            passed.append(st)
            advance(now: now)
            return st
        }
        // Show My Room waits for the player: it's the one thing they must know, and skipping it by timer would teach nothing
        if st != .showRoom, now - stepStarted > Self.stepSeconds {
            skipped.append(st)
            advance(now: now)
        }
        return nil
    }

    mutating func skip(now: Double) {
        if let st = step { skipped.append(st) }
        advance(now: now)
    }

    private mutating func advance(now: Double) {
        heldFor = 0
        travelledAtStart = nil
        stepStarted = now
        let order = steps
        step = step.flatMap { s in order.firstIndex(of: s).flatMap { i in i + 1 < order.count ? order[i + 1] : nil } }
    }

    var recordingContext: [String: Any] { ["mode": "tutorial", "step": step.map { "\($0)" } ?? "done"] }
}
