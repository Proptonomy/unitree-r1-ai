import AVFoundation
import Foundation
import Observation
import RealityKit
import simd

/// The game as the app plays it, one display frame at a time on the main thread: the shift or the tutorial, the marks, the sounds, what the panel shows.
/// It asks the session for chores through GameCommand (the app turns them into ControlState's startTask/stopTask) and never moves the world, opens the room, or touches the safety.
/// The Mac's g1sim-check game runs this same class with a scripted person.
@MainActor
@Observable
final class GameDirector {
    let tally = GameTally()
    @ObservationIgnored let marks = GameMarks()
    private let store: GameStore?
    private(set) var progress: GameProgress
    private(set) var run: ShiftRun?
    private(set) var tutorial: Tutorial?
    /// At a keyboard and mouse (the Mac app sets it once): the tutorial without Show My Room, in desktop words.
    var desktop = false
    private(set) var lastRecord: ShiftRecord?
    private(set) var lastWasBest = false
    /// One line for the panel: what to do now.
    private(set) var caption = ""
    private(set) var signals: GameSignals?
    var speechOn = true
    @ObservationIgnored private let voice = AVSpeechSynthesizer()
    @ObservationIgnored private var world: WorldInfo?
    @ObservationIgnored private var bodies: [String: Int] = [:]
    @ObservationIgnored private var ticking = -1
    @ObservationIgnored private var lastCaptionSpoken = ""
    @ObservationIgnored private var tutorialWalkFrom: Double?

    init(store: GameStore? = GameStore.documents) {
        self.store = store
        progress = store?.load() ?? GameProgress()
    }

    var active: Bool { run.map { $0.phase != .over } ?? false || tutorial != nil }

    /// Each world as it opens. world: the entity in MuJoCo's frame, WorldStage.view.root (under WorldStage.root, which the safety fades, so the fade covers the marks).
    /// A robot swapped in place gets a new view: frame() is given it every frame and moves the marks across.
    func attach(world root: Entity, info: WorldInfo?, bodyIndex: (String) -> Int?) {
        marks.attach(to: root)
        marks.loadSounds()
        world = info
        bodies = [:]
        for t in info?.tasks ?? [] {
            for name in t.needs + t.success.bodies where bodies[name] == nil { bodies[name] = bodyIndex(name) }
        }
    }

    func start(_ shift: GameShift, now: Double) {
        tutorial = nil
        lastRecord = nil
        marks.clearAll()
        let r = ShiftRun(shift: shift, now: now)
        run = r
        tally.setContext(r.recordingContext())
        caption = shift.briefing
        say(shift.briefing)
    }

    /// What the menu asked for, once the world it's in has opened.
    func begin(_ g: GameStart, now: Double) {
        switch g {
        case .shift(let s): start(s, now: now)
        case .tutorial: startTutorial(now: now)
        }
    }

    /// The tutorial's world: the first apartment, with the G1.
    nonisolated static func tutorialWorld(_ worlds: [WorldInfo]) -> String? { ShiftPlanner.apartments(worlds).first?.id }
    /// The same, knowing what the G1 can reach: the first apartment it can play, so the tutorial ends where the first shift is. built: by world id, for the G1.
    nonisolated static func tutorialWorld(_ worlds: [WorldInfo], reach: (String) -> [String: [String: String]], built: (String) -> Bool) -> String? {
        ShiftPlanner.playOrder(worlds, robot: "g1", reach: reach, built: built).first?.id ?? tutorialWorld(worlds)
    }

    func startTutorial(now: Double) {
        run = nil
        lastRecord = nil
        marks.clearAll()
        let t = Tutorial(now: now, desktop: desktop)
        tutorial = t
        tally.setContext(nil)       // nothing's attempted in the tutorial, so nothing's recorded as a chore
        caption = t.step.map(t.line) ?? ""
        say("Quick start. " + caption)
    }

    func skipTutorialStep(now: Double) {
        tutorial?.skip(now: now)
        afterTutorialStep(now: now)
    }

    /// Stop playing: what's done is scored, and a chore in progress is stopped.
    func quit(now: Double) -> [GameCommand] {
        var cmds: [GameCommand] = []
        if var r = run, r.phase != .over {
            if case .playing = r.phase { cmds.append(.stopTask) }
            let events = r.quit(signals ?? Self.idleSignals, now: now)
            run = r
            handle(events, now: now)
        }
        if tutorial != nil { tutorial = nil; caption = "" }
        tally.setContext(nil)
        marks.clearAll()
        return cmds
    }

    func dismissResult() {
        lastRecord = nil
        run = nil
        caption = ""
    }

    /// The person's eye in the world's frame (MuJoCo's, z up), for turning the tag towards them. poses: RobotView.poses, 7 floats a body.
    func frame(_ s: GameSignals, poses: [Float], viewer: SIMD3<Float>?, wantsRoom: Bool, now: Double, dt: Float, world: Entity? = nil) -> [GameCommand] {
        if let world { marks.attach(to: world) }
        signals = s
        marks.update(dt: dt)
        let snap = tally.snapshot
        var cmds: [GameCommand] = []
        if var t = tutorial {
            let passed = t.update(Tutorial.Signals(handSeen: snap.handSeen, pinched: snap.pinched, travelled: snap.travelled, opacity: s.opacity, wantsRoom: wantsRoom), now: now, dt: Double(dt))
            tutorial = t
            if passed != nil, s.opacity > 0.98 {
                marks.play(.step, at: snap.base.f + SIMD3(0, 0, 1))
                marks.nudge(at: snap.base.f + SIMD3(0, 0, 1.2))
            }
            if passed != nil || t.step.map(t.line) != caption { afterTutorialStep(now: now) }
            marks.clearPointing()
            // the step over the robot's head, where they're looking
            if let step = tutorial?.step {
                let left = Int((tutorial?.timeLeft(now: now) ?? 0).rounded(.up))
                let hint: String
                switch step {
                case .reach: hint = "Hold a hand out"
                case .pinch: hint = "Thumb to finger"
                case .walk: hint = String(format: "Walk %.1f m", max(0, Tutorial.walkMetres - (snap.travelled - (tutorialWalkFrom ?? snap.travelled))))
                case .showRoom: hint = "Show My Room, then back"
                }
                if step == .walk, tutorialWalkFrom == nil { tutorialWalkFrom = snap.travelled }
                if step != .walk { tutorialWalkFrom = nil }
                // a metre beyond the robot, away from the person, at chest height: never over the robot's head, which inside its body is the person's own
                let base = snap.base.f
                var away = viewer.map { SIMD2(base.x - $0.x, base.y - $0.y) } ?? SIMD2<Float>(1, 0)
                away = simd_length(away) > 0.05 ? simd_normalize(away) : SIMD2(1, 0)
                marks.showTag(["Tutorial \(step.rawValue + 1)/\(Tutorial.Step.allCases.count): \(step.title)", step == .showRoom ? hint : "\(hint)   \(left)"],
                              at: SIMD3(base.x + away.x, base.y + away.y, base.z + 0.5), viewer: viewer)
            } else {
                marks.hideTag()
            }
            return []
        }
        guard var r = run else { return [] }
        let (c, events) = r.step(s, now: now)
        run = r
        tally.setContext(r.phase == .over ? nil : r.recordingContext())     // before the session sees the command: the recording that starts carries it
        cmds = c
        handle(events, now: now, poses: poses, visible: s.opacity > 0.98)
        // the clock's last ten seconds
        if let left = r.timeLeft(s), left <= 10, left > 0 {
            let sec = Int(left.rounded(.up))
            if sec != ticking { ticking = sec; if s.opacity > 0.98 { marks.play(.tick, at: snap.base.f + SIMD3(0, 0, 1.3)) } }
        } else {
            ticking = -1
        }
        pointAndTag(r, s, snap: snap, poses: poses, viewer: viewer)
        return cmds
    }

    private func pointAndTag(_ r: ShiftRun, _ s: GameSignals, snap: GameTally.Snapshot, poses: [Float], viewer: SIMD3<Float>?) {
        guard case .playing(let i, _) = r.phase, let task = world?.tasks.first(where: { $0.id == r.shift.chores[i].task }) else {
            marks.clearPointing()
            if case .between(let i, _) = r.phase, let last = r.results.last, let at = tagSpot(r.shift.chores[i].task, poses: poses) {
                marks.showTag([last.done ? "Done  +\(last.points)" : outcomeWords(last.outcome), "Total \(r.total)"], at: at, viewer: viewer)
            } else if case .briefing = r.phase, let first = r.shift.chores.first, let at = tagSpot(first.task, poses: poses) {
                marks.showTag(["Next: \(first.title)", "\(r.shift.chores.count) chores"], at: at, viewer: viewer)
            } else {
                marks.hideTag()
            }
            return
        }
        let target = task.needs.first ?? task.success.bodies.first
        let p = target.flatMap { position($0, poses) }
        let held = target.map { snap.holding.contains($0) } ?? false
        let regions = task.regions
        let overGoal = held && p.map { q in regions.contains { abs(Double(q.x) - $0.center[0]) <= $0.half[0] && abs(Double(q.y) - $0.center[1]) <= $0.half[1] } } ?? false
        marks.point(at: p, held: held, regions: regions, overGoal: overGoal)
        let left = r.timeLeft(s) ?? 0
        let clock = String(format: "%d:%02d", Int(left.rounded(.up)) / 60, Int(left.rounded(.up)) % 60)
        let line2 = "\(i + 1)/\(r.shift.chores.count)   \(clock)   \(r.total) pts" + (s.needed > 1 ? "   \(s.counted)/\(s.needed)" : "")
        if let at = tagSpot(task.id, poses: poses, held: held) { marks.showTag([task.title, line2], at: at, viewer: viewer) }
    }

    /// Over the thing while it's waiting, over where it goes once it's held.
    private func tagSpot(_ taskID: String, poses: [Float], held: Bool = false) -> SIMD3<Float>? {
        guard let task = world?.tasks.first(where: { $0.id == taskID }) else { return nil }
        if held || task.needs.isEmpty, let g = task.regions.first {
            return SIMD3(Float(g.center[0]), Float(g.center[1]), Float(g.center[2] + g.half[2]) + 0.4)
        }
        return (task.needs.first ?? task.success.bodies.first).flatMap { position($0, poses) }.map { $0 + SIMD3(0, 0, 0.42) }
    }

    private func position(_ name: String, _ poses: [Float]) -> SIMD3<Float>? {
        guard let b = bodies[name], 7 * b + 2 < poses.count else { return nil }
        return SIMD3(poses[7 * b], poses[7 * b + 1], poses[7 * b + 2])
    }

    private func handle(_ events: [GameEvent], now: Double, poses: [Float] = [], visible: Bool = true) {
        let snap = tally.snapshot
        let robot = snap.base.f
        for e in events {
            switch e {
            case .briefing(let s):
                caption = s
            case .choreStarted(let i):
                guard let r = run else { break }
                caption = "Chore \(i + 1) of \(r.shift.chores.count): \(r.shift.chores[i].title)"
                say(r.shift.chores[i].title)
                if visible { marks.play(.start, at: robot + SIMD3(0, 0, 1.2)) }
            case .pickup:
                if visible, let name = snap.holding.compactMap({ $0 }).first, let p = position(name, poses) {
                    marks.play(.pickup, at: p)
                    marks.nudge(at: p)
                }
            case .drop:
                if visible, let p = snap.dropAt?.f { marks.dropped(at: p) }
                caption = "Dropped it. Pick it up again."
            case .fell:
                if visible { marks.fail(at: robot) }
                caption = "It fell. It stands up again in a moment; the clock keeps going."
            case .lastSeconds:
                break
            case .choreDone(let i):
                guard let r = run, let task = world?.tasks.first(where: { $0.id == r.shift.chores[i].task }) else { break }
                let at = task.regions.first.map { SIMD3(Float($0.center[0]), Float($0.center[1]), Float($0.center[2] + $0.half[2]) + 0.05) } ?? robot + SIMD3(0, 0, 1)
                if visible { marks.burst(at: at) }
                caption = "Done! +\(r.results.last?.points ?? 0)"
            case .choreFailed(_, let outcome):
                if visible { marks.fail(at: robot) }
                caption = outcomeWords(outcome)
            case .shiftOver(let rec):
                lastRecord = rec
                lastWasBest = progress.add(rec)
                store?.save(progress)
                store?.append(rec)
                if visible { marks.play(.shiftOver, at: robot + SIMD3(0, 0, 1.3)) }
                let done = rec.results.filter(\.done).count
                caption = "Shift over: \(done) of \(rec.results.count) done, \(rec.total) points" + (lastWasBest ? ". A personal best!" : ".")
                say(caption)
                marks.clearPointing()
                marks.hideTag()
                tally.setContext(nil)
            }
        }
    }

    private func outcomeWords(_ o: ChoreResult.Outcome) -> String {
        switch o {
        case .done: return "Done"
        case .timeUp: return "Out of time"
        case .fell: return "It fell"
        case .stopped: return "Stopped"
        }
    }

    private func afterTutorialStep(now: Double) {
        guard let t = tutorial else { return }
        if t.done {
            progress.tutorialDone = true
            store?.save(progress)
            tutorial = nil
            caption = "That's all you need. Pick a shift."
            say(caption)
            return
        }
        let line = t.step.map(t.line) ?? ""
        if line != caption { caption = line; say(line) }
    }

    private func say(_ s: String) {
        guard speechOn, s != lastCaptionSpoken else { return }
        lastCaptionSpoken = s
        voice.stopSpeaking(at: .word)
        voice.speak(AVSpeechUtterance(string: s))
    }

    static let idleSignals = GameSignals(taskID: nil, phase: .abandoned, elapsed: 0, progress: 0, counted: 0, needed: 0, falls: 0, recordingFolder: nil, tally: ChoreTally(), fell: false, opacity: 1)
}

enum GameStart: Equatable {
    case shift(GameShift)
    case tutorial
}

extension GameSignals {
    /// From what the simulation thread publishes about four times a second.
    init(stats: SimStats, tally: ChoreTally, opacity: Float) {
        self.init(taskID: stats.taskID, phase: stats.taskPhase, elapsed: stats.taskElapsed, progress: stats.taskScore, counted: stats.taskCounted, needed: stats.taskNeeded,
                  falls: stats.taskFalls, recordingFolder: stats.recordingFolder, tally: tally, fell: stats.fell, opacity: opacity)
    }
}

private extension SIMD3 where Scalar == Double {
    var f: SIMD3<Float> { SIMD3<Float>(Float(x), Float(y), Float(z)) }
}
