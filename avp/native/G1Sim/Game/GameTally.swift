import Foundation
import simd

/// What the game counts while a chore runs, read from the simulation once per tick on its own thread (SimLoop's tap, or a Mac check's loop).
/// Only reads. The main thread gets a copy under a lock.
final class GameTally: @unchecked Sendable {
    private let lock = NSLock()
    private var shared = Snapshot()

    struct Snapshot {
        var task: String?
        var tally = ChoreTally()
        var holding: [String?] = [nil, nil]
        var pinched = false             // either hand closed past half
        var handSeen = false            // either hand tracked
        var travelled = 0.0             // metres the robot's pelvis has moved since the world opened, on the floor
        var base = V3.zero
        var dropAt: V3?                 // where the last drop landed, for a mark
        var dropCount = 0
    }

    // the simulation thread's own
    private var task: String?
    private var attemptElapsed = 0.0
    private var tally = ChoreTally()
    private var assistAtStart = 0.0
    private var slipsAtStart = 0, lostAtStart = 0
    private var wasHeld: [String?] = [nil, nil]
    private var released: [(name: String, z: Double, left: Double)] = []
    private var lastBase: V2?
    private var travelled = 0.0
    private var dropAt: V3?
    private var dropCount = 0
    private var regions: [TaskRegion] = []

    private var eqIDs: [String: Int32] = [:]

    /// The force and torque a grip's weld carries now: its equality constraint's rows in efc_force. nil if it isn't active this tick.
    private func gripLoad(_ sim: WorldSim, side: Int, thing: String) -> (SIMD3<Double>, Double)? {
        let key = "grip_\(sideNames[side])_\(thing)"
        let eq = eqIDs[key] ?? {
            let i = mj_name2id(sim.m, Int32(mjOBJ_EQUALITY.rawValue), key)
            eqIDs[key] = i
            return i
        }()
        guard eq >= 0 else { return nil }
        let d = sim.d.pointee
        var rows: [Int] = []
        for i in 0..<Int(d.nefc) where d.efc_type[i] == Int32(mjCNSTR_EQUALITY.rawValue) && d.efc_id[i] == eq { rows.append(i) }
        guard rows.count >= 3 else { return nil }
        let f = SIMD3(d.efc_force[rows[0]], d.efc_force[rows[1]], d.efc_force[rows[2]])
        let tq = rows.count >= 6 ? simd_length(SIMD3(d.efc_force[rows[3]], d.efc_force[rows[4]], d.efc_force[rows[5]])) : 0
        return (f, tq)
    }

    var snapshot: Snapshot {
        lock.lock(); defer { lock.unlock() }
        return shared
    }

    /// What the game is doing, set from the main thread: what an attempt that starts now is part of. nil: not playing, and recordings carry nothing extra.
    private var context: [String: Any]?
    func setContext(_ c: [String: Any]?) {
        lock.lock(); context = c; lock.unlock()
    }

    /// For the recording's meta["game"], on the simulation thread: when an attempt starts (finishing false), and when it ends, with what this tally counted.
    /// The attempt's own success, score, falls and seconds stay where PlayRecorder puts them; this only adds the game's view.
    func recordingExtra(attempt: TaskAttempt, finishing: Bool) -> [String: Any]? {
        lock.lock(); let c = context; lock.unlock()
        guard var out = c else { return nil }
        guard finishing else { return out }
        let mine = task == attempt.task.id ? tally : ChoreTally()
        var r = ChoreResult(task: attempt.task.id, title: attempt.task.title, outcome: attempt.phase == .succeeded ? .done : attempt.falls > 0 ? .fell : attempt.phase == .timedOut ? .timeUp : .stopped,
                            seconds: attempt.elapsed, limit: (out["time_limit_s"] as? Double) ?? attempt.task.seconds, progress: attempt.score, counted: attempt.count.counted,
                            needed: attempt.count.needed, falls: attempt.falls, tally: mine, recording: nil)
        if r.outcome == .stopped, r.seconds >= r.limit - 0.05 { r.outcome = .timeUp }     // the game's own limit stopped it
        let score = GameScore.points(r)
        out["outcome"] = r.outcome.rawValue
        out["points"] = score.total
        out["score_lines"] = score.lines.map { ["label": $0.label, "points": $0.points] }
        out["drops"] = mine.drops
        out["pickups"] = mine.pickups
        out["grip_over_s"] = (mine.gripOverSeconds * 100).rounded() / 100
        out["peak_grip_n"] = (mine.peakGripN * 10).rounded() / 10
        out["slips"] = mine.slips
        out["lost_grips"] = mine.lostGrips
        out["assist_s"] = (mine.assistSeconds * 100).rounded() / 100
        return out
    }

    /// One tick, after the attempt's step. attempt: the one running, if any. A new attempt (another task, or the same again) starts a new count.
    func observe(sim: WorldSim, attempt: TaskAttempt?) {
        let dt = Humanoid.stepDt
        let b = sim.basePosition()
        if let last = lastBase { travelled += min(simd_length(V2(b.x, b.y) - last), 0.2) }      // a teleport isn't a walk
        lastBase = V2(b.x, b.y)
        let running = attempt.flatMap { $0.phase == .running ? $0 : nil }
        if let a = running, a.task.id != task || a.elapsed < attemptElapsed {
            task = a.task.id
            tally = ChoreTally()
            assistAtStart = sim.assistSeconds       // from here: WorldSim.reset() zeroes it now, but settling after the reset can add some
            slipsAtStart = sim.hands.slips
            lostAtStart = sim.hands.lost
            released = []
            wasHeld = [sim.hands.heldName(0), sim.hands.heldName(1)]
            regions = a.task.regions
            dropAt = nil
        }
        attemptElapsed = running?.elapsed ?? 0
        let state = SimTaskState(sim)
        if running != nil {
            tally.assistSeconds = max(0, sim.assistSeconds - assistAtStart)
            tally.slips = max(0, sim.hands.slips - slipsAtStart)
            tally.lostGrips = max(0, sim.hands.lost - lostAtStart)
            for s in 0..<2 {
                let now = sim.hands.heldName(s)
                if let n = now, wasHeld[s] != n { tally.pickups += 1 }
                if let was = wasHeld[s], now != was { released.append((was, state.position(was).z, 2.0)) }
                if let n = now, let (f, tq) = gripLoad(sim, side: s, thing: n) {
                    tally.peakGripN = max(tally.peakGripN, simd_length(f))
                    if GripLimits.over(force: f, torque: tq) { tally.gripOverSeconds += dt / (sim.hands.heldName(1 - s) != nil ? 2 : 1) }    // both hands over: still one second a second
                }
                wasHeld[s] = now
            }
            // A let-go thing is judged once it's come to rest (or after 2 s): 15 cm lower than where it was let go, and not in a goal, is a drop. Into the basket isn't; picked up again, it isn't.
            released = released.compactMap { r in
                if sim.hands.isHeld(r.name) { return nil }
                let left = r.left - dt
                let p = state.position(r.name)
                let resting = left < 1.7 && state.speed(r.name) < TaskCheck.restSpeed
                guard resting || left <= 0 else { return (r.name, r.z, left) }
                if r.z - p.z > 0.15, !regions.contains(where: { $0.contains(p) }) {
                    tally.drops += 1
                    dropAt = p
                    dropCount += 1
                }
                return nil
            }
        }
        lock.lock()
        shared.task = task
        shared.tally = tally
        shared.holding = [sim.hands.heldName(0), sim.hands.heldName(1)]
        shared.pinched = sim.lastClosed.contains { $0 > 0.5 }
        shared.handSeen = sim.lastTracked.contains(true)
        shared.travelled = travelled
        shared.base = b
        shared.dropAt = dropAt
        shared.dropCount = dropCount
        lock.unlock()
    }
}
