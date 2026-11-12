import Darwin
import Foundation
import simd

/// What the person is doing, asked for once per 20 ms tick on the simulation thread.
struct TickInput {
    var head: [Double]?             // px py pz qx qy qz qw, ARKit world
    var hands: [HandInput]
    var headTracked = true          // false when a caller supplies a held pose through tracking loss
}

struct SimStats {
    var skill = SkillPlaybackStatus()
    var tickComputeMs = 0.0         // mapper, IK, policy and the ten physics substeps of one tick, what it cost, mean over the last report
    var tickComputeMaxMs = 0.0
    var substepMs = 0.0
    var prepareMs = 0.0
    var realtime = 0.0              // simulated seconds per wall second, over the last report
    var lateTicks = 0               // since the start: ticks that ended 20 to 250 ms behind the clock
    var droppedSeconds = 0.0        // since the start: simulated time given up rather than chasing the clock
    var stalls = 0                  // since the start: over 250 ms with nothing running. Every thread stops together: the app was suspended, not slow
    var stalledSeconds = 0.0
    var armsStopped = false         // it kept falling, so the arm copying was switched off
    var simTime = 0.0
    var fell = false
    var falls = 0
    var walking = false
    var seen = [false, false]
    var wristErrorCm = [0.0, 0.0]
    var tiltDeg = 0.0
    var walkSpeed = 0.0
    var distanceToPerson = 0.0
    var pushN = 0.0
    var assistNm = 0.0
    var assistSeconds = 0.0
    var waving = false
    var arrived = false
    var goingAlone = false      // off along a route by itself (Tap to send, Come here)
    var routeRefused = false
    var holding: [String?] = [nil, nil]
    /// Each hand's WorldHands.State: none, near, grabbable, holding, slipping, lost. For the panel to show what a pinch would do.
    var grip: [String] = ["none", "none"]
    var pacing = ""
    var tier = 0
    // the task
    var taskID: String?
    var taskTitle = ""
    /// What counts and how far they've got, in words (WorldTask.progressWords): for the task card.
    var taskProgress = ""
    var taskPhase = TaskAttempt.Phase.running
    var taskScore = 0
    var taskElapsed = 0.0
    var taskSeconds = 0.0
    var taskCounted = 0
    var taskNeeded = 0
    var taskFalls = 0
    var recordingFolder: String?
}

/// How the simulation thread shares the machine. On the first headset run a tick cost 5.9 ms in the room against 0.82 in a bench running flat out, with nothing to say why: a thread that wakes for 70 us every 2 ms may
/// be running on a slow core at a low clock. So it tries them, on the machine it's on, and keeps the cheapest; the choice is in the timing log.
enum Pacing: String, CaseIterable {
    case spread         // the substeps spread over 20 ms, each published
    case spreadRealtime // the same, as a time-constraint thread
    case burstRealtime  // all at once at the start of the tick, as a time-constraint thread, and the display blends between ticks
}

/// The simulation on its own thread, in real time, nothing on the main thread. Behind by more than 100 ms, it gives the time up and says so.
final class SimLoop: @unchecked Sendable {
    let mirror: WorldSim
    let bodyCount: Int
    /// Called on the simulation thread. Must not block.
    var input: () -> TickInput = { TickInput(head: nil, hands: []) }
    let controls = SimControls()
    /// Where falls are written. nil: nowhere.
    var recordTo: URL?
    /// Where attempts are recorded. nil: nowhere.
    var recordingsTo: URL?
    var worldID = AssetLibrary.yourRoomID, robotID = "g1", modelHash = "", person = "person"
    /// The task as world.json has it, for the recording.
    var taskJSON: (String) -> Any? = { _ in nil }
    let recorder = FlightRecorder()
    private var snapshots: [(t: Double, qpos: [Double], qvel: [Double], frame: [Double]?)] = []
    /// Called once per tick on the simulation thread, after the task's step, with the attempt if there is one. Must not block. The game's tally reads here.
    var tap: ((WorldSim, TaskAttempt?) -> Void)?
    /// What a game adds to a recording's meta.json as "game", asked on the simulation thread when an attempt starts (false) and ends (true). nil: nothing.
    var recordingExtra: ((TaskAttempt, Bool) -> [String: Any]?)?
    /// Called every 5 s on the simulation thread, for the timing log.
    var onReport: ((SimStats) -> Void)?
    /// Try each pacing for this long at the start, then keep the best. 0: stay on the first.
    var pacingTrialSeconds = 5.0

    private let lock = NSLock()
    private var poses: [Float]
    private var previousPoses: [Float]
    private var poseSeq: UInt64 = 0
    private var poseAt = 0.0
    private var stats = SimStats()
    private var paused = false
    private var resetWanted = false
    private var skillStopWanted = false
    private var thread: Thread?
    private var running = false
    private var publishedFrame: RoomFrame?
    private var publishedVersion = 0
    private var pacing = Pacing.spread
    private var isInterpolated = false

    init(mirror: WorldSim) {
        self.mirror = mirror
        bodyCount = Int(mirror.m.pointee.nbody)
        poses = [Float](repeating: 0, count: 7 * bodyCount)
        previousPoses = poses
    }

    /// Processed even when the physics clock is paused.
    func requestSkillStop() {
        lock.lock(); skillStopWanted = true; lock.unlock()
    }

    func start() {
        lock.lock()
        guard !running else { lock.unlock(); return }
        running = true
        lock.unlock()
        let t = Thread { [self] in run() }
        t.name = "world simulation"
        t.qualityOfService = .userInteractive
        t.stackSize = 4 << 20
        thread = t
        t.start()
    }

    func stop() {
        lock.lock(); running = false; lock.unlock()
    }

    func setPaused(_ p: Bool) {
        lock.lock(); paused = p; lock.unlock()
    }

    func requestReset() {
        lock.lock(); resetWanted = true; lock.unlock()
    }

    var currentStats: SimStats {
        lock.lock(); defer { lock.unlock() }
        return stats
    }

    /// Where the robot's world is in the room, and a number that changes when it moves. nil until the person's head is known.
    var currentFrame: (frame: RoomFrame?, version: Int) {
        lock.lock(); defer { lock.unlock() }
        return (publishedFrame, publishedVersion)
    }

    /// The display blends between the last two published poses (burstRealtime).
    var interpolated: Bool {
        lock.lock(); defer { lock.unlock() }
        return isInterpolated
    }

    func renderAlpha() -> Float {
        lock.lock(); defer { lock.unlock() }
        return Float(min(1, max(0, (Self.now() - poseAt) / Humanoid.stepDt)))
    }

    /// Latest body poses, 7 floats each (x y z, qw qx qy qz) in MuJoCo's world, and the ones before them. False if nothing new since `seq`.
    func copyPoses(into out: inout [Float], previous: inout [Float], since seq: inout UInt64) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if poseSeq == seq { return false }
        seq = poseSeq
        out = poses
        previous = previousPoses
        return true
    }

    private func publish() {
        let xpos = mirror.d.pointee.xpos!, xquat = mirror.d.pointee.xquat!
        lock.lock()
        swap(&poses, &previousPoses)
        poses.withUnsafeMutableBufferPointer { p in
            for b in 0..<bodyCount {
                p[7 * b] = Float(xpos[3 * b]); p[7 * b + 1] = Float(xpos[3 * b + 1]); p[7 * b + 2] = Float(xpos[3 * b + 2])
                p[7 * b + 3] = Float(xquat[4 * b]); p[7 * b + 4] = Float(xquat[4 * b + 1]); p[7 * b + 5] = Float(xquat[4 * b + 2]); p[7 * b + 6] = Float(xquat[4 * b + 3])
            }
        }
        poseSeq &+= 1
        poseAt = Self.now()
        lock.unlock()
    }

    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }

    private static func sleep(until t: Double) {
        let wait = t - now()
        if wait > 0.0002 { Thread.sleep(forTimeInterval: wait) }
    }

    /// A time-constraint thread: told how much it needs and by when, so the scheduler keeps it on a fast core. Off: back to an ordinary thread at its QoS.
    private static func setRealtime(_ on: Bool, computeMs: Double = 6) {
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        func ticks(_ ms: Double) -> UInt32 { UInt32(ms * 1e6 * Double(timebase.denom) / Double(timebase.numer)) }
        let thread = pthread_mach_thread_np(pthread_self())
        if on {
            var policy = thread_time_constraint_policy_data_t(period: ticks(20), computation: ticks(computeMs), constraint: ticks(20), preemptible: 1)
            let count = mach_msg_type_number_t(MemoryLayout<thread_time_constraint_policy_data_t>.size / MemoryLayout<integer_t>.size)
            _ = withUnsafeMutablePointer(to: &policy) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { thread_policy_set(thread, thread_policy_flavor_t(THREAD_TIME_CONSTRAINT_POLICY), $0, count) }
            }
        } else {
            var policy = thread_standard_policy_data_t(no_data: 0)
            let count = mach_msg_type_number_t(MemoryLayout<thread_standard_policy_data_t>.size / MemoryLayout<integer_t>.size)
            _ = withUnsafeMutablePointer(to: &policy) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { thread_policy_set(thread, thread_policy_flavor_t(THREAD_STANDARD_POLICY), $0, count) }
            }
        }
    }

    private func use(_ p: Pacing) {
        Self.setRealtime(p != .spread)
        lock.lock()
        pacing = p
        isInterpolated = p == .burstRealtime
        lock.unlock()
    }

    private func run() {
        let dt = Humanoid.stepDt / Double(mirror.substeps)
        mirror.settle()
        publish()
        var next = Self.now()
        var computeSum = 0.0, computeMax = 0.0, prepareSum = 0.0, substepSum = 0.0, ticks = 0
        var windowStart = next, windowSim = mirror.time
        var fellAt: Double?
        var late = 0, dropped = 0.0, falls = 0
        var last = SimStats()
        var wasCopying = false
        var seenVersion = -1
        var stalls = 0, stalledSeconds = 0.0
        var stoodAt = Self.now(), quickFalls = 0
        var armsStopped = false
        var leanContacts: [String] = []
        var lastLeanSave = -100.0
        var lastControls = ControlState()
        // pacing trial
        var trialQueue = pacingTrialSeconds > 0 ? Array(Pacing.allCases.dropFirst()) : []
        var trialBest: (Pacing, Double)?
        var trialSum = 0.0, trialTicks = 0
        var trialEnds = Self.now() + pacingTrialSeconds + 1
        var trialResults: [String] = []
        // budget
        var tier = 0, overBudget = 0.0, underBudget = 0.0
        // the task
        var attempt: TaskAttempt?
        var playRecorder: PlayRecorder?
        var taskState: SimTaskState?
        var lastFolder: String?
        let skill = SkillPlayback()
        func stopSkill(_ reason: String) {
            guard skill.status.running else { return }
            skill.stop(reason)
            mirror.releaseSkill()
            lock.lock(); stats.skill = skill.status; lock.unlock()
        }
        func finishAttempt() {
            guard let a = attempt else { return }
            playRecorder?.finish(success: a.phase == .succeeded, seconds: a.elapsed, score: a.score, falls: a.falls, assistSeconds: mirror.assistSeconds, outcome: "\(a.phase)", count: a.count,
                                 extra: recordingExtra?(a, true))
            lastFolder = playRecorder?.folder.path
            playRecorder = nil
        }
        func save(_ reason: String) {
            guard let recordTo else { return }
            let report: [String: Any] = ["reason": reason, "sim_s": mirror.time, "seconds_since_standing_up": Self.now() - stoodAt, "tilt_deg": mirror.tilt(), "pelvis_z": mirror.basePosition().z,
                                         "contacts_when_it_began_to_lean": leanContacts, "contacts_now": mirror.contactPairs(), "copy_arms": lastControls.copyArms, "facing": lastControls.facing,
                                         "mode": String(describing: lastControls.mode), "view": String(describing: lastControls.view), "walking": mirror.robot.walkingPolicy,
                                         "command": [mirror.robot.cmd.x, mirror.robot.cmd.y, mirror.robot.cmd.z], "crouch_height": mirror.robot.height,
                                         "wrist_err_cm": [mirror.wristError(0) * 100, mirror.wristError(1) * 100], "tracked": mirror.lastTracked,
                                         "arm_q": mirror.armQ, "human_arm_m": mirror.map.g.humanArmM, "world": worldID, "robot": robotID, "assist": lastControls.assist, "take_t0": recorder.firstT ?? 0,
                                         "start": recorder.firstT.flatMap { first in snapshots.first { $0.t >= first } }.map { ["t": $0.t, "qpos": $0.qpos, "qvel": $0.qvel, "frame": $0.frame ?? []] as [String: Any] } ?? [:]]
            FlightRecorder.save(take: recorder.encoded(), report: report, in: recordTo, name: "\(Int(Date().timeIntervalSince1970))-\(reason)")
        }
        while true {
            lock.lock()
            let stay = running, isPaused = paused, reset = resetWanted, pacingNow = pacing, stopPlayback = skillStopWanted
            resetWanted = false
            skillStopWanted = false
            lock.unlock()
            if stopPlayback {
                controls.change { $0.startSkill = nil }
                stopSkill("Stopped")
            }
            if !stay {
                stopSkill("World closed")
                attempt?.abandon()
                finishAttempt()
                return
            }
            if reset || (fellAt.map { Self.now() - $0 > 3 } ?? false) {     // up again 3 s after a fall
                controls.change { $0.startSkill = nil }
                stopSkill("World reset")
                let afterFall = fellAt != nil
                if afterFall, let a = attempt, a.phase == .running {
                    // where it was going stays as it is: only the robot's stood up again, at the task's start or the first spawn
                } else if !afterFall {
                    attempt?.abandon()
                    finishAttempt()
                    attempt = nil
                    taskState = nil
                }
                if afterFall {
                    mirror.standAgain()
                } else {
                    mirror.reset()
                    mirror.map.forgetPerson()
                }
                mirror.settle()
                mirror.easeArmsIn()
                publish()
                fellAt = nil
                stoodAt = Self.now()
                if !afterFall { quickFalls = 0 }
                recorder.clear()
                leanContacts = []
                next = Self.now()
                lock.lock(); publishedFrame = nil; lock.unlock()
                computeSum = 0; computeMax = 0; prepareSum = 0; substepSum = 0; ticks = 0
                windowStart = next
                windowSim = mirror.time
                continue
            }
            if isPaused {
                lock.lock(); stats.skill = skill.status; lock.unlock()
                Thread.sleep(forTimeInterval: 0.02)
                next = Self.now()
                windowStart = next
                windowSim = mirror.time
                continue
            }
            let tick = Self.now()
            let given = input()
            if !given.headTracked { stopSkill("Head tracking lost") }
            let c = controls.take()
            lastControls = c
            if c.copyArms || c.mode != .stay || c.wave || c.comeHere || c.sendTo != nil || c.jump != nil || c.reanchor || c.startTask != nil || c.stopTask {
                stopSkill("Manual control")
            }
            if let program = c.startSkill {
                attempt?.abandon()
                finishAttempt()
                attempt = nil
                taskState = nil
                mirror.releaseSkill()
                recorder.clear()
                snapshots.removeAll()
                do {
                    guard given.head != nil, given.headTracked, !mirror.fell, !c.copyArms, c.mode == .stay,
                          c.startTask == nil, !c.stopTask, c.jump == nil, !c.reanchor, !c.wave,
                          !c.comeHere, c.sendTo == nil else { throw SkillError.invalid("Stand the robot up, keep head tracking on, and choose Stay with arm copying off.") }
                    try skill.start(program, targets: mirror.skillTargets())
                    mirror.prepareSkill()
                } catch {
                    skill.stop("Cannot play: \(error.localizedDescription)")
                    logMuJoCo("Skill refused: \(error.localizedDescription)")
                }
            }
            // one-shots that change the world
            if let j = c.jump {
                mirror.stand(x: j.x, y: j.y, yaw: j.yaw.isNaN ? mirror.robot.yaw(mirror.d) : j.yaw, floor: j.floor)   // no yaw given: as it was facing
                mirror.settle(seconds: 0.4)
                mirror.easeArmsIn()
                recorder.clear()
                next = Self.now()
                publish()
            }
            if let id = c.startTask, let world = mirror.worldInfo, let task = world.tasks.first(where: { $0.id == id }) {
                attempt?.abandon()
                finishAttempt()
                mirror.reset()
                if let s = task.spawn.flatMap({ n in world.spawns.first { $0.id == n } }) ?? world.spawns.first {
                    mirror.stand(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { world.floors[$0].z } ?? 0)
                }
                mirror.settle(seconds: 0.5)
                mirror.easeArmsIn()
                recorder.clear()
                quickFalls = 0
                next = Self.now()
                publish()
                let a = TaskAttempt(task: task)
                attempt = a
                taskState = SimTaskState(mirror)
                if let recordingsTo {
                    playRecorder = try? PlayRecorder(in: recordingsTo, world: worldID, task: task, taskJSON: taskJSON(task.id), robot: robotID, modelHash: modelHash, person: person, source: 0, sim: mirror,
                                                     extra: recordingExtra?(a, false))
                }
            }
            if c.stopTask {
                attempt?.abandon()
                finishAttempt()
            }
            if let head = given.head {
                if c.copyArms && !wasCopying { mirror.map.forgetPerson() }     // the heading it kept is from before they stopped
                wasCopying = c.copyArms
                if c.reanchor { mirror.placeHere(head: head) }
                // Scripted actions must never be exported as a person's demonstration.
                if !skill.status.running { recorder.add(t: mirror.time, head: head, hands: given.hands) }
                // the whole state every 10 s for the last 70: a fall's record starts its replay from where the robot really was, not a spawn
                if mirror.time - (snapshots.last?.t ?? -99) >= 10 {
                    let nq = Int(mirror.m.pointee.nq), nv = Int(mirror.m.pointee.nv)
                    snapshots.append((mirror.time, (0..<nq).map { mirror.d.pointee.qpos[$0] }, (0..<nv).map { mirror.d.pointee.qvel[$0] },
                                      mirror.frame.map { [$0.origin.x, $0.origin.y, $0.origin.z, $0.yaw] }))
                    snapshots.removeAll { mirror.time - $0.t > 70 }
                }
                if attempt?.phase == .running { playRecorder?.add(t: attempt?.elapsed ?? 0, sim: mirror, head: head, hands: given.hands) }
                let targets = skill.status.running ? skill.advance(dt: Humanoid.stepDt, observed: mirror.skillTargets().positions) : nil
                mirror.prepareTick(head: head, hands: given.hands, controls: c, skill: targets)
                if targets != nil, !skill.status.running { mirror.releaseSkill() }
                if mirror.frameVersion != seenVersion {
                    seenVersion = mirror.frameVersion
                    lock.lock(); publishedFrame = mirror.frame; publishedVersion = seenVersion; lock.unlock()
                }
                last.distanceToPerson = mirror.frame.map { f in
                    let p = f.fromARKit(V3(head[0], head[1], head[2]))
                    let b = mirror.basePosition()
                    return simd_length(SIMD2(p.x - b.x, p.y - b.y))
                } ?? 0
            } else {
                stopSkill("Head tracking lost")
                wasCopying = false
                mirror.prepareIdleTick()
            }
            var compute = Self.now() - tick
            prepareSum += compute
            if pacingNow == .burstRealtime {
                let s0 = Self.now()
                for _ in 0..<mirror.substeps { mirror.substep() }
                publish()
                let cost = Self.now() - s0
                compute += cost
                substepSum += cost
                next += dt * Double(mirror.substeps)
                Self.sleep(until: next)
            } else {
                for _ in 0..<mirror.substeps {
                    let s0 = Self.now()
                    mirror.substep()
                    publish()
                    let cost = Self.now() - s0
                    compute += cost
                    substepSum += cost
                    next += dt
                    Self.sleep(until: next)
                }
            }
            mirror.finishTick()
            if skill.status.running {
                skill.observe(wristErrorM: [mirror.wristError(0), mirror.wristError(1)], dt: Humanoid.stepDt)
                if !skill.status.running { mirror.releaseSkill() }
            }
            if var a = attempt, let st = taskState {
                let was = a.phase
                a.step(state: st, fell: mirror.fell, dt: Humanoid.stepDt)
                attempt = a
                if was == .running, a.phase != .running { finishAttempt() }
            }
            tap?(mirror, attempt)
            if mirror.divergences > 0 {
                logMuJoCo("the simulation diverged at \(mirror.time) s: reset")
                falls += 1
                lock.lock(); resetWanted = true; lock.unlock()
            }
            computeSum += compute
            computeMax = max(computeMax, compute)
            ticks += 1
            let behind = Self.now() - next
            if behind > 0.25 {
                stalls += 1
                stalledSeconds += behind
            } else if behind > 0.02 {
                late += 1
            }
            if behind > 0.1 {
                dropped += behind
                next = Self.now()
            }

            // Which pacing's cheapest, here. Stalls and the start of a world don't count against any.
            if !trialQueue.isEmpty || trialEnds > 0 {
                trialSum += compute
                trialTicks += 1
                if Self.now() >= trialEnds, trialEnds > 0 {
                    let mean = trialSum / Double(max(trialTicks, 1)) * 1e3
                    trialResults.append("\(pacingNow.rawValue) \(String(format: "%.2f", mean)) ms")
                    if trialBest == nil || mean < trialBest!.1 * 0.9 { trialBest = (pacingNow, mean) }
                    trialSum = 0; trialTicks = 0
                    if let n = trialQueue.first {
                        trialQueue.removeFirst()
                        use(n)
                        trialEnds = Self.now() + pacingTrialSeconds
                    } else {
                        use(trialBest?.0 ?? .spread)
                        logMuJoCo("pacing: \(trialResults.joined(separator: ", ")); keeping \(trialBest?.0.rawValue ?? "spread")")
                        trialEnds = 0
                    }
                }
            }

            // Over budget for a while: less work, and say so. Back up only after a long time well under.
            let budgetMs = 14.0
            let ms = compute * 1e3
            if ms > budgetMs, behind <= 0.25 { overBudget += Humanoid.stepDt; underBudget = 0 } else { overBudget = max(0, overBudget - Humanoid.stepDt / 4); underBudget += ms < budgetMs * 0.5 ? Humanoid.stepDt : 0 }
            if overBudget > 1, tier < 2 {
                tier += 1
                overBudget = 0
                underBudget = 0
                mirror.ik.iterations = tier == 1 ? 4 : 2
                logMuJoCo("tick \(String(format: "%.1f", ms)) ms: tier \(tier), IK iterations \(mirror.ik.iterations)")
            } else if underBudget > 20, tier > 0 {
                tier -= 1
                underBudget = 0
                mirror.ik.iterations = tier == 0 ? 8 : 4
            }

            let tiltNow = mirror.tilt()
            if tiltNow > 15 {
                if leanContacts.isEmpty { leanContacts = mirror.contactPairs() + ["(tilt \(Int(tiltNow)) at \(Int(mirror.time)) s)"] }
            } else {
                leanContacts = []
            }
            if tiltNow > 25, mirror.time - lastLeanSave > 30, !mirror.fell {
                lastLeanSave = mirror.time
                save("lean")
            }
            if mirror.fell, fellAt == nil {
                stopSkill("Robot fell")
                fellAt = Self.now()
                falls += 1
                attempt?.noteFall()
                save("fall")
                // Up again and straight over again, with the person's arms the same: the headset's first fall loop. After two in a row, the arms stop copying and it says why.
                quickFalls = Self.now() - stoodAt < 10 ? quickFalls + 1 : 0
                if quickFalls >= 2, c.copyArms {
                    controls.change { $0.copyArms = false }
                    armsStopped = true
                }
            }
            if ticks >= 12 {            // about four times a second
                let wall = Self.now() - windowStart
                last.tickComputeMs = computeSum / Double(ticks) * 1e3
                last.tickComputeMaxMs = computeMax * 1e3
                last.prepareMs = prepareSum / Double(ticks) * 1e3
                last.substepMs = substepSum / Double(ticks * mirror.substeps) * 1e3
                last.realtime = (mirror.time - windowSim) / max(wall, 1e-6)
                last.lateTicks = late
                last.droppedSeconds = dropped
                last.stalls = stalls
                last.stalledSeconds = stalledSeconds
                last.armsStopped = armsStopped
                last.simTime = mirror.time
                last.fell = mirror.fell
                last.falls = falls
                last.walking = mirror.robot.walkingPolicy
                last.seen = mirror.lastTracked
                last.wristErrorCm = [mirror.wristError(0) * 100, mirror.wristError(1) * 100]
                last.tiltDeg = tiltNow
                let vx = mirror.d.pointee.qvel[mirror.robot.rootV], vy = mirror.d.pointee.qvel[mirror.robot.rootV + 1]
                last.walkSpeed = (vx * vx + vy * vy).squareRoot()
                last.pushN = mirror.pushNewtons
                last.assistNm = mirror.assistNm
                last.assistSeconds = mirror.assistSeconds
                last.waving = mirror.waving
                last.arrived = mirror.arrived
                last.goingAlone = mirror.goingAlone
                last.routeRefused = mirror.routeRefused
                last.holding = [mirror.hands.heldName(0), mirror.hands.heldName(1)]
                last.grip = (0..<2).map { mirror.hands.state(mirror.d, side: $0).rawValue }
                last.pacing = pacingNow.rawValue
                last.tier = tier
                if let a = attempt {
                    last.taskID = a.task.id
                    last.taskTitle = a.task.title
                    last.taskPhase = a.phase
                    last.taskScore = a.score
                    last.taskElapsed = a.elapsed
                    last.taskSeconds = a.task.seconds
                    last.taskCounted = a.count.counted
                    last.taskProgress = a.task.progressWords(counted: a.count.counted, needed: a.count.needed)
                    last.taskNeeded = a.count.needed
                    last.taskFalls = a.falls
                } else {
                    last.taskID = nil
                }
                last.recordingFolder = lastFolder
                last.skill = skill.status
                lock.lock(); stats = last; lock.unlock()
                if Int(mirror.time) / 5 != Int(windowSim) / 5 { onReport?(last) }
                computeSum = 0; computeMax = 0; prepareSum = 0; substepSum = 0; ticks = 0
                windowStart = Self.now()
                windowSim = mirror.time
            }
        }
    }
}
