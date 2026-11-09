import Foundation
import simd

/// What the person is doing, asked for once per 20 ms tick on the simulation thread.
struct TickInput {
    var head: [Double]?             // px py pz qx qy qz qw, ARKit world
    var hands: [HandInput]
}

struct SimStats {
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
    var waving = false
}

/// The simulation on its own thread, in real time, nothing on the main thread. Python's step does ten physics substeps in one go; here they're spread over the 20 ms and
/// each one published, so a 90 Hz display sees motion at its own rate and not a robot that jumps at 50 Hz. Behind by more than 100 ms, it gives the time up and says so.
final class SimLoop: @unchecked Sendable {
    let mirror: Mirror
    let bodyCount: Int
    /// Called on the simulation thread. Must not block.
    var input: () -> TickInput = { TickInput(head: nil, hands: []) }
    let controls = SimControls()
    /// Where falls are written. nil: nowhere.
    var recordTo: URL?
    let recorder = FlightRecorder()
    /// Called every 5 s on the simulation thread, for the timing log.
    var onReport: ((SimStats) -> Void)?

    private let lock = NSLock()
    private var poses: [Float]
    private var poseSeq: UInt64 = 0
    private var stats = SimStats()
    private var paused = false
    private var resetWanted = false
    private var resetCount = 0
    private var thread: Thread?
    private var running = false
    private var publishedFrame: RoomFrame?
    private var publishedVersion = 0

    init(mirror: Mirror) {
        self.mirror = mirror
        bodyCount = Int(mirror.m.pointee.nbody)
        poses = [Float](repeating: 0, count: 7 * bodyCount)
    }

    func start() {
        lock.lock()
        guard !running else { lock.unlock(); return }
        running = true
        lock.unlock()
        let t = Thread { [self] in run() }
        t.name = "G1 simulation"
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

    /// Latest body poses, 7 floats each (x y z, qw qx qy qz) in MuJoCo's world. Returns false if nothing new since `seq`.
    func copyPoses(into out: inout [Float], since seq: inout UInt64) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if poseSeq == seq { return false }
        seq = poseSeq
        if out.count != poses.count { out = poses } else { out.withUnsafeMutableBufferPointer { o in poses.withUnsafeBufferPointer { p in o.baseAddress!.update(from: p.baseAddress!, count: p.count) } } }
        return true
    }

    private func publish() {
        let xpos = mirror.d.pointee.xpos!, xquat = mirror.d.pointee.xquat!
        lock.lock()
        poses.withUnsafeMutableBufferPointer { p in
            for b in 0..<bodyCount {
                p[7 * b] = Float(xpos[3 * b]); p[7 * b + 1] = Float(xpos[3 * b + 1]); p[7 * b + 2] = Float(xpos[3 * b + 2])
                p[7 * b + 3] = Float(xquat[4 * b]); p[7 * b + 4] = Float(xquat[4 * b + 1]); p[7 * b + 5] = Float(xquat[4 * b + 2]); p[7 * b + 6] = Float(xquat[4 * b + 3])
            }
        }
        poseSeq &+= 1
        lock.unlock()
    }

    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }

    private static func sleep(until t: Double) {
        let wait = t - now()
        if wait > 0.0002 { Thread.sleep(forTimeInterval: wait) }
    }

    private func run() {
        let dt = G1Robot.stepDt / Double(mirror.substeps)
        mirror.settle()
        publish()
        var next = Self.now()
        var computeSum = 0.0, computeMax = 0.0, prepareSum = 0.0, substepSum = 0.0, ticks = 0
        var windowStart = next, windowSim = mirror.time
        var fellAt: Double?
        var late = 0, dropped = 0.0, falls = 0
        var wasCopying = false
        var seenVersion = -1
        var stalls = 0, stalledSeconds = 0.0
        var stoodAt = Self.now(), quickFalls = 0
        var armsStopped = false
        var leanContacts: [String] = []
        var lastLeanSave = -100.0
        var lastControls = ControlState()
        func save(_ reason: String) {
            guard let recordTo else { return }
            let report: [String: Any] = ["reason": reason, "sim_s": mirror.time, "seconds_since_standing_up": Self.now() - stoodAt, "tilt_deg": mirror.tilt(), "pelvis_z": mirror.basePosition().z,
                                         "contacts_when_it_began_to_lean": leanContacts, "contacts_now": mirror.contactPairs(), "copy_arms": lastControls.copyArms, "facing": lastControls.facing,
                                         "mode": String(describing: lastControls.mode), "walking": mirror.robot.walkingPolicy, "command": [mirror.robot.cmd.x, mirror.robot.cmd.y, mirror.robot.cmd.z],
                                         "crouch_height": mirror.robot.height, "wrist_err_cm": [mirror.wristError(0) * 100, mirror.wristError(1) * 100], "tracked": mirror.lastTracked,
                                         "arm_q": mirror.armQ, "human_arm_m": mirror.map.g.humanArmM]
            FlightRecorder.save(take: recorder.encoded(), report: report, in: recordTo, name: "\(Int(Date().timeIntervalSince1970))-\(reason)")
        }
        var last = SimStats()
        while true {
            lock.lock()
            let stay = running, isPaused = paused, reset = resetWanted
            resetWanted = false
            lock.unlock()
            if !stay { return }
            if reset || (fellAt.map { Self.now() - $0 > 3 } ?? false) {     // up again 3 s after a fall
                let afterFall = fellAt != nil
                mirror.reset()
                mirror.map.forgetPerson()
                mirror.settle()
                mirror.easeArmsIn()
                publish()
                fellAt = nil
                stoodAt = Self.now()
                if !afterFall { quickFalls = 0 }
                recorder.clear()
                leanContacts = []
                next = Self.now()
                lock.lock(); resetCount += 1; publishedFrame = nil; lock.unlock()
                computeSum = 0; computeMax = 0; prepareSum = 0; substepSum = 0; ticks = 0
                windowStart = next
                windowSim = mirror.time
                continue
            }
            if isPaused {
                Thread.sleep(forTimeInterval: 0.02)
                next = Self.now()
                windowStart = next
                windowSim = mirror.time
                continue
            }
            let tick = Self.now()
            let given = input()
            let c = controls.take()
            lastControls = c
            if let head = given.head {
                if c.copyArms && !wasCopying { mirror.map.forgetPerson() }     // the heading it kept is from before they stopped
                wasCopying = c.copyArms
                recorder.add(t: mirror.time, head: head, hands: given.hands)
                mirror.prepareTick(head: head, hands: given.hands, controls: c)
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
                wasCopying = false
                mirror.prepareIdleTick()
            }
            var compute = Self.now() - tick
            prepareSum += compute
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
            mirror.finishTick()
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
                fellAt = Self.now()
                falls += 1
                save("fall")
                // Up again and straight over again, with the person's arms the same: the headset's first fall loop. After two in a row, the arms stop copying and it says why.
                quickFalls = Self.now() - stoodAt < 10 ? quickFalls + 1 : 0
                if quickFalls >= 2, c.copyArms {
                    controls.change { $0.copyArms = false }
                    armsStopped = true
                }
            }
            if ticks >= 25 {            // twice a second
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
                last.tiltDeg = mirror.tilt()
                let vx = mirror.d.pointee.qvel[mirror.robot.rootV], vy = mirror.d.pointee.qvel[mirror.robot.rootV + 1]
                last.walkSpeed = (vx * vx + vy * vy).squareRoot()
                last.walking = mirror.robot.walkingPolicy
                last.pushN = mirror.pushNewtons
                last.waving = mirror.waving
                lock.lock(); stats = last; lock.unlock()
                if Int(mirror.time) / 5 != Int(windowSim) / 5 { onReport?(last) }
                computeSum = 0; computeMax = 0; prepareSum = 0; substepSum = 0; ticks = 0
                windowStart = Self.now()
                windowSim = mirror.time
            }
        }
    }
}
