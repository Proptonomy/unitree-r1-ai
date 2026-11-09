import Foundation
import simd

struct RobotInput {
    var head: [Double]?
    var hands: [HandInput]
}

/// The simulation on its own thread in real time, as avp/native's SimLoop: the physics substeps spread over the 20 ms, each one published, so a 90 Hz display sees motion at its own rate.
final class RobotLoop: @unchecked Sendable {
    let sim: HouseRobot
    let bodyCount: Int
    var input: () -> RobotInput = { RobotInput(head: nil, hands: []) }
    var onReport: ((RobotStats) -> Void)?

    private let lock = NSLock()
    private var poses: [Float]
    private var sheet: [Float]
    private var seq: UInt64 = 0
    private var stats = RobotStats()
    private var controls = RobotControls()
    private var running = false
    private var paused = false
    private var thread: Thread?
    private var publishedFrame: RoomFrame?
    private var publishedVersion = 0

    init(sim: HouseRobot) {
        self.sim = sim
        bodyCount = Int(sim.m.pointee.nbody)
        poses = [Float](repeating: 0, count: 7 * bodyCount)
        sheet = [Float](repeating: 0, count: 3 * sim.sheetCount)
    }

    func start() {
        lock.lock()
        guard !running else { lock.unlock(); return }
        running = true
        lock.unlock()
        let t = Thread { [self] in run() }
        t.name = "G1 in the house"
        t.qualityOfService = .userInteractive
        t.stackSize = 8 << 20
        thread = t
        t.start()
    }

    func stop() {
        lock.lock(); running = false; lock.unlock()
    }

    func change(_ body: (inout RobotControls) -> Void) {
        lock.lock(); defer { lock.unlock() }
        body(&controls)
    }

    private func takeControls() -> RobotControls {
        lock.lock(); defer { lock.unlock() }
        let now = controls
        controls.jump = nil; controls.walkTo = nil; controls.reanchor = false; controls.cancelWalk = false; controls.reset = false
        return now
    }

    var currentStats: RobotStats {
        lock.lock(); defer { lock.unlock() }
        return stats
    }

    var currentFrame: (frame: RoomFrame?, version: Int) {
        lock.lock(); defer { lock.unlock() }
        return (publishedFrame, publishedVersion)
    }

    /// Latest body poses, 7 floats each (x y z, qw qx qy qz), and the sheet's points. False if nothing new since `since`.
    func copyState(poses out: inout [Float], sheet outSheet: inout [Float], since: inout UInt64) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if seq == since { return false }
        since = seq
        out = poses
        outSheet = sheet
        return true
    }

    private func publish() {
        let xpos = sim.d.pointee.xpos!, xquat = sim.d.pointee.xquat!, flex = sim.d.pointee.flexvert_xpos!
        lock.lock()
        poses.withUnsafeMutableBufferPointer { p in
            for b in 0..<bodyCount {
                p[7 * b] = Float(xpos[3 * b]); p[7 * b + 1] = Float(xpos[3 * b + 1]); p[7 * b + 2] = Float(xpos[3 * b + 2])
                p[7 * b + 3] = Float(xquat[4 * b]); p[7 * b + 4] = Float(xquat[4 * b + 1]); p[7 * b + 5] = Float(xquat[4 * b + 2]); p[7 * b + 6] = Float(xquat[4 * b + 3])
            }
        }
        for i in 0..<(3 * sim.sheetCount) { sheet[i] = Float(flex[3 * sim.sheetBodyAdr + i]) }
        seq &+= 1
        lock.unlock()
    }

    /// For the Mac's check, which runs the ticks itself.
    func publishNow() {
        publish()
        lock.lock(); publishedFrame = sim.frame; publishedVersion = sim.frameVersion; lock.unlock()
    }

    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }

    private static func sleep(until t: Double) {
        let wait = t - now()
        if wait > 0.0002 { Thread.sleep(forTimeInterval: wait) }
    }

    /// The tick itself, so the Mac's check can run it faster than real time. Returns what it cost.
    func tick(given: RobotInput, controls c: RobotControls, onSubstep: () -> Void = {}) {
        if let head = given.head {
            sim.prepareTick(head: head, hands: given.hands, controls: c)
        } else {
            sim.idleTick()
        }
        for _ in 0..<sim.substeps {
            sim.substep()
            onSubstep()
        }
        sim.finishTick()
    }

    private func run() {
        let dt = G1Robot.stepDt / Double(sim.substeps)
        sim.settle()
        publish()
        var next = Self.now()
        var computeSum = 0.0, computeMax = 0.0, ticks = 0
        var windowStart = next, windowSim = sim.time
        var fellAt: Double?
        var late = 0, falls = 0, diverged = 0
        var lastVersion = -1
        var reported = 0.0
        while true {
            lock.lock()
            let stay = running
            lock.unlock()
            if !stay { return }
            if let at = fellAt, Self.now() - at > 3 {       // up again 3 s after a fall
                sim.standUp()
                sim.settle(seconds: 0.4)
                publish()
                fellAt = nil
                next = Self.now()
            }
            let start = Self.now()
            let given = input()
            let c = takeControls()
            if let head = given.head {
                sim.prepareTick(head: head, hands: given.hands, controls: c)
                if sim.frameVersion != lastVersion {
                    lastVersion = sim.frameVersion
                    lock.lock(); publishedFrame = sim.frame; publishedVersion = lastVersion; lock.unlock()
                }
            } else {
                sim.idleTick()
            }
            var compute = Self.now() - start
            for _ in 0..<sim.substeps {
                let s0 = Self.now()
                sim.substep()
                publish()
                compute += Self.now() - s0
                next += dt
                Self.sleep(until: next)
            }
            sim.finishTick()
            if sim.divergences > 0 {
                logMuJoCo("the simulation diverged at \(sim.time) s: reset")
                diverged += 1
                falls += 1
                sim.reset()
                sim.settle()
                publish()
                next = Self.now()
            }
            computeSum += compute
            computeMax = max(computeMax, compute)
            ticks += 1
            let behind = Self.now() - next
            if behind > 0.02 { late += 1 }
            if behind > 0.1 { next = Self.now() }
            if sim.fell, fellAt == nil {
                fellAt = Self.now()
                falls += 1
            }
            if ticks >= 25 {        // twice a second
                var s = RobotStats()
                let wall = Self.now() - windowStart
                s.tickMs = computeSum / Double(ticks) * 1e3
                s.tickMaxMs = computeMax * 1e3
                s.realtime = (sim.time - windowSim) / max(wall, 1e-6)
                s.lateTicks = late
                s.falls = falls
                s.diverged = diverged
                s.fell = sim.fell
                s.walking = sim.walker.walking
                let vx = sim.d.pointee.qvel[sim.robot.rootV], vy = sim.d.pointee.qvel[sim.robot.rootV + 1]
                s.walkSpeed = (vx * vx + vy * vy).squareRoot()
                s.goingAlone = sim.goingAlone
                s.arrived = sim.arrived
                s.routeRefused = sim.routeRefused
                s.seen = sim.lastTracked
                s.holding = sim.hands.holding
                s.wristErrorCm = [sim.wristError(0) * 100, sim.wristError(1) * 100]
                s.chores = sim.chores()
                s.separation = sim.separation
                s.simTime = sim.time
                s.contacts = Int(sim.d.pointee.ncon)
                s.tiltDeg = sim.tilt()
                if let f = sim.frame, let head = given.head {
                    let p = f.fromARKit(V3(head[0], head[1], head[2]))
                    let b = sim.basePosition()
                    s.toPerson = simd_length(SIMD2(p.x - b.x, p.y - b.y))
                }
                lock.lock(); stats = s; lock.unlock()
                if sim.time - reported >= 5 {
                    reported = sim.time
                    onReport?(s)
                }
                computeSum = 0; computeMax = 0; ticks = 0
                windowStart = Self.now()
                windowSim = sim.time
            }
        }
    }
}
