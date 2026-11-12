import Foundation
import simd

/// Uses the app's actual Core sources and MuJoCo library. No headset or robot.
@main
enum SkillPlaybackCheck {
    static func require(_ condition: @autoclosure () -> Bool, _ message: String) {
        if !condition() { fatalError(message) }
    }

    static func main() throws {
        let initial = SkillTargets(positions: [.zero, V3(0, 1, 0)], rotations: [SIMD4(1, 0, 0, 0), SIMD4(1, 0, 0, 0)], closed: [0, 0])
        for p in SkillProgram.examples {
            let encoded = try JSONEncoder().encode(p)
            require(tryLoad(encoded) == p, "JSON round trip")
            let playback = SkillPlayback()
            try playback.start(p, targets: initial)
            var count = 0
            var final: SkillTargets?
            while playback.status.running {
                final = playback.advance(dt: 0.02)
                count += 1
                require(count <= 1501, "bounded native tick budget")
            }
            require(abs(playback.status.elapsed - p.seconds) < 1e-8, "30 Hz program durations at 50 Hz")
            require(abs(Double(count) * 0.02 - p.seconds) <= 0.020001, "duration must not accelerate with native control clock")
            require(final?.closed == [0, 0], "completion releases both grips")
        }
        let invalid = [
            #"{"version":true,"name":"x","steps":[{"op":"wait","ticks":1}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"wait","ticks":true}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"wait","ticks":901}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"wait","ticks":900},{"op":"wait","ticks":1}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"move","ticks":1,"side":"right","delta":[0.26,0,0]}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"move","ticks":1,"side":"right","delta":[true,0,0]}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"wait","ticks":1,"side":"left"}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"python","ticks":1,"side":"left"}]}"#,
            #"{"version":1,"name":"x","steps":[{"op":"wait","ticks":1}],"success":true}"#
        ]
        for json in invalid { require(tryLoad(Data(json.utf8)) == nil, "invalid JSON accepted: \(json)") }
        require(tryLoad(Data(repeating: 32, count: 65_537)) == nil, "oversized JSON accepted")
        let relative = SkillProgram(version: 1, name: "relative", steps: [
            .init(op: "wait", ticks: 3), .init(op: "move", ticks: 3, side: "left", delta: [0.1, 0, 0])])
        let relativePlayer = SkillPlayback()
        try relativePlayer.start(relative, targets: initial)
        _ = relativePlayer.advance(dt: 0.1, observed: [V3(0.2, 0, 0), .zero])
        let next = relativePlayer.advance(dt: 0.05)!
        require(abs(next.positions[0].x - 0.25) < 1e-9, "next primitive starts at achieved wrist")
        relativePlayer.stop()
        require(!relativePlayer.status.running && relativePlayer.advance(dt: 0.02) == nil, "stop must be terminal")
        try relativePlayer.start(SkillProgram.examples[1], targets: initial)
        for _ in 0..<24 { relativePlayer.observe(wristErrorM: [0.2, 0], dt: 0.02) }
        require(relativePlayer.status.running, "a brief wrist error should not stop playback")
        relativePlayer.observe(wristErrorM: [0.2, 0], dt: 0.02)
        require(!relativePlayer.status.running, "persistent unreachable targets must stop")
        let controls = SimControls()
        controls.change { $0.startSkill = relative }
        require(controls.take().startSkill != nil && controls.take().startSkill == nil, "play is a one-shot command")
        print("PASS: JSON bounds, duration resampling, achieved-position origins, releases and stop")

        guard CommandLine.arguments.count > 1 else { return }
        let library = AssetLibrary(root: URL(fileURLWithPath: CommandLine.arguments[1]))
        for robot in ["g1", "r1_air"] {
            let world = robot == "g1" ? "apartment" : AssetLibrary.yourRoomID
            guard let model = library.model(robot: robot, world: world) else { fatalError("\(world)/\(robot) assets missing") }
            let info = library.worlds.first(where: { $0.id == world })
            let sim = try WorldSim(model: model, robotFolder: library.robotFolder(robot), world: info)
            sim.armAccelLimit = WorldSim.gentleArmAccel
            sim.settle()
            var c = ControlState(copyArms: false, mode: .stay, assist: true)
            let head = [0.0, 1.6, 0, 0, 0, 0, 1]
            let hands = [HandInput(pose: nil, tracked: false), HandInput(pose: nil, tracked: false)]
            sim.prepareTick(head: head, hands: hands, controls: c)
            for p in SkillProgram.examples {
                let playback = SkillPlayback()
                try playback.start(p, targets: sim.skillTargets())
                sim.prepareSkill()
                var maxError = 0.0
                while playback.status.running {
                    let target = playback.advance(dt: Humanoid.stepDt, observed: sim.skillTargets().positions)
                    // R1 AIR's network handover seeds commands from its achieved
                    // joints, rather than the previous network's stale targets.
                    let before = sim.robot.armsLoco != nil && !sim.robot.onArmsNet
                        ? (0..<2).map { side in sim.robot.def.armMotors[side].map { sim.d.pointee.qpos[sim.robot.qadr[$0]] } }
                        : sim.armQ
                    sim.prepareTick(head: head, hands: hands, controls: c, skill: target)
                    for side in 0..<2 { for j in before[side].indices {
                        require(abs(sim.armQ[side][j] - before[side][j]) <= sim.armSpeedLimit * Humanoid.stepDt + 1e-9, "skill bypassed joint speed limit")
                    } }
                    for _ in 0..<sim.substeps { sim.substep() }
                    sim.finishTick()
                    maxError = max(maxError, sim.wristError(0), sim.wristError(1))
                    playback.observe(wristErrorM: [sim.wristError(0), sim.wristError(1)], dt: Humanoid.stepDt)
                    require(sim.divergences == 0, "physics diverged")
                    if sim.fell { playback.stop("Robot fell") }
                }
                sim.releaseSkill()
                require(sim.lastClosed == [0, 0] && sim.lastTracked == [false, false], "scripted hands must not be human tracking")
                print(String(format: "PHYSICS %@ / %@: %@, peak wrist error %.1f cm, assist %.2f s; task success unmeasured", robot, p.name, playback.status.phase, maxError * 100, sim.assistSeconds))
            }
            // Exercise the actual background loop's pause/stop and takeover path.
            sim.reset()
            let loop = SimLoop(mirror: sim)
            loop.pacingTrialSeconds = 0
            let tracking = CheckTracking()
            loop.input = { TickInput(head: head, hands: hands, headTracked: tracking.tracked) }
            c.startSkill = SkillProgram.examples[1]
            loop.controls.change { $0 = c }
            loop.start()
            try wait { loop.currentStats.skill.running }
            loop.setPaused(true)
            Thread.sleep(forTimeInterval: 0.08)
            let frozen = loop.currentStats.skill.elapsed
            loop.requestSkillStop()
            try wait { loop.currentStats.skill.phase == "Stopped" }
            require(loop.currentStats.skill.elapsed == frozen, "stop while paused advanced playback")
            loop.setPaused(false)
            loop.controls.change { $0.startSkill = SkillProgram.examples[1] }
            try wait { loop.currentStats.skill.running }
            loop.controls.change { $0.copyArms = true }
            try wait { loop.currentStats.skill.phase == "Manual control" }
            loop.controls.change { $0.copyArms = false; $0.startSkill = SkillProgram.examples[1] }
            try wait { loop.currentStats.skill.running }
            tracking.tracked = false
            try wait { loop.currentStats.skill.phase == "Head tracking lost" }
            tracking.tracked = true
            loop.controls.change { $0.startSkill = SkillProgram.examples[1] }
            try wait { loop.currentStats.skill.running }
            loop.requestReset()
            try wait { loop.currentStats.skill.phase == "World reset" }
            loop.stop()
            Thread.sleep(forTimeInterval: 0.08)
            print("PASS: \(robot) threaded pause/stop, manual takeover, tracking loss and reset")
        }
    }

    static func tryLoad(_ data: Data) -> SkillProgram? { try? SkillProgram.load(data) }
    static func wait(_ predicate: () -> Bool) throws {
        let deadline = Date().addingTimeInterval(5)
        while !predicate() {
            if Date() > deadline { throw SkillError.invalid("Timed out waiting for playback state") }
            Thread.sleep(forTimeInterval: 0.02)
        }
    }
}

private final class CheckTracking: @unchecked Sendable {
    private let lock = NSLock()
    private var value = true
    var tracked: Bool {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }
}
