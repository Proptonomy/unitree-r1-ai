import Foundation
import simd

/// The same version-1 JSON primitives as sim/teleop/skill_program.py.
/// Program ticks are 30 Hz, independent of the headset's 50 Hz control/display clocks.
struct SkillProgram: Codable, Equatable, Identifiable {
    struct Step: Codable, Equatable {
        let op: String
        let ticks: Int
        var side: String?
        var delta: [Double]?
        var seconds: Double { Double(ticks) / 30 }
        var label: String {
            switch op {
            case "move": return "Move \(side ?? "") hand"
            case "grip": return "Close \(side ?? "") hand"
            case "release": return "Release \(side ?? "") hand"
            default: return "Wait and observe"
            }
        }
    }
    let version: Int
    let name: String
    let steps: [Step]
    var id: String { name }
    var seconds: Double { steps.reduce(0) { $0 + $1.seconds } }

    static func load(_ data: Data) throws -> SkillProgram {
        guard data.count <= 65_536,
              let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              Set(object.keys) == Set(["version", "name", "steps"]),
              let rows = object["steps"] as? [[String: Any]] else { throw SkillError.invalid("Use a version-1 skill JSON file, at most 64 KB.") }
        for row in rows {
            let op = row["op"] as? String ?? ""
            var keys: Set<String> = ["op", "ticks"]
            if op != "wait" { keys.insert("side") }
            if op == "move" { keys.insert("delta") }
            guard Set(row.keys) == keys else { throw SkillError.invalid("A step contains missing or unsupported fields.") }
        }
        let program = try JSONDecoder().decode(Self.self, from: data)
        try program.validate()
        return program
    }

    func validate() throws {
        guard version == 1, !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, name.count <= 120,
              !steps.isEmpty, steps.count <= 100 else { throw SkillError.invalid("Invalid skill name, version or step count.") }
        var ticks = 0
        for step in steps {
            guard ["move", "grip", "release", "wait"].contains(step.op), step.ticks > 0, step.ticks <= 900 else { throw SkillError.invalid("Each step needs a supported action and 1–900 ticks.") }
            ticks += step.ticks
            guard ticks <= 900 else { throw SkillError.invalid("A skill may run for at most 30 seconds.") }
            if step.op != "wait", !["left", "right"].contains(step.side ?? "") { throw SkillError.invalid("Choose the left or right hand.") }
            if step.op == "wait", step.side != nil { throw SkillError.invalid("A wait has no hand selection.") }
            if step.op == "move" {
                guard let delta = step.delta, delta.count == 3, delta.allSatisfy(\.isFinite),
                      simd_length(V3(delta[0], delta[1], delta[2])) <= 0.25 else { throw SkillError.invalid("A hand move must be finite and at most 25 cm.") }
            } else if step.delta != nil { throw SkillError.invalid("Only a move can contain a delta.") }
        }
    }

    static let examples: [SkillProgram] = [
        SkillProgram(version: 1, name: "Lift and regrasp", steps: [
            .init(op: "release", ticks: 9, side: "left"),
            .init(op: "move", ticks: 30, side: "left", delta: [0, 0, 0.08]),
            .init(op: "grip", ticks: 15, side: "left"), .init(op: "wait", ticks: 15),
            .init(op: "release", ticks: 9, side: "left")]),
        SkillProgram(version: 1, name: "Two-handed tension", steps: [
            .init(op: "grip", ticks: 15, side: "left"), .init(op: "grip", ticks: 15, side: "right"),
            .init(op: "move", ticks: 30, side: "left", delta: [0, 0.06, 0.03]),
            .init(op: "move", ticks: 30, side: "right", delta: [0, -0.06, 0.03]),
            .init(op: "wait", ticks: 30), .init(op: "release", ticks: 9, side: "left"), .init(op: "release", ticks: 9, side: "right")]),
        SkillProgram(version: 1, name: "Short wipe pattern", steps: [
            .init(op: "move", ticks: 30, side: "right", delta: [0.10, 0, 0]),
            .init(op: "move", ticks: 30, side: "right", delta: [-0.10, 0.04, 0]),
            .init(op: "move", ticks: 30, side: "right", delta: [0.10, 0, 0]), .init(op: "wait", ticks: 15)])
    ]
}

enum SkillError: LocalizedError {
    case invalid(String)
    var errorDescription: String? { if case .invalid(let why) = self { return why }; return nil }
}

struct SkillPlaybackStatus {
    var name = ""
    var phase = "Ready"
    var step = 0
    var total = 0
    var elapsed = 0.0
    var duration = 0.0
    var running = false
    var detail = ""
}

struct SkillTargets {
    var positions: [V3]
    var rotations: [SIMD4<Double>]
    var closed: [Double]
}

/// State owned by the simulation thread. Targets go through the normal robot IK,
/// joint-speed/acceleration limits and grips; completion means playback, not task success.
final class SkillPlayback {
    private(set) var status = SkillPlaybackStatus()
    private var program: SkillProgram?
    private var targets: SkillTargets?
    private var origin = V3.zero
    private var stepTime = 0.0
    private var unreachableSeconds = 0.0

    func start(_ program: SkillProgram, targets: SkillTargets) throws {
        try program.validate()
        guard targets.positions.count == 2, targets.rotations.count == 2, targets.closed.count == 2,
              targets.positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
              targets.rotations.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && $0.w.isFinite && simd_length($0) > 0.001 }),
              targets.closed.allSatisfy({ $0.isFinite && (0...1).contains($0) }) else { throw SkillError.invalid("The robot's hands are not ready.") }
        self.program = program
        self.targets = targets
        origin = targets.positions[program.steps[0].side == "right" ? 1 : 0]
        stepTime = 0
        unreachableSeconds = 0
        status = SkillPlaybackStatus(name: program.name, phase: "Playing", step: 0, total: program.steps.count,
                                    elapsed: 0, duration: program.seconds, running: true, detail: program.steps[0].label)
    }

    func stop(_ reason: String = "Stopped") {
        status.running = false
        status.phase = reason
        status.detail = "Hands released. No task-success claim."
        targets?.closed = [0, 0]
    }

    /// A bounded recipe must not keep pulling at a world-space goal the robot
    /// cannot follow. This is a playback diagnostic, not a task evaluator.
    func observe(wristErrorM: [Double], dt: Double) {
        guard status.running else { return }
        guard wristErrorM.count == 2, wristErrorM.allSatisfy(\.isFinite), dt.isFinite, dt > 0 else {
            stop("Invalid wrist observation")
            return
        }
        unreachableSeconds = wristErrorM.max()! > 0.15 ? unreachableSeconds + min(dt, 0.1) : 0
        if unreachableSeconds >= 0.5 { stop("Stopped: wrist target out of reach") }
    }

    func advance(dt: Double, observed: [V3]? = nil) -> SkillTargets? {
        guard status.running, let program, var targets, dt.isFinite, dt > 0 else { return nil }
        var remaining = min(dt, 0.1)
        while remaining > 1e-10, status.running {
            let step = program.steps[status.step]
            let side = step.side == "right" ? 1 : 0
            let used = min(remaining, step.seconds - stepTime)
            stepTime += used
            status.elapsed += used
            remaining -= used
            switch step.op {
            case "move":
                let d = step.delta!
                targets.positions[side] = origin + V3(d[0], d[1], d[2]) * min(1, stepTime / step.seconds)
            case "grip": targets.closed[side] = 1
            case "release": targets.closed[side] = 0
            default: break
            }
            if stepTime + 1e-10 >= step.seconds {
                status.step += 1
                stepTime = 0
                if status.step == program.steps.count {
                    status.running = false
                    status.phase = "Playback complete"
                    status.detail = "Sequence finished; check the scene. This is not verified task success."
                    targets.closed = [0, 0]
                } else {
                    let nextSide = program.steps[status.step].side == "right" ? 1 : 0
                    origin = observed?.count == 2 ? observed![nextSide] : targets.positions[nextSide]
                    status.detail = program.steps[status.step].label
                }
            }
        }
        self.targets = targets
        return targets
    }
}
