import Foundation
import simd

/// A world package, avp/worlds/FORMAT.md. Read-only: the app has no compiler, and everything here was built on the Mac.
struct WorldInfo: Decodable, Identifiable {
    struct Floor: Decodable { var z: Double; var height: Double }
    struct RoomInfo: Decodable { var id: String; var label: String; var kind: String; var polygon: [[Double]]; var floor: Int? }
    struct Spawn: Decodable, Identifiable { var id: String; var label: String; var x: Double; var y: Double; var yaw: Double; var floor: Int? }
    var format: Int
    var id: String
    var name: String
    var kind: String
    var floors: [Floor]
    var rooms: [RoomInfo]
    var spawns: [Spawn]
    var movables: [String]
    var loose: [String]?
    var tasks: [WorldTask]
}

/// A Task, by FORMAT.md and avp/training/tasks.py. The checks read a body's position, speed and whether a hand holds it, and nothing else.
struct WorldTask: Decodable, Identifiable {
    var id: String
    var title: String
    var room: String
    var spawn: String?
    var needs: [String]
    var seconds: Double
    var success: TaskSuccess

    /// Where things go, or what's to be cleared, for showing in the world.
    var regions: [TaskRegion] {
        func all(_ s: TaskSuccess) -> [TaskRegion] {
            switch s {
            case .leaf(_, _, let r, _): return [r]
            case .all(let parts): return parts.flatMap(all)
            }
        }
        return all(success)
    }
}

extension WorldTask {
    /// What counts, in a person's words, with how far they've got: for the task card. The rule is avp/training/tasks.py's, unchanged: cleared counts
    /// a thing outside its region and not held; moved_to and placed_in a thing inside, at rest (under 5 cm/s) and not held. It must hold for 1 s.
    func progressWords(counted: Int, needed: Int) -> String {
        func leaf(_ s: TaskSuccess) -> (type: String, bodies: [String])? {
            switch s {
            case .leaf(let type, let bodies, _, _): return (type, bodies)
            case .all(let parts): return parts.first.flatMap(leaf)
            }
        }
        guard let l = leaf(success) else { return "\(counted) of \(needed)" }
        let total = l.bodies.count
        let thing = l.bodies.first.map { n in n.trimmingCharacters(in: .decimalDigits) } ?? "thing"
        let plural = total == 1 ? thing : thing + "s"
        switch l.type {
        case "cleared":
            let spare = total - needed
            return "\(counted) of \(needed) \(plural) off it. Push them off the edge or into the sink" + (spare > 0 ? "; \(spare) may stay." : ".")
        case "placed_in", "moved_to":
            return total == 1 ? (counted == 1 ? "There. Let go and keep it still for a second." : "Put the \(thing) there and let go: it counts once it's still.")
                              : "\(counted) of \(needed) \(plural) there, let go and still."
        default:
            return "\(counted) of \(needed)"
        }
    }
}

struct TaskRegion: Decodable {
    var center: [Double]
    var half: [Double]
    /// Inclusive on the boundary.
    func contains(_ p: V3) -> Bool { abs(p.x - center[0]) <= half[0] && abs(p.y - center[1]) <= half[1] && abs(p.z - center[2]) <= half[2] }
}

indirect enum TaskSuccess: Decodable {
    case leaf(type: String, bodies: [String], region: TaskRegion, fraction: Double)
    case all([TaskSuccess])

    private enum Keys: String, CodingKey { case type, bodies, region, fraction, of }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: Keys.self)
        let type = try c.decode(String.self, forKey: .type)
        if type == "all" {
            self = .all(try c.decode([TaskSuccess].self, forKey: .of))
        } else {
            guard ["cleared", "placed_in", "moved_to", "covered"].contains(type) else {
                throw DecodingError.dataCorruptedError(forKey: .type, in: c, debugDescription: "success type \(type)")
            }
            self = .leaf(type: type, bodies: try c.decode([String].self, forKey: .bodies), region: try c.decode(TaskRegion.self, forKey: .region),
                         fraction: try c.decodeIfPresent(Double.self, forKey: .fraction) ?? 1)
        }
    }

    /// Every body a check reads.
    var bodies: [String] {
        switch self {
        case .leaf(_, let b, _, _): return b
        case .all(let parts): return parts.flatMap(\.bodies)
        }
    }
}

struct TaskCount: Equatable {
    var pass: Bool
    var counted: Int
    var needed: Int
    var total: Int
    /// 0...1 of the way to passing. A part that's passed doesn't lend its surplus to the rest.
    var progress: Double { needed == 0 ? 1 : min(1, Double(counted) / Double(needed)) }
}

protocol TaskState {
    func position(_ body: String) -> V3
    func speed(_ body: String) -> Double
    func held(_ body: String) -> Bool
}

enum TaskCheck {
    static let restSpeed = 0.05, successHoldS = 1.0, fallenZ = 0.45

    static func needed(_ n: Int, _ fraction: Double) -> Int { Int((fraction * Double(n) - 1e-9).rounded(.up)) }

    /// tasks.check, line for line; fixtures/checks.json holds it to that (g1sim-check tasks).
    static func check(_ success: TaskSuccess, _ state: TaskState) -> TaskCount {
        switch success {
        case .all(let parts):
            let counts = parts.map { check($0, state) }
            return TaskCount(pass: counts.allSatisfy(\.pass), counted: counts.map(\.counted).reduce(0, +), needed: counts.map(\.needed).reduce(0, +), total: counts.map(\.total).reduce(0, +))
        case .leaf(let type, let bodies, let region, let fraction):
            var n = 0
            for b in bodies {
                let inside = region.contains(state.position(b))
                switch type {
                case "cleared": if !inside && !state.held(b) { n += 1 }
                case "covered": if inside { n += 1 }
                default: if inside && state.speed(b) < restSpeed && !state.held(b) { n += 1 }
                }
            }
            let need = needed(bodies.count, fraction)
            return TaskCount(pass: n >= need, counted: n, needed: need, total: bodies.count)
        }
    }
}

/// One attempt: the check has to stay true for a second, on a robot that hasn't fallen, within the task's time.
struct TaskAttempt {
    enum Phase: Equatable { case running, succeeded, timedOut, abandoned }
    let task: WorldTask
    private(set) var phase = Phase.running
    private(set) var elapsed = 0.0
    private(set) var held = 0.0
    private(set) var count = TaskCount(pass: false, counted: 0, needed: 0, total: 0)
    private(set) var falls = 0

    init(task: WorldTask) { self.task = task }

    /// What the panel shows: 100 only when it has really succeeded.
    var score: Int {
        if phase == .succeeded { return 100 }
        return min(99, Int((count.progress * 100).rounded(.down)))
    }

    mutating func step(state: TaskState, fell: Bool, dt: Double) {
        guard phase == .running else { return }
        elapsed += dt
        count = TaskCheck.check(task.success, state)
        held = count.pass && !fell ? held + dt : 0
        if held >= TaskCheck.successHoldS {
            phase = .succeeded
        } else if elapsed >= task.seconds {
            phase = .timedOut
        }
    }

    mutating func noteFall() { falls += 1 }
    mutating func abandon() { if phase == .running { phase = .abandoned } }
}

/// What's in the app's bundle, or a folder on the Mac: robots/<id>/, worlds/<id>/.
struct AssetLibrary {
    let root: URL
    static let yourRoomID = "your_room"

    func robotFolder(_ id: String) -> URL { root.appendingPathComponent("robots/\(id)") }
    func worldFolder(_ id: String) -> URL { root.appendingPathComponent("worlds/\(id)") }

    private func folders(_ name: String) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent(name).path)) ?? []).filter { !$0.hasPrefix(".") && !$0.hasPrefix("_") }.sorted()
    }

    var robots: [RobotDefinition] {
        folders("robots").compactMap { try? RobotDefinition.load(robotFolder($0)) }
            .sorted { ($0.isMime ? 1 : 0, $0.id) < ($1.isMime ? 1 : 0, $1.id) }
    }

    var worlds: [WorldInfo] {
        folders("worlds").compactMap { id in
            try? JSONDecoder().decode(WorldInfo.self, from: Data(contentsOf: worldFolder(id).appendingPathComponent("world.json")))
        }
    }

    /// A world's task as its world.json has it, untouched, for recordings.
    func rawTask(world: String, id: String) -> Any? {
        guard let data = try? Data(contentsOf: worldFolder(world).appendingPathComponent("world.json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let tasks = json["tasks"] as? [[String: Any]] else { return nil }
        return tasks.first { $0["id"] as? String == id }
    }

    /// Why a robot can't do a task here, by task and robot, empty if it can: tools/task_reach.py's estimate. Nothing known is nothing to say.
    func reach(world: String) -> [String: [String: String]] {
        guard let data = try? Data(contentsOf: worldFolder(world).appendingPathComponent("physics/reach.json")) else { return [:] }
        return (try? JSONDecoder().decode([String: [String: String]].self, from: data)) ?? [:]
    }

    /// What's recorded with an attempt, so training data says what it came from.
    func modelHash(robot: String, world: String) -> String {
        guard world != Self.yourRoomID, let data = try? Data(contentsOf: worldFolder(world).appendingPathComponent("physics/\(robot).json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return "" }
        return json["hash"] as? String ?? ""
    }

    /// The model for this robot in this world: its physics/<robot>.mjb, or for Your Room the robot on an empty floor. nil if that pair hasn't been built.
    func model(robot: String, world: String) -> URL? {
        let url = world == Self.yourRoomID ? robotFolder(robot).appendingPathComponent("bare.mjb")
                                           : worldFolder(world).appendingPathComponent("physics/\(robot).mjb")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }
}
