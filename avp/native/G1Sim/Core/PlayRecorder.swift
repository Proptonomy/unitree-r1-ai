import Foundation
import simd

/// One attempt, as training data: avp/worlds/FORMAT.md's <recordings>/<world_id>/<task_id>/<utc>/ with meta.json, frames.bin and input.avp. Written as it goes, off the simulation thread, so a crash keeps what was recorded.
final class PlayRecorder {
    let folder: URL
    private let queue = DispatchQueue(label: "play-recorder", qos: .utility)
    private var framesFile: FileHandle?
    private var inputFile: FileHandle?
    private var pendingFrames = Data()
    private var pendingInput = Data()
    private var rows = 0
    private var seq: UInt32 = 0
    private var meta: [String: Any]
    private let started = Date()
    private(set) var columns: [String]
    private let heldNames: [String]
    private let source: UInt8
    private let rowFloats: Int

    /// The columns are avp/training/recording.py's column_names, so its reader and validator work on what a person records here.
    /// extra: what a game says this attempt was part of, kept as meta["game"] (GameTally.recordingExtra). nil: nothing, as before.
    init(in recordings: URL, world: String, task: WorldTask, taskJSON: Any?, robot: String, modelHash: String, person: String, source: UInt8, sim: WorldSim, extra: [String: Any]? = nil) throws {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withFullDate, .withTime, .withTimeZone]
        let stamp = f.string(from: started).replacingOccurrences(of: ":", with: "").replacingOccurrences(of: "-", with: "")
        folder = recordings.appendingPathComponent("\(world)/\(task.id)/\(stamp)_s0")
        self.source = source
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: folder.appendingPathComponent("frames.bin").path, contents: nil)
        FileManager.default.createFile(atPath: folder.appendingPathComponent("input.avp").path, contents: nil)
        framesFile = try FileHandle(forWritingTo: folder.appendingPathComponent("frames.bin"))
        inputFile = try FileHandle(forWritingTo: folder.appendingPathComponent("input.avp"))
        let nq = Int(sim.m.pointee.nq), nv = Int(sim.m.pointee.nv)
        let armN = sim.armQ.map(\.count).reduce(0, +), handN = sim.robot.handTarget.map(\.count).reduce(0, +)
        var names = ["t"]
        names += (0..<nq).map { "qpos[\($0)]" }
        names += (0..<nv).map { "qvel[\($0)]" }
        names += (0..<armN).map { "arm_target[\($0)]" }
        names += (0..<handN).map { "hand_target[\($0)]" }
        names += ["vx", "vy", "wz"].map { "base_cmd[\($0)]" }
        names.append("height")
        for s in sideNames { names += ["x", "y", "z", "qw", "qx", "qy", "qz"].map { "wrist_target.\(s).\($0)" } }
        names += ["closed.left", "closed.right", "crouch", "tracked.left", "tracked.right", "holding.left", "holding.right"]
        columns = names
        rowFloats = names.count
        heldNames = sim.hands.names + ["sheet", "nothing"]
        meta = ["format": 1, "world": world, "task": task.id, "robot": robot, "model_hash": modelHash, "person": person, "seed": 0, "rate_hz": 50, "nq": nq, "nv": nv,
                "app_version": "avp/native " + (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "check"), "columns": columns, "held_names": heldNames,
                "task_spec": taskJSON ?? ["id": task.id], "started": f.string(from: started), "note": "Robot World"]
        // How this differs from training's physics, in its Recorder's own keys (avp/training/scene.py): missing keys read as training's.
        meta["dyn"] = [String: Any]()
        meta["grip_reach"] = WorldHands.gripReach
        meta["grip_soft"] = 0.0
        meta["tool_hold"] = ["sponge": "weld", "brush": "weld"]
        if let tc = sim.robot.def.footTimeconst { meta["foot_timeconst"] = tc }
        self.sim = sim
        meta["realism"] = realism()
        if let extra { meta["game"] = extra }
        writeMeta(extra: ["finished": false, "success": false, "seconds": 0, "result": ["finished": false]])
    }

    private weak var sim: WorldSim?

    /// scene.REALISM_ALL's names for what was in force: grip limits, and no spring if the balance help stayed off throughout.
    private func realism() -> [String] {
        guard let sim else { return [] }
        var r: [String] = []
        if !sim.assistWasOn { r.append("spring_off") }
        if sim.hands.limits { r.append("grip_limits") }
        return r
    }

    private func writeMeta(extra: [String: Any]) {
        let merged = meta.merging(extra) { _, new in new }
        if let json = try? JSONSerialization.data(withJSONObject: merged, options: [.prettyPrinted, .sortedKeys]) {
            try? json.write(to: folder.appendingPathComponent("meta.json"))
        }
    }

    func add(t: Double, sim: WorldSim, head: [Double]?, hands: [HandInput]) {
        var row = [Float]()
        row.reserveCapacity(rowFloats)
        row.append(Float(t))
        let nq = Int(sim.m.pointee.nq), nv = Int(sim.m.pointee.nv)
        for i in 0..<nq { row.append(Float(sim.d.pointee.qpos[i])) }
        for i in 0..<nv { row.append(Float(sim.d.pointee.qvel[i])) }
        for s in sim.armQ { for v in s { row.append(Float(v)) } }
        for s in sim.robot.handTarget { for v in s { row.append(Float(v)) } }
        row.append(Float(sim.robot.cmd.x)); row.append(Float(sim.robot.cmd.y)); row.append(Float(sim.robot.cmd.z))
        row.append(Float(sim.robot.height))
        for s in 0..<2 {
            for k in 0..<3 { row.append(Float(sim.wristGoal[s][k])) }
            for k in 0..<4 { row.append(Float(sim.wristGoalQuat[s][k])) }
        }
        row.append(Float(sim.lastClosed[0])); row.append(Float(sim.lastClosed[1])); row.append(Float(sim.lastCrouch))
        row.append(sim.lastTracked[0] ? 1 : 0); row.append(sim.lastTracked[1] ? 1 : 0)
        for s in 0..<2 {
            let name = sim.hands.heldName(s)
            row.append(Float(name.flatMap { heldNames.firstIndex(of: $0) } ?? -1))
        }
        row.withUnsafeBytes { pendingFrames.append(contentsOf: $0) }
        rows += 1
        if let head {
            seq += 1
            pendingInput.append(FlightRecorder.packet(kind: 2, source: source, side: 255, tracked: true, seq: seq, t: t, payload: FlightRecorder.floats(head.map { Float($0) })))
            for s in 0..<2 {
                guard s < hands.count, let joints = hands[s].pose?.joints else { continue }
                seq += 1
                var payload = Data()
                withUnsafeBytes(of: UInt32((1 << 27) - 1).littleEndian) { payload.append(contentsOf: $0) }
                payload.append(FlightRecorder.floats(joints.map { Float($0) }))
                pendingInput.append(FlightRecorder.packet(kind: 1, source: source, side: UInt8(s), tracked: hands[s].tracked, seq: seq, t: t, payload: payload))
            }
        }
        if rows % 50 == 0 { flush() }
    }

    private func flush() {
        let frames = pendingFrames, input = pendingInput
        pendingFrames = Data()
        pendingInput = Data()
        queue.async { [framesFile, inputFile] in
            try? framesFile?.write(contentsOf: frames)
            try? inputFile?.write(contentsOf: input)
        }
    }

    /// Everything on disk when this returns.
    /// extra: the game's view of the attempt at its end, replacing what it gave at the start under meta["game"].
    func finish(success: Bool, seconds: Double, score: Int, falls: Int, assistSeconds: Double, outcome: String, count: TaskCount, extra: [String: Any]? = nil) {
        if let extra { meta["game"] = extra }
        meta["realism"] = realism()
        flush()
        queue.sync {
            try? framesFile?.close()
            try? inputFile?.close()
        }
        framesFile = nil
        inputFile = nil
        let result: [String: Any] = ["success": success, "outcome": outcome, "score": score, "falls": falls, "assist_seconds": assistSeconds, "counted": count.counted, "needed": count.needed, "total": count.total, "check_at_end": count.pass]
        writeMeta(extra: ["finished": true, "success": success, "seconds": Double(rows) * 0.02, "rows": rows, "assist_seconds": assistSeconds, "result": result])
    }
}
