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
    private let meta: [String: Any]
    private let started = Date()
    private(set) var columns: [[String: Any]]
    private let rowFloats: Int

    /// row: the layout of frames.bin, as FORMAT.md lists it.
    init(in recordings: URL, world: String, task: String, robot: String, modelHash: String, person: String, sim: WorldSim) throws {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withFullDate, .withTime, .withTimeZone]
        let stamp = f.string(from: started).replacingOccurrences(of: ":", with: "")
        folder = recordings.appendingPathComponent("\(world)/\(task)/\(stamp)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: folder.appendingPathComponent("frames.bin").path, contents: nil)
        FileManager.default.createFile(atPath: folder.appendingPathComponent("input.avp").path, contents: nil)
        framesFile = try FileHandle(forWritingTo: folder.appendingPathComponent("frames.bin"))
        inputFile = try FileHandle(forWritingTo: folder.appendingPathComponent("input.avp"))
        let nq = Int(sim.m.pointee.nq), nv = Int(sim.m.pointee.nv)
        let armN = sim.armQ.map(\.count).reduce(0, +), handN = sim.robot.handTarget.map(\.count).reduce(0, +)
        var at = 0
        func col(_ name: String, _ n: Int) -> [String: Any] {
            defer { at += n }
            return ["name": name, "start": at, "count": n]
        }
        columns = [col("t", 1), col("qpos", nq), col("qvel", nv), col("arm_targets", armN), col("hand_targets", handN), col("base_cmd", 3), col("wrist_targets", 6), col("tracked", 2)]
        rowFloats = at
        meta = ["format": 1, "world": world, "task": task, "robot": robot, "model_hash": modelHash, "person": person,
                "app_version": Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "check", "rate_hz": 50, "columns": columns, "started": f.string(from: started)]
        writeMeta(extra: ["finished": false])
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
        for s in 0..<2 { for k in 0..<3 { row.append(Float(sim.wristGoal[s][k])) } }
        row.append(sim.lastTracked[0] ? 1 : 0); row.append(sim.lastTracked[1] ? 1 : 0)
        row.withUnsafeBytes { pendingFrames.append(contentsOf: $0) }
        rows += 1
        if let head {
            seq += 1
            pendingInput.append(FlightRecorder.packet(kind: 2, side: 255, tracked: true, seq: seq, t: t, payload: FlightRecorder.floats(head.map { Float($0) })))
            for s in 0..<2 {
                guard s < hands.count, let joints = hands[s].pose?.joints else { continue }
                seq += 1
                var payload = Data()
                withUnsafeBytes(of: UInt32((1 << 27) - 1).littleEndian) { payload.append(contentsOf: $0) }
                payload.append(FlightRecorder.floats(joints.map { Float($0) }))
                pendingInput.append(FlightRecorder.packet(kind: 1, side: UInt8(s), tracked: hands[s].tracked, seq: seq, t: t, payload: payload))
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
    func finish(success: Bool, seconds: Double, score: Int, falls: Int, assistSeconds: Double, outcome: String) {
        flush()
        queue.sync {
            try? framesFile?.close()
            try? inputFile?.close()
        }
        framesFile = nil
        inputFile = nil
        writeMeta(extra: ["finished": true, "success": success, "seconds": seconds, "score": score, "falls": falls, "rows": rows, "assist_seconds": assistSeconds, "outcome": outcome])
    }
}
