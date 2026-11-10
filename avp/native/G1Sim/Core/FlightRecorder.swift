import Foundation

/// What the person did for the last minute, kept so that a fall can be run again on the Mac (g1sim-check fall). The timing log can say that it fell, not why: the headset's first fall loop could not be
/// reproduced from anything it left. A fall or a big lean writes Documents/falls/<when>.avp (avp/mac/wire.py's format, playable by replay) and .json (the contacts as it went over).
final class FlightRecorder {
    private struct Tick {
        let t: Double
        let head: [Float]
        let hands: [[Float]?]
        let tracked: [Bool]
    }

    static let capacity = 3000          // 60 s at 50 Hz, about 4.5 MB
    private var ring: [Tick] = []
    private var at = 0

    /// When the oldest tick kept was taken.
    var firstT: Double? { ring.isEmpty ? nil : (ring.count < Self.capacity ? ring[0].t : ring[at].t) }

    func clear() {
        ring.removeAll(keepingCapacity: true)
        at = 0
    }

    func add(t: Double, head: [Double], hands: [HandInput]) {
        let tick = Tick(t: t, head: head.map { Float($0) }, hands: hands.map { $0.pose?.joints.map { Float($0) } }, tracked: hands.map(\.tracked))
        if ring.count < Self.capacity {
            ring.append(tick)
        } else {
            ring[at] = tick
            at = (at + 1) % Self.capacity
        }
    }

    static func packet(kind: UInt8, source: UInt8 = 0, side: UInt8, tracked: Bool, seq: UInt32, t: Double, payload: Data) -> Data {
        var out = Data(capacity: 22 + payload.count)
        let length = UInt16(20 + payload.count)
        withUnsafeBytes(of: length.littleEndian) { out.append(contentsOf: $0) }
        out.append(contentsOf: [0x41, 0x56, 0x50, 0x31, kind, source, side, tracked ? 1 : 0])
        withUnsafeBytes(of: seq.littleEndian) { out.append(contentsOf: $0) }
        withUnsafeBytes(of: t.bitPattern.littleEndian) { out.append(contentsOf: $0) }
        out.append(payload)
        return out
    }

    static func floats(_ v: [Float]) -> Data {
        var out = Data(capacity: v.count * 4)
        for f in v { withUnsafeBytes(of: f.bitPattern.littleEndian) { out.append(contentsOf: $0) } }
        return out
    }

    /// As a tracks.avp. Tracking has already dropped any guessed forearm, so the mask says everything's real.
    func encoded() -> Data {
        var out = Data()
        var seq: UInt32 = 0
        let ordered = ring.count < Self.capacity ? ring : Array(ring[at...]) + Array(ring[..<at])
        for tick in ordered {
            seq += 1
            out.append(Self.packet(kind: 2, side: 255, tracked: true, seq: seq, t: tick.t, payload: Self.floats(tick.head)))
            for s in 0..<2 {
                guard let joints = tick.hands[s] else { continue }
                seq += 1
                var payload = Data()
                withUnsafeBytes(of: UInt32((1 << 27) - 1).littleEndian) { payload.append(contentsOf: $0) }
                payload.append(Self.floats(joints))
                out.append(Self.packet(kind: 1, side: UInt8(s), tracked: tick.tracked[s], seq: seq, t: tick.t, payload: payload))
            }
        }
        return out
    }

    static func save(take: Data, report: [String: Any], in directory: URL, name: String) {
        DispatchQueue.global(qos: .utility).async {
            let dir = directory.appendingPathComponent("falls")
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? take.write(to: dir.appendingPathComponent("\(name).avp"))
            if let json = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted]) {
                try? json.write(to: dir.appendingPathComponent("\(name).json"))
            }
            // the newest 20 is plenty: one take is up to 4.5 MB
            let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.creationDateKey])) ?? []
            let takes = files.filter { $0.pathExtension == "avp" }.sorted { $0.lastPathComponent > $1.lastPathComponent }
            for old in takes.dropFirst(20) {
                try? FileManager.default.removeItem(at: old)
                try? FileManager.default.removeItem(at: old.deletingPathExtension().appendingPathExtension("json"))
            }
        }
    }
}
