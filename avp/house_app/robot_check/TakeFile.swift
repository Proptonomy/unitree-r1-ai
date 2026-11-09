import Foundation

/// A tracks.avp take (avp/mac/wire.py's load) as a function of time (g1_live.Replay).
final class Take {
    private var times: [[Double]] = [[], [], []]         // left, right, head
    private var poses: [[[Double]]] = [[], [], []]
    private var tracked: [[Bool]] = [[], []]
    private var masks: [[UInt32]] = [[], []]
    let t0: Double
    let duration: Double

    init(path: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        var rows: [[(Double, [Double], Bool, UInt32)]] = [[], [], []]
        var at = 0
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            while at + 2 <= raw.count {
                let len = Int(raw.loadUnaligned(fromByteOffset: at, as: UInt16.self))
                at += 2
                guard at + len <= raw.count, len >= 20 else { break }
                defer { at += len }
                guard raw[at] == 0x41, raw[at + 1] == 0x56, raw[at + 2] == 0x50, raw[at + 3] == 0x31 else { continue }
                let kind = raw[at + 4], side = raw[at + 6], trackedByte = raw[at + 7]
                let t = raw.loadUnaligned(fromByteOffset: at + 12, as: Double.self)
                guard t.isFinite else { continue }
                if kind == 1, side < 2, len == 20 + 4 + 27 * 7 * 4 {
                    let mask = raw.loadUnaligned(fromByteOffset: at + 20, as: UInt32.self)
                    var j = [Double](repeating: 0, count: 27 * 7)
                    for i in 0..<(27 * 7) { j[i] = Double(raw.loadUnaligned(fromByteOffset: at + 24 + 4 * i, as: Float.self)) }
                    let s = Int(side)
                    // ARKit repeated a hand with its old time on reopening a capture space: not when it says
                    if let last = rows[s].last, t < last.0 - 1.0 { continue }
                    rows[s].append((t, j, trackedByte != 0, mask))
                } else if kind == 2, len == 20 + 28 {
                    var j = [Double](repeating: 0, count: 7)
                    for i in 0..<7 { j[i] = Double(raw.loadUnaligned(fromByteOffset: at + 20 + 4 * i, as: Float.self)) }
                    rows[2].append((t, j, trackedByte != 0, 0))
                }
            }
        }
        for s in 0..<3 {
            // stable, as Python's sort: same-time packets keep their order
            let sorted = rows[s].enumerated().sorted { ($0.element.0, $0.offset) < ($1.element.0, $1.offset) }.map(\.element)
            times[s] = sorted.map(\.0)
            poses[s] = sorted.map(\.1)
            if s < 2 {
                tracked[s] = sorted.map(\.2)
                masks[s] = sorted.map(\.3)
            }
        }
        let firsts = times.compactMap(\.first)
        let lasts = times.compactMap(\.last)
        t0 = firsts.min() ?? 0
        duration = (lasts.max() ?? 0) - t0
    }

    private func index(_ ts: [Double], _ now: Double) -> Int {
        var lo = 0, hi = ts.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if ts[mid] <= now { lo = mid + 1 } else { hi = mid }
        }
        return lo - 1
    }

    /// Nearest earlier sample of each stream. A hand older than 0.2 s is not seen now, even if its last packet said tracked.
    func at(_ t: Double) -> (head: [Double], hands: [HandInput]) {
        let now = t0 + t
        var hands = [HandInput]()
        for s in 0..<2 {
            let i = index(times[s], now)
            if i >= 0, now - times[s][i] < 0.2 {
                var pose = HandPose(joints: poses[s][i])
                pose.dropGuessedForearm(mask: masks[s][i])
                hands.append(HandInput(pose: pose, tracked: tracked[s][i]))
            } else {
                hands.append(HandInput(pose: nil, tracked: false))
            }
        }
        return (poses[2][max(0, index(times[2], now))], hands)
    }
}
