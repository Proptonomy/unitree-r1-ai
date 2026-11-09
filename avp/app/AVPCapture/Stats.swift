import Foundation
import simd

/// How well a hand has been seen lately: the numbers the first headset run is for.
struct SeenWindow {
    var seconds = 5.0
    private var rows: [(t: Double, seen: Bool)] = []

    mutating func add(t: Double, seen: Bool) {
        rows.append((t, seen))
        let cut = t - seconds
        if let first = rows.first, first.t < cut { rows.removeAll { $0.t < cut } }
    }

    /// 0...1 of the samples still in the window; nil before any sample, or when they have stopped coming.
    func fraction(now: Double) -> Double? {
        let live = rows.filter { $0.t >= now - seconds }
        guard !live.isEmpty else { return nil }
        return Double(live.filter(\.seen).count) / Double(live.count)
    }

    func longestHidden(now: Double) -> Double {
        var longest = 0.0, start: Double?
        for r in rows where r.t >= now - seconds {
            if r.seen { if let s = start { longest = max(longest, r.t - s) }; start = nil } else if start == nil { start = r.t }
        }
        if let s = start { longest = max(longest, now - s) }
        return longest
    }
}

/// Everything the capture space draws and the status reports, written on ARKit's tasks and read on the main actor.
final class LiveView: @unchecked Sendable {
    struct Hand {
        var points = [SIMD3<Float>]()
        var mask: UInt32 = 0
        var tracked = false
        var at = 0.0
    }

    private let lock = NSLock()
    private var hands = [Hand(), Hand()]
    private var seen = [SeenWindow(), SeenWindow()]
    private var ages = [Double]()
    private var robotPicture = RobotPicture()
    private var robotAt = 0.0

    func hand(side: Int, points: [SIMD3<Float>], mask: UInt32, tracked: Bool, t: Double, now: Double) {
        lock.withLock {
            hands[side] = Hand(points: points, mask: mask, tracked: tracked, at: now)
            seen[side].add(t: now, seen: tracked)
            if ages.count < 400 { ages.append((now - t) * 1000) }
        }
    }

    func robot(_ picture: RobotPicture, now: Double) {
        lock.withLock { robotPicture = picture; robotAt = now }
    }

    func handSnapshot(side: Int) -> Hand { lock.withLock { hands[side] } }

    func robotSnapshot() -> (RobotPicture, Double) { lock.withLock { (robotPicture, robotAt) } }

    func seenFraction(side: Int, now: Double) -> Double { lock.withLock { seen[side].fraction(now: now) ?? 0 } }

    func longestHidden(side: Int, now: Double) -> Double { lock.withLock { seen[side].longestHidden(now: now) } }

    /// The median of (now - the hand's timestamp) since the last call. Near zero says ARKit's timestamps and
    /// CACurrentMediaTime, which stamps the head, are one clock. Nothing else can show that they are.
    func takeHandAgeMs() -> Double? {
        lock.withLock {
            defer { ages.removeAll(keepingCapacity: true) }
            guard !ages.isEmpty else { return nil }
            return ages.sorted()[ages.count / 2]
        }
    }
}

/// Where a unit-height cylinder (RealityKit's lie along y) goes to join two points: middle, turn, length.
func stickPose(from a: SIMD3<Float>, to b: SIMD3<Float>) -> (mid: SIMD3<Float>, rotation: simd_quatf, length: Float) {
    let d = b - a
    let length = simd_length(d)
    guard length > 1e-6 else { return (a, simd_quatf(angle: 0, axis: [0, 1, 0]), 0) }
    return ((a + b) / 2, simd_quatf(from: [0, 1, 0], to: d / length), length)
}
