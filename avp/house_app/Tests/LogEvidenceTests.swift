import simd
import XCTest
@testable import G1HouseLogic

/// The first real run on the headset, the log that had the owner turn the fade off (2026-11-09). What it held, per direction round the head: how near the nearest surface was and how high it reached.
/// Numbers only, no map. Each row is one moment of that walk, as `distance@low-high`.
final class LogEvidenceTests: XCTestCase {
    private typealias Hit = (d: Float, low: Float, high: Float)

    private func grid(_ sectors: [Hit?], head: SIMD2<Float>) -> ObstacleGrid {
        var g = ObstacleGrid()
        var hits: [CellHit] = []
        for (k, hit) in sectors.enumerated() {
            guard let hit else { continue }
            let a = (Float(k) + 0.5) / 8 * 2 * .pi
            // to the middle of the 8 cm cell that the reading's near edge belongs to
            let at = head + SIMD2(cos(a), sin(a)) * (hit.d + ObstacleGrid.cell / 2)
            guard let i = ObstacleGrid.index(x: at.x, z: at.y) else { continue }
            hits.append(CellHit(index: Int32(i), mask: ObstacleGrid.band(low: hit.low, high: hit.high - 0.01)))
        }
        g.add(hits)
        return g
    }

    private func clearance(_ s: [Hit?]) -> Float {
        grid(s, head: .zero).clearance(at: .zero, low: BodyBand.low(floorY: 0), high: BodyBand.high(head: 1.52))
    }

    // Walked into the open: everything near is a low bump. The log's clear 0.00.
    private let openFloor: [Hit?] = [(0.69, 0.10, 0.15), (0.51, 0.10, 0.15), (0.53, 1.50, 1.70), (0.84, 0.10, 1.70), (0.07, 0.10, 0.20), (0.00, 0.10, 0.20), (0.08, 0.10, 0.25), (0.12, 0.10, 0.20)]
    // The same walk, a few metres earlier.
    private let midRoom: [Hit?] = [(0.53, 0.10, 0.15), (0.35, 0.10, 0.15), (0.46, 1.50, 1.75), (0.63, 0.10, 1.75), (0.21, 0.10, 0.20), (0.16, 0.10, 0.20), (0.22, 0.10, 0.20), (0.44, 0.10, 0.80)]
    // At the start: a thin surface at 75-80 cm, 10 cm from the head. Real: a desk, or a table.
    private let atTheDesk: [Hit?] = [(0.22, 0.45, 0.50), (0.51, 0.10, 0.15), (0.54, 0.10, 0.15), (0.58, 0.10, 0.15), (0.20, 0.75, 0.80), (0.10, 0.75, 0.80), (0.10, 0.75, 0.80), (0.28, 0.70, 0.80)]

    func testTheOpenFloorNoLongerHidesTheHouse() {
        XCTAssertGreaterThanOrEqual(clearance(openFloor), 0.4, "the old cutoff read 0.00 here")
        XCTAssertGreaterThan(clearance(midRoom), 0.4, "and 0.16 here")
    }

    func testARealDeskStillDoes() {
        XCTAssertLessThan(clearance(atTheDesk), 0.2, "10 cm from a desk: the room shows")
    }

    func testWithTheOldCutoffItWas() {
        // What was wrong, kept as a check: at 12 cm, rounded down, the floor bumps counted
        let g = grid(openFloor, head: .zero)
        XCTAssertEqual(g.clearance(at: .zero, low: 0.10, high: 1.72), 0, accuracy: 0.02)
    }

    func testAPersonWalkingOffTheDeskGetsTheHouse() {
        // Through RoomGuard, as the app runs it.
        var guard_ = RoomGuard()
        var now = 10.0
        func read(_ s: [Hit?]) -> RoomReading {
            var g = grid(s, head: .zero)
            // the rest of the floor is known to the headset, 12 m² of it, as on the run
            var floor: [CellHit] = []
            for i in -24...24 {
                for j in -24...24 { if let k = ObstacleGrid.index(x: Float(i) * ObstacleGrid.cell, z: Float(j) * ObstacleGrid.cell) { floor.append(CellHit(index: Int32(k), mask: ObstacleGrid.bit(y: 0.02)!)) } }
            }
            g.add(floor)
            return RoomReading(head: SIMD3(0, 1.52, 0), forward: SIMD3(0, 0, -1), tracked: true, running: true, denied: false, failed: false, grid: g, floors: [])
        }
        var out = guard_.step(read(atTheDesk), wantsRoom: false, watchRoom: true, now: now)
        for _ in 0..<270 { now += 1.0 / 90; out = guard_.step(read(atTheDesk), wantsRoom: false, watchRoom: true, now: now) }
        XCTAssertEqual(out.opacity, 0)
        XCTAssertEqual(out.reason, .nearSomething)
        for _ in 0..<270 { now += 1.0 / 90; out = guard_.step(read(openFloor), wantsRoom: false, watchRoom: true, now: now) }
        XCTAssertGreaterThan(out.opacity, 0.3, "the log has something at 1.5-1.7 m high, 53 cm away: part faded, not gone. \(out.reason)")
        // The switch is the same path.
        out = guard_.step(read(atTheDesk), wantsRoom: false, watchRoom: false, now: now + 0.02)
        XCTAssertNotEqual(out.reason, .nearSomething)
    }

    func testTheWorldOffsetDoesNotReachTheFade() {
        // Be the robot lifts and moves the house under the person. The fade reads the real head and the real room, and takes no frame at all: this is what that promise is.
        let reading = RoomReading(head: SIMD3(0, 1.52, 0), forward: SIMD3(0, 0, -1), tracked: true, running: true, denied: false, failed: false, grid: grid(atTheDesk, head: .zero), floors: [])
        var a = RoomGuard(), b = RoomGuard()
        XCTAssertEqual(a.step(reading, wantsRoom: false, watchRoom: true, now: 1), b.step(reading, wantsRoom: false, watchRoom: true, now: 1))
    }
}
