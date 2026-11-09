import simd
import XCTest
@testable import G1HouseLogic

final class GridTests: XCTestCase {
    private func grid(_ triangles: [[SIMD3<Float>]]) -> ObstacleGrid {
        var verts: [SIMD3<Float>] = []
        var idx: [UInt32] = []
        for t in triangles {
            let k = UInt32(verts.count)
            verts += t
            idx += [k, k + 1, k + 2]
        }
        var g = ObstacleGrid()
        g.add(Rasterise.hits(vertices: verts, triangles: idx, transform: matrix_identity_float4x4))
        return g
    }

    /// A wall across the room at z, floor to 2.4 m, in two big triangles: its vertices are all far from where a head meets it.
    private func wall(z: Float) -> [[SIMD3<Float>]] {
        let a = SIMD3<Float>(-5, 0, z), b = SIMD3<Float>(5, 0, z), c = SIMD3<Float>(5, 2.4, z), d = SIMD3<Float>(-5, 2.4, z)
        return [[a, b, c], [a, c, d]]
    }

    private let band = (low: Float(0.25), high: Float(1.8))

    func testAWallOfLongTriangles() {
        let g = grid(wall(z: -1))
        let d = g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high)
        XCTAssertEqual(d, 1, accuracy: ObstacleGrid.cell + 0.01, "seen across its plain middle, where it has no vertices")
    }

    func testNearestCellIsTheEdgeNotTheCentre() {
        let g = grid(wall(z: -0.5))
        XCTAssertEqual(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), 0.5, accuracy: ObstacleGrid.cell + 0.01)
        XCTAssertLessThanOrEqual(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), 0.5 + 0.01, "never reads further than it is")
    }

    func testTheFloorIsNotAnObstacleButIsKnown() {
        let a = SIMD3<Float>(-3, 0.01, -3), b = SIMD3<Float>(3, 0.01, -3), c = SIMD3<Float>(3, 0.01, 3), d = SIMD3<Float>(-3, 0.01, 3)
        let g = grid([[a, b, c], [a, c, d]])
        XCTAssertEqual(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), .infinity)
        XCTAssertEqual(g.knownFraction(at: SIMD2(0, 0), below: 1.6), 1, accuracy: 0.01)
    }

    func testALowTableIsSeenFromAbove() {
        // A coffee table at knee height: the eye is far above it, the shin isn't.
        let a = SIMD3<Float>(-0.5, 0.4, -1.3), b = SIMD3<Float>(0.5, 0.4, -1.3), c = SIMD3<Float>(0.5, 0.4, -0.8), d = SIMD3<Float>(-0.5, 0.4, -0.8)
        let g = grid([[a, b, c], [a, c, d]])
        XCTAssertEqual(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), 0.8, accuracy: ObstacleGrid.cell + 0.01)
    }

    func testACeilingAndALampOverheadDontCount() {
        let a = SIMD3<Float>(-3, 2.5, -3), b = SIMD3<Float>(3, 2.5, -3), c = SIMD3<Float>(3, 2.5, 3), d = SIMD3<Float>(-3, 2.5, 3)
        let g = grid([[a, b, c], [a, c, d]])
        XCTAssertEqual(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), .infinity)
        XCTAssertEqual(g.knownFraction(at: SIMD2(0, 0), below: 1.6), 0, "and seeing the ceiling isn't having seen the floor")
    }

    func testAShelfAtHeadHeightCounts() {
        let a = SIMD3<Float>(-1, 1.7, -0.7), b = SIMD3<Float>(1, 1.7, -0.7), c = SIMD3<Float>(1, 1.7, -0.5), d = SIMD3<Float>(-1, 1.7, -0.5)
        let g = grid([[a, b, c], [a, c, d]])
        XCTAssertLessThan(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), 0.6)
    }

    func testOutsideTheGridIsNoIdea() {
        let g = ObstacleGrid()
        XCTAssertEqual(g.clearance(at: SIMD2(100, 0), low: band.low, high: band.high), 0, "the room shows")
        XCTAssertEqual(g.knownFraction(at: SIMD2(100, 0), below: 1.6), 0)
    }

    func testAnEmptyMapIsUnknownGround() {
        let g = ObstacleGrid()
        XCTAssertEqual(g.knownFraction(at: SIMD2(0, 0), below: 1.6), 0)
        XCTAssertEqual(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), .infinity, "which is why unseen ground is its own check")
    }

    func testAnAnchorRemovedTakesItsSurfaceWithIt() {
        var store = ObstacleStore()
        let id = UUID()
        let w = wall(z: -1)
        store.set(id, Rasterise.hits(vertices: w.flatMap { $0 }, triangles: [0, 1, 2, 3, 4, 5], transform: matrix_identity_float4x4))
        XCTAssertLessThan(store.grid().clearance(at: SIMD2(0, 0), low: band.low, high: band.high), 1.2)
        store.remove(id)
        XCTAssertEqual(store.grid().clearance(at: SIMD2(0, 0), low: band.low, high: band.high), .infinity)
    }

    func testAnAnchorUpdatedLosesItsOldSurface() {
        var store = ObstacleStore()
        let id = UUID()
        for z in [Float(-1), -1.5] {
            let w = wall(z: z)
            store.set(id, Rasterise.hits(vertices: w.flatMap { $0 }, triangles: [0, 1, 2, 3, 4, 5], transform: matrix_identity_float4x4))
        }
        XCTAssertEqual(store.grid().clearance(at: SIMD2(0, 0), low: band.low, high: band.high), 1.5, accuracy: ObstacleGrid.cell + 0.01)
    }

    func testAnchorTransformIsApplied() {
        var t = matrix_identity_float4x4
        t.columns.3 = SIMD4(0, 0, -1.2, 1)
        let w = wall(z: 0)
        var g = ObstacleGrid()
        g.add(Rasterise.hits(vertices: w.flatMap { $0 }, triangles: [0, 1, 2, 3, 4, 5], transform: t))
        XCTAssertEqual(g.clearance(at: SIMD2(0, 0), low: band.low, high: band.high), 1.2, accuracy: ObstacleGrid.cell + 0.01)
    }

    func testBadInputDoesntCrash() {
        var g = ObstacleGrid()
        g.add(Rasterise.hits(vertices: [SIMD3(.nan, 0, 0), SIMD3(1, .infinity, 0), SIMD3(1, 1, 1), SIMD3(1e30, 0, 0), SIMD3(-1e30, 0, 0), SIMD3(0, 1e30, 0)],
                             triangles: [0, 1, 2, 3, 4, 5, 99, 100, 101], transform: matrix_identity_float4x4))
        XCTAssertEqual(g.seenCells, 0)
        // A glitch in the head's position reads as no idea, and no idea shows the room.
        XCTAssertEqual(g.clearance(at: SIMD2(.nan, 0), low: 0.12, high: 1.8), 0)
        XCTAssertEqual(g.clearance(at: SIMD2(1e30, 0), low: 0.12, high: 1.8), 0)
        XCTAssertEqual(g.knownFraction(at: SIMD2(.nan, 0), below: 1.6), 0)
        _ = ObstacleGrid.band(low: .nan, high: .infinity)
    }

    func testBand() {
        XCTAssertEqual(ObstacleGrid.band(low: 2, high: 1), 0)
        XCTAssertEqual(ObstacleGrid.band(low: -100, high: 100), .max)
        XCTAssertNotEqual(ObstacleGrid.band(low: 0.12, high: 1.8) & ObstacleGrid.bit(y: 1)!, 0)
        XCTAssertEqual(ObstacleGrid.band(low: 0.12, high: 1.8) & ObstacleGrid.bit(y: 0.02)!, 0)
        // the rounding fault: 10-12 cm is under a 12 cm cutoff, and the bin holding it starts at 10
        XCTAssertEqual(ObstacleGrid.band(low: 0.12, high: 1.8) & ObstacleGrid.bit(y: 0.11)!, 0)
        XCTAssertEqual(ObstacleGrid.band(low: 0.25, high: 1.8) & ObstacleGrid.bit(y: 0.24)!, 0)
        XCTAssertNotEqual(ObstacleGrid.band(low: 0.25, high: 1.8) & ObstacleGrid.bit(y: 0.26)!, 0, "on a bin's edge: from there up")
        XCTAssertNotEqual(ObstacleGrid.band(low: 0.25, high: 1.8) & ObstacleGrid.bit(y: 1.82)!, 0, "the top bin holds the high end")
    }

    /// The whole path, as the frame loop runs it: triangles from "ARKit", the grid, the controller. A room with a wall, a table and floor; a person walks at the table and then the wall.
    func testWalkingARoomEndToEnd() {
        let floorA = SIMD3<Float>(-5, 0, -6), floorB = SIMD3<Float>(5, 0, -6), floorC = SIMD3<Float>(5, 0, 3), floorD = SIMD3<Float>(-5, 0, 3)
        let t0 = SIMD3<Float>(-0.5, 0.45, -3), t1 = SIMD3<Float>(0.5, 0.45, -3), t2 = SIMD3<Float>(0.5, 0.45, -2.5), t3 = SIMD3<Float>(-0.5, 0.45, -2.5)
        let g = grid([[floorA, floorB, floorC], [floorA, floorC, floorD], [t0, t1, t2], [t0, t2, t3]] + wall(z: -6))
        var c = SafetyController()
        var now = 50.0
        var head = SIMD3<Float>(0, 1.6, 0)
        func input(forward: SIMD3<Float>) -> SafetyInput {
            SafetyInput(now: now, sensorsRunning: true, tracked: true, head: head, headForward: forward, poseTime: now,
                        clearance: { g.clearance(at: $0, low: 0.25, high: head.y + 0.2) }, knownGround: { g.knownFraction(at: $0, below: head.y) }, scannedArea: g.seenArea)
        }
        for a in stride(from: Float(0), to: 2 * .pi, by: .pi / 8) { now += 0.1; _ = c.step(input(forward: SIMD3(sin(a), 0, -cos(a)))) }
        var out = c.step(input(forward: SIMD3(0, 0, -1)))
        for _ in 0..<300 { now += 1.0 / 90; out = c.step(input(forward: SIMD3(0, 0, -1))) }
        XCTAssertEqual(out.opacity, 1, accuracy: 0.001, "\(out.reason)")
        // Walk at 1 m/s towards the table's near edge at z = -2.5.
        var opacityAtTable: Float = 1
        while head.z > -2.2 {
            now += 1.0 / 90
            head.z -= 1.0 / 90
            out = c.step(input(forward: SIMD3(0, 0, -1)))
            if head.z < -2.1 { opacityAtTable = min(opacityAtTable, out.opacity) }
        }
        XCTAssertEqual(opacityAtTable, 0, accuracy: 0.001, "40 cm from a knee-high table, the eye far above it")
        XCTAssertEqual(out.reason, .nearSomething)
    }

    func testNearestSaysWhereAndHowHigh() {
        // A low box 0.3 m towards +x, from 0.2 m to 0.45 m up
        let a = SIMD3<Float>(0.3, 0.2, -0.1), b = SIMD3<Float>(0.3, 0.45, -0.1), c = SIMD3<Float>(0.3, 0.45, 0.1)
        let g = grid([[a, b, c]])
        let found = g.nearestBySector(at: SIMD2(0, 0), low: 0.12, high: 1.8).compactMap { $0 }
        XCTAssertFalse(found.isEmpty)
        let n = found.min { $0.distance < $1.distance }!
        XCTAssertEqual(n.distance, 0.3, accuracy: ObstacleGrid.cell + 0.01)
        XCTAssertGreaterThan(n.offset.x, 0.2)
        XCTAssertGreaterThanOrEqual(n.lowest, 0.15)
        XCTAssertLessThanOrEqual(n.highest, 0.55)
    }

    func testDirectionWords() {
        let f = SIMD3<Float>(0, 0, -1)     // looking towards -z: right is +x in RealityKit's axes
        XCTAssertEqual(Direction.words(offset: SIMD2(0, -1), forward: f), "in front of you")
        XCTAssertEqual(Direction.words(offset: SIMD2(0, 1), forward: f), "behind you")
        XCTAssertEqual(Direction.words(offset: SIMD2(1, 0), forward: f), "to your right")
        XCTAssertEqual(Direction.words(offset: SIMD2(-1, 0), forward: f), "to your left")
    }

    func testUnseenGroundOnTheWay() {
        // Floor seen only behind the person: walking on, the map runs out and the house goes.
        let a = SIMD3<Float>(-3, 0, -1), b = SIMD3<Float>(3, 0, -1), c2 = SIMD3<Float>(3, 0, 3), d = SIMD3<Float>(-3, 0, 3)
        let g = grid([[a, b, c2], [a, c2, d]])
        XCTAssertEqual(g.knownFraction(at: SIMD2(0, 0), below: 1.6), 1, accuracy: 0.01)
        XCTAssertLessThan(g.knownFraction(at: SIMD2(0, -1.7), below: 1.6), 0.1)
    }

    func testQueryCostIsFine() {
        var g = ObstacleGrid()
        g.add(Rasterise.hits(vertices: wall(z: -1).flatMap { $0 }, triangles: [0, 1, 2, 3, 4, 5], transform: matrix_identity_float4x4))
        measure {
            for i in 0..<100 { _ = g.clearance(at: SIMD2(Float(i) * 0.01, 0), low: 0.12, high: 1.8) }
        }
    }
}
