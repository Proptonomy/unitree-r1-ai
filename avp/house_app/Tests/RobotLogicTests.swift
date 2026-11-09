import Foundation
import simd
import XCTest
@testable import G1HouseLogic

final class RobotLogicTests: XCTestCase {
    /// A 10 x 6 m room at 2 cm with a wall across it at x = 5, and a 1 m door in it from y = 2.5 to 3.5.
    private func room() -> Clearance {
        let cell = 0.02, nx = 500, ny = 300
        func solid(_ x: Double, _ y: Double) -> Bool {
            if x < 0.1 || y < 0.1 || x > 9.9 || y > 5.9 { return true }
            return abs(x - 5) < 0.05 && !(y > 2.5 && y < 3.5)
        }
        var grid = [UInt16](repeating: 0, count: nx * ny)
        for i in 0..<nx {
            for j in 0..<ny {
                let x = (Double(i) + 0.5) * cell, y = (Double(j) + 0.5) * cell
                if solid(x, y) { continue }
                // the distance to the nearest wall, by hand: there are few of them
                var d = min(x - 0.1, 9.9 - x, y - 0.1, 5.9 - y)
                let toWall = abs(x - 5) - 0.05
                if y > 2.5 && y < 3.5 {
                    let corner = min(simd_length(SIMD2(toWall, y - 2.5)), simd_length(SIMD2(toWall, 3.5 - y)))
                    d = min(d, toWall > 0 ? corner : min(y - 2.5, 3.5 - y))
                } else {
                    d = min(d, toWall)
                }
                grid[i * ny + j] = UInt16(max(0, d) * 1000)
            }
        }
        return Clearance(lo: .zero, cell: cell, nx: nx, ny: ny, grid: grid)
    }

    func testClearanceReadsWalls() {
        let c = room()
        XCTAssertEqual(c.at(SIMD2(3, 1)), 0.9, accuracy: 0.03)
        XCTAssertEqual(c.at(SIMD2(5, 1)), 0, accuracy: 0.03)
        XCTAssertEqual(c.at(SIMD2(-5, 1)), 0, "outside the grid: no idea, so no room")
        XCTAssertEqual(c.at(SIMD2(.nan, 1)), 0)
    }

    func testReachStopsShortOfAWall() {
        let c = room()
        let p = c.reach(SIMD2(4, 1), SIMD2(6, 1), keep: 0.3)
        XCTAssertLessThan(p.x, 4.7)
        XCTAssertGreaterThan(p.x, 4.5)
    }

    func testReachSlidesAlongIt() {
        let c = room()
        let p = c.reach(SIMD2(4.6, 1), SIMD2(6, 2), keep: 0.3)
        XCTAssertGreaterThan(p.y, 1.8, "up along the wall, the way that's open")
    }

    func testARouteGoesThroughTheDoor() throws {
        let c = room()
        let path = try XCTUnwrap(c.route(from: SIMD2(2, 1), to: SIMD2(8, 1), keep: 0.36))
        var last = SIMD2<Double>(2, 1)
        var throughDoor = false
        for p in path {
            let n = Int(simd_length(p - last) / 0.02) + 1
            for i in 0...n {
                let q = last + (p - last) * Double(i) / Double(n)
                if abs(q.x - 5) < 0.1 {
                    XCTAssertGreaterThan(q.y, 2.5)
                    XCTAssertLessThan(q.y, 3.5)
                    throughDoor = true
                }
                if i > 0 { XCTAssertGreaterThan(c.at(q), 0.3, "\(q)") }
            }
            last = p
        }
        XCTAssertTrue(throughDoor)
        XCTAssertLessThan(simd_length(path.last! - SIMD2(8, 1)), 0.15)
    }

    func testNoRouteWhereThereIsNone() {
        let c = room()
        XCTAssertNil(c.route(from: SIMD2(2, 1), to: SIMD2(8, 1), keep: 0.6), "the door's too narrow for that")
    }

    /// A robot that does what it's told after a small lag: the walking law steering it.
    private func drive(_ w: HouseWalker, from start: SIMD2<Double>, yaw y0: Double, seconds: Double, person: (Double) -> SIMD2<Double>) -> (at: SIMD2<Double>, walked: Bool) {
        var at = start, yaw = y0, v = SIMD2<Double>(repeating: 0)
        let dt = 0.02
        var walked = false
        var t = 0.0
        while t < seconds {
            let p = person(t)
            let cmd = w.update(target: p, person: p, low: false, personYaw: 0, heading: 0, base: at, velocity: v, yaw: yaw, dt: dt)
            if w.walking { walked = true }
            let c = cos(yaw), s = sin(yaw)
            let want = SIMD2(c * cmd.x - s * cmd.y, s * cmd.x + c * cmd.y)
            v += (want - v) * min(1, dt / 0.15)
            at += v * dt
            yaw += cmd.z * dt
            t += dt
        }
        return (at, walked)
    }

    func testStandingStillStaysStill() {
        let r = drive(HouseWalker(clear: room()), from: SIMD2(3, 1), yaw: 0, seconds: 3) { _ in SIMD2(3.05, 1) }
        XCTAssertFalse(r.walked, "5 cm isn't a walk, or it would step on the spot all day")
    }

    func testItFollowsAPerson() {
        let r = drive(HouseWalker(clear: room()), from: SIMD2(2, 1), yaw: 0, seconds: 5) { t in SIMD2(2 + min(t, 2) * 0.8, 1) }
        XCTAssertTrue(r.walked)
        XCTAssertEqual(r.at.x, 3.6, accuracy: 0.15)
    }

    func testItStopsWhereThePersonWalksThroughAWall() {
        let r = drive(HouseWalker(clear: room()), from: SIMD2(4, 1), yaw: 0, seconds: 6) { t in SIMD2(4 + min(t, 3) * 0.8, 1) }
        XCTAssertLessThan(r.at.x, 4.75, "the person went on to 6.4: it stays clear of the wall")
    }

    func testChoresFromTheStart() {
        var check = ChoreCheck(bed: [0, 2, 0, 2], basket: [3, 3.5, 3, 3.5], counter: [5, 7, 5, 6], counterTop: 0.9, stairs: [8, 9, 2, 5])
        // A third of the sheet already hangs off.
        let sheet = (0..<9).map { SIMD3<Double>(Double($0 % 3) * 1.2, 0.5, 0.7) }
        let crumbs = [SIMD3<Double>(5.5, 5.5, 0.905), SIMD3<Double>(6, 5.5, 0.905)]
        check.remember(sheet: sheet, crumbs: crumbs)
        let start = check.state(sheet: sheet, pillow: SIMD3(1, 1, 0.8), pillowHeld: false, crumbs: crumbs, laundry: SIMD3(9, 1, 0.9), laundryHeld: false)
        XCTAssertEqual(start.sheetOff, 0, accuracy: 0.001, "untouched: nothing done, whatever hangs over the side")
        XCTAssertEqual(start.crumbsOff, 0)
        XCTAssertEqual(start.doneCount, 0)
        let off = sheet.map { $0 + SIMD3(0, 3, -0.5) }
        let end = check.state(sheet: off, pillow: SIMD3(3.2, 3.2, 0.3), pillowHeld: false, crumbs: crumbs.map { $0 + SIMD3(0.2, 0, 0) }, laundry: SIMD3(8.5, 3, 0.5), laundryHeld: false)
        XCTAssertTrue(end.sheetDone)
        XCTAssertTrue(end.pillowInBasket)
        XCTAssertTrue(end.crumbsDone)
        XCTAssertTrue(end.laundryOnStairs)
        XCTAssertEqual(end.doneCount, 4)
        let held = check.state(sheet: off, pillow: SIMD3(3.2, 3.2, 0.3), pillowHeld: true, crumbs: crumbs, laundry: SIMD3(8.5, 3, 0.5), laundryHeld: true)
        XCTAssertFalse(held.pillowInBasket, "carrying it over the basket isn't having put it in")
        XCTAssertFalse(held.laundryOnStairs)
        let crumbOnFloor = check.state(sheet: off, pillow: SIMD3(0, 0, 0), pillowHeld: false, crumbs: [SIMD3(5.5, 5.5, 0.1), crumbs[1]], laundry: .zero, laundryHeld: false)
        XCTAssertEqual(crumbOnFloor.crumbsOff, 1)
    }

    func testClothPassesThroughItsPointsAndFacesUp() {
        var c = ClothSurface(nx: 4, ny: 3, k: 3)
        let grid = (0..<12).map { i -> SIMD3<Float> in SIMD3(Float(i / 3), Float(i % 3), 0.7) }
        var out = [Float](repeating: 0, count: c.vertexCount * 6)
        out.withUnsafeMutableBufferPointer { c.evaluate(grid: grid, into: $0) }
        for i in 0..<4 {
            for j in 0..<3 {
                let at = (i * 3) * c.fineY + (j * 3)
                XCTAssertEqual(out[6 * at], grid[i * 3 + j].x, accuracy: 1e-4)
                XCTAssertEqual(out[6 * at + 1], grid[i * 3 + j].y, accuracy: 1e-4)
                XCTAssertEqual(out[6 * at + 2], 0.7, accuracy: 1e-4)
            }
        }
        XCTAssertEqual(c.vertexCount, 10 * 7)
        XCTAssertEqual(c.indices.count, 9 * 6 * 6)
        XCTAssertEqual(out[5], 1, accuracy: 1e-4, "a flat sheet's normal is up")
        XCTAssertTrue(c.indices.allSatisfy { Int($0) < c.vertexCount })
    }

    private var robotDir: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("G1House/Generated/Robot")
    }

    func testTheRealHousesRoutes() throws {
        let file = robotDir.appendingPathComponent("clearance.bin")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: file.path), "run export_house.py first")
        let c = try Clearance(data: Data(contentsOf: file))
        let hall = SIMD2<Double>(3.3, 0.9)
        for (name, to) in [("bedroom", SIMD2<Double>(1.7, 3.9)), ("bathroom", SIMD2<Double>(1.5, 1.1)), ("living room", SIMD2<Double>(5.5, 2.2)), ("kitchen", SIMD2<Double>(5.0, 5.7)), ("foot of the stairs", SIMD2<Double>(8.5, 1.5))] {
            let path = c.route(from: hall, to: to)
            XCTAssertNotNil(path, "no way from the hall to the \(name)")
        }
        XCTAssertNil(c.route(from: hall, to: SIMD2(30, 30)), "nowhere near the house")
    }

    func testTheRealMoversAsset() throws {
        let file = robotDir.appendingPathComponent("robot_render.g1h")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: file.path), "run export_house.py first")
        let a = try HouseAsset.load(file)
        XCTAssertTrue(a.meshes.allSatisfy { $0.group.body != nil }, "everything here hangs on a body")
        XCTAssertLessThan(a.header.triangles, 150_000)
        XCTAssertLessThan(a.meshes.count, 110, "draw calls")
        let meta = try JSONDecoder().decode(RobotMeta.self, from: Data(contentsOf: robotDir.appendingPathComponent("robot_meta.json")))
        XCTAssertEqual(Set(meta.sheetGrid.order).count, meta.sheetGrid.nx * meta.sheetGrid.ny)
    }
}
