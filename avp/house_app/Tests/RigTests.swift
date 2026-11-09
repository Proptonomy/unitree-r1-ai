import simd
import XCTest
@testable import G1HouseLogic

final class RigTests: XCTestCase {
    private let head = SIMD3<Float>(0.7, 1.62, -0.4)

    private func assertNear(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ message: String = "", line: UInt = #line) {
        XCTAssertLessThan(simd_length(a - b), 1e-4, "\(a) vs \(b) \(message)", line: line)
    }

    func testEnteringPutsYouOnTheRightSpotLookingTheRightWay() {
        // Facing some real direction, start in the hall looking north (the plan's +y), standing on the real floor at -0.03.
        let forward = simd_normalize(SIMD3<Float>(0.6, -0.2, -0.8))
        let spot = Rig.housePoint(planX: 3.3, planY: 0.9)
        let rig = Rig.placing(head: head, forward: forward, floorY: -0.03, on: spot, planYaw: .pi / 2)
        // The spot is under the head, the house's floor on the real one.
        assertNear(rig.world(fromHouse: spot), SIMD3(head.x, -0.03, head.z))
        // North in the house is where the person looks.
        let north = rig.rotation.act(Rig.houseDirection(planYaw: .pi / 2))
        let level = simd_normalize(SIMD3(forward.x, 0, forward.z))
        assertNear(north, level)
    }

    func testRoundTrip() {
        let rig = Rig(yaw: 1.1, translation: SIMD3(0.3, -0.1, 2))
        let p = SIMD3<Float>(4, 1, -3)
        assertNear(rig.house(fromWorld: rig.world(fromHouse: p)), p)
    }

    func testATeleportBringsThePlaceUnderTheHeadAndKeepsTheTurn() {
        let rig = Rig.placing(head: head, forward: SIMD3(0, 0, -1), floorY: 0, on: Rig.housePoint(planX: 3.3, planY: 0.9), planYaw: .pi / 2)
        let target = Rig.housePoint(planX: 6.8, planY: 2.3)
        let moved = rig.moved(head: head, floorY: 0, on: target)
        XCTAssertEqual(moved.yaw, rig.yaw)
        assertNear(moved.world(fromHouse: target), SIMD3(head.x, 0, head.z))
    }

    func testRealWalkingAfterATeleportStillMovesYouOneToOne() {
        let rig = Rig.placing(head: head, forward: SIMD3(1, 0, 0), floorY: 0, on: Rig.housePoint(planX: 3.3, planY: 0.9), planYaw: .pi / 2)
        let moved = rig.moved(head: head, floorY: 0, on: Rig.housePoint(planX: 6.8, planY: 2.3))
        // One metre of real walking is a metre through the house, and the same way as before the jump.
        let step = SIMD3<Float>(1, 0, 0)
        let before = moved.house(fromWorld: head)
        let after = moved.house(fromWorld: head + step)
        XCTAssertEqual(simd_length(after - before), 1, accuracy: 1e-4)
        assertNear(after - before, rig.house(fromWorld: head + step) - rig.house(fromWorld: head))
    }

    func testTheLanding() {
        let rig = Rig.placing(head: head, forward: SIMD3(0, 0, -1), floorY: 0, on: Rig.housePoint(planX: 8.95, planY: 5.42, height: 1.87), planYaw: -.pi / 2)
        // The landing's top is at the person's real feet, so the house floor is 1.87 m below them.
        assertNear(rig.world(fromHouse: Rig.housePoint(planX: 8.95, planY: 5.42, height: 1.87)), SIMD3(head.x, 0, head.z))
        XCTAssertEqual(rig.world(fromHouse: Rig.housePoint(planX: 8.95, planY: 5.42)).y, -1.87, accuracy: 1e-4)
    }

    func testRefloorKeepsThePlace() {
        let rig = Rig.placing(head: head, forward: SIMD3(0, 0, -1), floorY: 0, on: Rig.housePoint(planX: 3.3, planY: 0.9), planYaw: .pi / 2)
        let r = rig.refloored(oldFloor: 0, newFloor: -0.05)
        let spot = Rig.housePoint(planX: 3.3, planY: 0.9)
        XCTAssertEqual(r.world(fromHouse: spot).y, -0.05, accuracy: 1e-4)
        XCTAssertEqual(r.world(fromHouse: spot).x, rig.world(fromHouse: spot).x, accuracy: 1e-4)
    }

    func testPlanAxes() {
        XCTAssertEqual(Rig.plan(Rig.housePoint(planX: 3, planY: 2, height: 1)), SIMD2(3, 2))
        let north = Rig.houseDirection(planYaw: .pi / 2)
        assertNear(north, SIMD3(0, 0, -1), "north is -z")
        assertNear(Rig.houseDirection(planYaw: 0), SIMD3(1, 0, 0), "east is +x")
    }

    func testRotationMatchesHeading() {
        // heading adds with yaw: the definition placing() relies on.
        let v = simd_normalize(SIMD3<Float>(0.3, 0, -0.9))
        let r = Rig(yaw: 0.7)
        let difference = Rig.heading(r.rotation.act(v)) - Rig.heading(v) - 0.7
        XCTAssertEqual(cos(difference), 1, accuracy: 1e-5, "the same angle, wrapped")
    }

    // The plan: two rooms, a wall between them with a door, a table in one.
    private let plan = Plan(
        footprint: Rect(x0: 0, x1: 10, y0: 0, y1: 5),
        walls: [Rect(x0: 4.95, x1: 5.05, y0: 0, y1: 2), Rect(x0: 4.95, x1: 5.05, y0: 3, y1: 5)],
        blockers: [Rect(x0: 7, x1: 8, y0: 1, y1: 2)],
        raised: [.init(rect: Rect(x0: 9, x1: 10, y0: 3, y1: 4), height: 1.5)],
        rooms: [("west", Rect(x0: 0, x1: 5, y0: 0, y1: 5)), ("east", Rect(x0: 5, x1: 10, y0: 0, y1: 5))])

    func testJumpsInTheOpen() {
        XCTAssertEqual(plan.decide(from: SIMD2(1, 1), target: SIMD2(3, 3)), .go(SIMD2(3, 3), height: 0))
    }

    func testNoJumpThroughAWall() {
        XCTAssertEqual(plan.decide(from: SIMD2(1, 1), target: SIMD2(8, 1)), .refused(.throughWall))
    }

    func testAJumpThroughTheDoor() {
        XCTAssertEqual(plan.decide(from: SIMD2(4, 2.5), target: SIMD2(6, 2.5)), .go(SIMD2(6, 2.5), height: 0))
    }

    func testNoJumpOutOfTheHouse() {
        XCTAssertEqual(plan.decide(from: SIMD2(1, 1), target: SIMD2(1, 7)), .refused(.outside))
    }

    func testIntoAWallIsRefused() {
        XCTAssertEqual(plan.decide(from: SIMD2(4, 1), target: SIMD2(5, 1)), .refused(.wall))
    }

    func testStandingInAWallYouCanStillLeave() {
        // Nobody stops a person walking through a virtual wall. They mustn't be stuck there.
        XCTAssertEqual(plan.decide(from: SIMD2(5, 1), target: SIMD2(7, 3)), .go(SIMD2(7, 3), height: 0))
    }

    func testFurnitureMovesTheSpotAside() {
        guard case let .go(p, _) = plan.decide(from: SIMD2(6, 1.5), target: SIMD2(7.05, 1.5)) else { return XCTFail("refused") }
        XCTAssertLessThanOrEqual(p.x, 7 - Plan.bodyRadius + 0.01)
    }

    func testTheMiddleOfBigFurnitureIsRefused() {
        var big = plan
        big.blockers = [Rect(x0: 6, x1: 9, y0: 0.2, y1: 3)]
        XCTAssertEqual(big.decide(from: SIMD2(5.5, 4), target: SIMD2(7.5, 1.5)), .refused(.furniture))
    }

    func testRaisedFloor() {
        XCTAssertEqual(plan.floorHeight(at: SIMD2(9.5, 3.5)), 1.5)
        XCTAssertEqual(plan.floorHeight(at: SIMD2(1, 1)), 0)
        XCTAssertEqual(plan.decide(from: SIMD2(9.5, 1), target: SIMD2(9.5, 3.5)), .go(SIMD2(9.5, 3.5), height: 1.5))
    }

    func testRooms() {
        XCTAssertEqual(plan.room(at: SIMD2(1, 1)), "west")
        XCTAssertEqual(plan.room(at: SIMD2(9, 1)), "east")
        XCTAssertNil(plan.room(at: SIMD2(20, 1)))
    }

    func testClearDistance() {
        XCTAssertEqual(plan.clearDistance(from: SIMD2(4.5, 1), along: SIMD2(1, 0), limit: 2), 0.45, accuracy: 0.05)
        XCTAssertEqual(plan.clearDistance(from: SIMD2(1, 1), along: SIMD2(1, 0), limit: 0.7), 0.7)
        XCTAssertEqual(plan.clearDistance(from: SIMD2(5, 1), along: SIMD2(1, 0), limit: 0.7), 0.7, "standing in the wall")
    }

    func testRectCrossing() {
        let r = Rect(x0: 1, x1: 2, y0: 1, y1: 2)
        XCTAssertTrue(r.crossed(from: SIMD2(0, 1.5), to: SIMD2(3, 1.5)))
        XCTAssertFalse(r.crossed(from: SIMD2(0, 0), to: SIMD2(3, 0)))
        XCTAssertFalse(r.crossed(from: SIMD2(0, 1.5), to: SIMD2(0.5, 1.5)), "stops short")
        XCTAssertTrue(r.crossed(from: SIMD2(1.5, 0), to: SIMD2(1.5, 3)), "vertical")
    }
}
