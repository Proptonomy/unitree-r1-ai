import simd
import XCTest
@testable import G1HouseLogic

/// A person in a room, as the frame loop would feed the controller.
private struct Walk {
    var controller = SafetyController()
    var now = 100.0
    var head = SIMD3<Float>(0, 1.6, 0)
    var forward = SIMD3<Float>(0, 0, -1)
    var wallZ: Float? = nil          // a real wall across the room at this z, ahead
    var known: Float = 1
    var tracked = true
    var running = true
    var denied = false
    var failed = false
    var user = false
    var area: Float = 10
    var watchRoom = true

    func input(poseAge: Double = 0) -> SafetyInput {
        SafetyInput(now: now, sensorsRunning: running, permissionDenied: denied, sensorsFailed: failed, userWantsRoom: user, watchRoom: watchRoom, tracked: tracked,
                    head: head, headForward: forward, poseTime: now - poseAge,
                    clearance: { p in wallZ.map { abs(p.y - $0) } ?? .infinity }, knownGround: { _ in known }, scannedArea: area)
    }

    /// Stand still until the controller has settled.
    mutating func settle(_ seconds: Double = 3) -> SafetyOutput {
        var out = controller.step(input())
        var t = 0.0
        while t < seconds {
            now += 1.0 / 90
            t += 1.0 / 90
            out = controller.step(input())
        }
        return out
    }

    /// Look all round, then stand: the state in which the house can show.
    mutating func lookAround() {
        let saved = forward
        for a in stride(from: Float(0), to: 2 * .pi, by: .pi / 8) {
            forward = SIMD3(sin(a), 0, -cos(a))
            now += 0.1
            _ = controller.step(input())
        }
        forward = saved
        _ = settle()
    }
}

final class SafetyTests: XCTestCase {
    func testNothingShowsBeforeTheFirstGoodFrame() {
        var c = SafetyController()
        XCTAssertEqual(c.opacity, 0)
        var w = Walk()
        w.running = false
        let out = c.step(w.input())
        XCTAssertEqual(out.opacity, 0)
        XCTAssertEqual(out.reason, .notStarted)
        XCTAssertTrue(out.hidden)
    }

    func testTheRoomMustBeLookedAtFirst() {
        var w = Walk()
        let out = w.settle()
        XCTAssertEqual(out.opacity, 1, accuracy: 0.001, "the headset already knows 10 m² of this room: no need to look round")
        var v = Walk()
        v.area = 5
        XCTAssertEqual(v.settle().reason, .scanning, "5 m², looking one way: not yet")
        v.area = 0.5
        v.lookAround()
        XCTAssertEqual(v.controller.step(v.input()).reason, .scanning, "looked round but ARKit has seen almost nothing")
        var w2 = Walk()
        w2.area = 5
        w2.lookAround()
        XCTAssertEqual(w2.settle().opacity, 1, accuracy: 0.001, "a look around, and 5 m²")
        w.area = 10
        w.lookAround()
        XCTAssertEqual(w.settle().opacity, 1, accuracy: 0.001)
    }

    func testTheScanStaysDoneOnceDone() {
        var w = Walk()
        w.lookAround()
        XCTAssertTrue(w.controller.scanned)
        w.tracked = false
        _ = w.controller.step(w.input())
        w.tracked = true
        XCTAssertTrue(w.controller.scanned)
    }

    func testDistanceRampEndpoints() {
        let c = SafetyConfig()
        XCTAssertEqual(SafetyController.ramp(0.7, start: c.fadeStart, clear: c.clearAt), 1, accuracy: 1e-5)
        XCTAssertEqual(SafetyController.ramp(5, start: c.fadeStart, clear: c.clearAt), 1, accuracy: 1e-5)
        XCTAssertEqual(SafetyController.ramp(.infinity, start: c.fadeStart, clear: c.clearAt), 1)
        XCTAssertEqual(SafetyController.ramp(0.55, start: c.fadeStart, clear: c.clearAt), 0.5, accuracy: 1e-5)
        XCTAssertEqual(SafetyController.ramp(0.4, start: c.fadeStart, clear: c.clearAt), 0, accuracy: 1e-5)
        XCTAssertEqual(SafetyController.ramp(0, start: c.fadeStart, clear: c.clearAt), 0, accuracy: 1e-5)
        XCTAssertEqual(SafetyController.ramp(.nan, start: c.fadeStart, clear: c.clearAt), 0, "NaN is not far away")
    }

    func testStandingAtSeveralDistances() {
        for (distance, opacity) in [(Float(2), Float(1)), (0.7, 1), (0.55, 0.5), (0.4, 0), (0.1, 0)] {
            var w = Walk()
            w.lookAround()
            w.wallZ = -distance
            let out = w.settle(5)
            XCTAssertEqual(out.opacity, opacity, accuracy: 0.01, "at \(distance) m")
            if opacity < 1 { XCTAssertEqual(out.reason, .nearSomething) }
        }
    }

    func testWalkingIntoAWallTheRoomIsClearInTime() {
        // A brisk walk straight at a wall: at the required 40 cm the house must already be gone, not fading.
        for speed in [Float(0.5), 1.0, 1.4, 1.8] {
            var w = Walk()
            w.lookAround()
            w.wallZ = -4
            var opacityAtClearDistance: Float?
            var startedFadingAt: Float?
            while w.head.z > -3.9 {
                w.now += 1.0 / 90
                w.head.z -= speed / 90
                let out = w.controller.step(w.input())
                let gap = abs(w.head.z - -4)
                if startedFadingAt == nil && out.opacity < 0.99 { startedFadingAt = gap }
                if gap <= 0.4 && opacityAtClearDistance == nil { opacityAtClearDistance = out.opacity }
            }
            XCTAssertEqual(opacityAtClearDistance ?? 1, 0, accuracy: 0.001, "\(speed) m/s, still \(opacityAtClearDistance ?? 1) at 0.4 m")
            XCTAssertGreaterThanOrEqual(startedFadingAt ?? 0, 0.69, "\(speed) m/s began fading only at \(startedFadingAt ?? 0)")
        }
    }

    func testTheHouseComesBackSlowly() {
        var w = Walk()
        w.lookAround()
        w.wallZ = -0.3
        XCTAssertEqual(w.settle(1).opacity, 0, accuracy: 0.001)
        w.wallZ = -3
        w.now += 1.0 / 90
        var out = w.controller.step(w.input())
        XCTAssertLessThan(out.opacity, 0.05)
        for _ in 0..<45 { w.now += 1.0 / 90; out = w.controller.step(w.input()) }
        XCTAssertLessThan(out.opacity, 0.5, "half a second on, still mostly the room")
        for _ in 0..<135 { w.now += 1.0 / 90; out = w.controller.step(w.input()) }
        XCTAssertEqual(out.opacity, 1, accuracy: 0.001)
    }

    func testFastMovementFades() {
        var w = Walk()
        w.lookAround()
        var out = w.controller.step(w.input())
        for _ in 0..<180 {         // a brisk walk: stays up
            w.now += 1.0 / 90
            w.head.z -= 1.2 / 90
            out = w.controller.step(w.input())
        }
        XCTAssertEqual(out.opacity, 1, accuracy: 0.01)
        for _ in 0..<90 {          // a run
            w.now += 1.0 / 90
            w.head.z -= 2.5 / 90
            out = w.controller.step(w.input())
        }
        XCTAssertEqual(out.opacity, 0, accuracy: 0.001)
        XCTAssertEqual(out.reason, .movingFast)
    }

    func testHeadNodsAreNotRunning() {
        var w = Walk()
        w.lookAround()
        var out = w.controller.step(w.input())
        for i in 0..<270 {     // a 2 cm level bob at 3 Hz, about what a nod does to the head
            w.now += 1.0 / 90
            w.head.z = 0.02 * sin(Float(i) / 90 * 2 * .pi * 3)
            out = w.controller.step(w.input())
        }
        XCTAssertEqual(out.opacity, 1, accuracy: 0.01)
    }

    func testBackingUpFades() {
        var w = Walk()
        w.lookAround()
        var out = w.controller.step(w.input())
        for _ in 0..<90 {
            w.now += 1.0 / 90
            w.head.z += 1.0 / 90       // looks towards -z, moves towards +z
            out = w.controller.step(w.input())
        }
        XCTAssertEqual(out.opacity, 0, accuracy: 0.001)
        XCTAssertEqual(out.reason, .backingUp)
    }

    func testSlowBackStepIsAllowed() {
        var w = Walk()
        w.lookAround()
        var out = w.controller.step(w.input())
        for _ in 0..<90 {
            w.now += 1.0 / 90
            w.head.z += 0.3 / 90
            out = w.controller.step(w.input())
        }
        XCTAssertEqual(out.opacity, 1, accuracy: 0.01)
    }

    func testTrackingLostIsTheRoomAtOnce() {
        var w = Walk()
        w.lookAround()
        XCTAssertEqual(w.controller.opacity, 1, accuracy: 0.001)
        w.tracked = false
        w.now += 1.0 / 90
        let out = w.controller.step(w.input())
        XCTAssertEqual(out.opacity, 0, "one frame, no ramp")
        XCTAssertEqual(out.reason, .trackingLost)
    }

    func testAMissingPoseIsTrackingLost() {
        var w = Walk()
        w.lookAround()
        var input = w.input()
        input.head = nil
        XCTAssertEqual(w.controller.step(input).reason, .trackingLost)
    }

    func testANonFinitePoseIsTrackingLost() {
        var w = Walk()
        w.lookAround()
        w.head.x = .nan
        w.now += 0.01
        let out = w.controller.step(w.input())
        XCTAssertEqual(out.opacity, 0)
        XCTAssertEqual(out.reason, .trackingLost)
    }

    func testAStalePoseIsTrackingLost() {
        var w = Walk()
        w.lookAround()
        w.now += 0.01
        let out = w.controller.step(w.input(poseAge: 0.5))
        XCTAssertEqual(out.opacity, 0)
        XCTAssertEqual(out.reason, .trackingLost)
    }

    func testAFrameGapIsTrackingLost() {
        var w = Walk()
        w.lookAround()
        w.now += 1
        let out = w.controller.step(w.input())
        XCTAssertEqual(out.opacity, 0)
        XCTAssertEqual(out.reason, .trackingLost)
    }

    func testAfterAFailureTheHouseWaits() {
        var w = Walk()
        w.lookAround()
        w.tracked = false
        w.now += 0.01
        _ = w.controller.step(w.input())
        w.tracked = true
        var out = w.controller.step(w.input())
        XCTAssertEqual(out.reason, .holding)
        XCTAssertEqual(out.opacity, 0)
        out = w.settle(1)
        XCTAssertEqual(out.opacity, 0, "still within the hold")
        out = w.settle(3)
        XCTAssertEqual(out.opacity, 1, accuracy: 0.001)
    }

    func testPermissionDeniedAndARKitFailureShowTheRoom() {
        var w = Walk()
        w.lookAround()
        w.denied = true
        var out = w.controller.step(w.input())
        XCTAssertEqual(out.opacity, 0)
        XCTAssertEqual(out.reason, .permissionDenied)
        var v = Walk()
        v.lookAround()
        v.failed = true
        v.running = false
        out = v.controller.step(v.input())
        XCTAssertEqual(out.opacity, 0)
        XCTAssertEqual(out.reason, .sensorsFailed)
    }

    func testShowMyRoom() {
        var w = Walk()
        w.lookAround()
        w.user = true
        w.now += 0.2
        let out = w.controller.step(w.input())
        XCTAssertEqual(out.opacity, 0, accuracy: 0.001, "a fifth of a second")
        XCTAssertEqual(out.reason, .userAsked)
        XCTAssertEqual(w.settle().opacity, 0)
        w.user = false
        XCTAssertEqual(w.settle().opacity, 1, accuracy: 0.001)
    }

    func testUnseenGroundFades() {
        var w = Walk()
        w.lookAround()
        w.known = 0.1
        let out = w.settle(1)
        XCTAssertEqual(out.opacity, 0, accuracy: 0.001)
        XCTAssertEqual(out.reason, .unseenGround)
    }

    func testANaNMapIsNotClear() {
        var w = Walk()
        w.lookAround()
        var input = w.input()
        input.clearance = { _ in .nan }
        w.now += 0.5
        input.now = w.now
        input.poseTime = w.now
        XCTAssertEqual(w.controller.step(input).target, 0)
    }

    func testTheWorstReasonWins() {
        var w = Walk()
        w.lookAround()
        w.wallZ = -0.3
        w.user = true
        let out = w.settle(1)
        XCTAssertEqual(out.target, 0)
        XCTAssertTrue(out.reason == .userAsked || out.reason == .nearSomething)
    }

    func testLookingStraightDownIsNotAFailure() {
        var w = Walk()
        w.lookAround()
        w.forward = SIMD3(0, -1, 0)
        let out = w.settle(1)
        XCTAssertEqual(out.opacity, 1, accuracy: 0.01)
    }

    func testWithTheRoomWatchOffTheHouseShows() {
        var w = Walk()
        w.watchRoom = false
        w.wallZ = -0.2
        w.known = 0
        w.area = 0
        XCTAssertEqual(w.settle(4).opacity, 1, accuracy: 0.001, "no look-round, a wall at 20 cm, ground unseen")
        // What stays: asking for the room, and lost tracking.
        w.user = true
        XCTAssertEqual(w.settle(1).opacity, 0, accuracy: 0.001)
        w.user = false
        XCTAssertEqual(w.settle(3).opacity, 1, accuracy: 0.001)
        w.tracked = false
        w.now += 0.01
        XCTAssertEqual(w.controller.step(w.input()).opacity, 0)
    }

    func testTheRoomWatchComesBackOn() {
        var w = Walk()
        w.watchRoom = false
        w.wallZ = -0.2
        _ = w.settle(4)
        w.watchRoom = true
        XCTAssertEqual(w.settle(1).opacity, 0, accuracy: 0.001)
    }

    func testTeleportFade() {
        var f = TeleportFade()
        XCTAssertEqual(f.step(now: 0).multiplier, 1)
        f.begin(now: 10)
        var moved = 0
        var lowest: Float = 1
        var t = 10.0
        while t < 10.6 {
            let s = f.step(now: t)
            if s.moveNow { moved += 1; XCTAssertLessThan(s.multiplier, 0.1, "the jump happens at the dark point") }
            lowest = min(lowest, s.multiplier)
            t += 1.0 / 90
        }
        XCTAssertEqual(moved, 1)
        XCTAssertLessThan(lowest, 0.05)
        XCTAssertEqual(f.step(now: 11).multiplier, 1)
        XCTAssertFalse(f.active)
    }

    func testFloor() {
        XCTAssertEqual(FloorEstimate.floorY(planes: [], head: 1.6), 0, "the space's own floor")
        XCTAssertEqual(FloorEstimate.floorY(planes: [], head: 2.9), 1.3, accuracy: 0.001, "origin is off: eye height")
        XCTAssertEqual(FloorEstimate.floorY(planes: [], head: 0.7), -0.9, accuracy: 0.001, "origin is off the other way, or seated")
        XCTAssertEqual(FloorEstimate.floorY(planes: [], head: nil), 0)
        XCTAssertEqual(FloorEstimate.floorY(planes: [.init(y: -0.04, area: 8)], head: 1.6), -0.04, accuracy: 0.001)
        XCTAssertEqual(FloorEstimate.floorY(planes: [.init(y: 0.5, area: 0.3)], head: 1.6), 0, "a stool isn't the floor")
        XCTAssertEqual(FloorEstimate.floorY(planes: [.init(y: 0.9, area: 3)], head: 1.6), 0, "a table isn't the floor")
        XCTAssertEqual(FloorEstimate.floorY(planes: [.init(y: 0.1, area: 2), .init(y: -0.02, area: 6)], head: 1.6), -0.02, accuracy: 0.001, "lowest")
    }

    func testCrouchingDoesntSinkTheHouse() {
        // The floor once standing: a plane near it may refine it, nothing else moves it, and the head has no say.
        XCTAssertEqual(FloorEstimate.refined(current: 0, planes: []), 0)
        XCTAssertEqual(FloorEstimate.refined(current: 0, planes: [.init(y: -0.05, area: 6)]), -0.05, accuracy: 0.001)
        XCTAssertEqual(FloorEstimate.refined(current: 0, planes: [.init(y: 0.75, area: 2)]), 0, "a table")
        XCTAssertEqual(FloorEstimate.refined(current: 0, planes: [.init(y: 0.04, area: 0.2)]), 0, "too small")
    }

    func testPanelStaysPutAndThenFollows() {
        var f = LazyFollow()
        let head = SIMD3<Float>(0, 1.6, 0)
        let first = f.step(head: head, forward: SIMD3(0, 0, -1), dt: 0.01)
        XCTAssertEqual(first.z, -0.62, accuracy: 0.001)
        XCTAssertEqual(first.y, 1.34, accuracy: 0.001)
        // A small turn: it holds still, so it can be looked at and pinched.
        var p = f.step(head: head, forward: SIMD3(sin(0.3), 0, -cos(0.3)), dt: 0.01)
        XCTAssertEqual(simd_length(p - first), 0, accuracy: 0.001)
        // A big turn: it comes along.
        for _ in 0..<200 { p = f.step(head: head, forward: SIMD3(1, 0, 0), dt: 0.02) }
        XCTAssertEqual(p.x, 0.62, accuracy: 0.03)
    }
}
