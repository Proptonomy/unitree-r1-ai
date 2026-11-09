import Foundation
import simd

/// One frame's worth of the safety path, for any app that hides a real room: what the sensors say goes in, how much of the world may show comes out. No app state and no ARKit types:
/// G1 House and Robot World both go through this, so a person gets the same protection in each.
struct RoomReading {
    var head: SIMD3<Float>?
    var forward: SIMD3<Float>?
    var tracked: Bool
    var running: Bool
    var denied: Bool
    var failed: Bool
    var grid: ObstacleGrid
    var floors: [FloorEstimate.Plane]
}

struct RoomGuard {
    var safety = SafetyController()
    /// The real floor, once there's a head to tell by. It then only moves for a better look at the same floor: a crouch has no say.
    private(set) var floorY: Float = 0
    private var floorLocked = false

    var scanned: Bool { safety.scanned }

    /// Once the world is standing on this floor. Before that the estimate may still lean on the head.
    mutating func lockFloor() { floorLocked = true }

    mutating func step(_ r: RoomReading, wantsRoom: Bool, watchRoom: Bool, now: Double) -> SafetyOutput {
        floorY = floorLocked ? FloorEstimate.refined(current: floorY, planes: r.floors) : FloorEstimate.floorY(planes: r.floors, head: r.head?.y)
        let low = BodyBand.low(floorY: floorY)
        let high = BodyBand.high(head: r.head?.y ?? floorY + 1.8)
        let grid = r.grid
        let input = SafetyInput(now: now, sensorsRunning: r.running, permissionDenied: r.denied, sensorsFailed: r.failed, userWantsRoom: wantsRoom, watchRoom: watchRoom, tracked: r.tracked,
                                head: r.head, headForward: r.forward, poseTime: now,
                                clearance: { grid.clearance(at: $0, low: low, high: high) },
                                knownGround: { grid.knownFraction(at: $0, below: high) },
                                scannedArea: grid.seenArea)
        return safety.step(input)
    }

    /// What the nearest real thing is, in the person's words, for the panel: how far, which way, how high.
    func nearestWords(_ r: RoomReading) -> String? {
        guard let head = r.head, let forward = r.forward else { return nil }
        let sectors = r.grid.nearestBySector(at: SIMD2(head.x, head.z), low: BodyBand.low(floorY: floorY), high: BodyBand.high(head: head.y))
        guard let n = sectors.compactMap({ $0 }).min(by: { $0.distance < $1.distance }) else { return nil }
        return String(format: "%.2f m %@, %.2f to %.2f m above the floor", n.distance, Direction.words(offset: n.offset, forward: forward), n.lowest - floorY, n.highest - floorY)
    }
}
