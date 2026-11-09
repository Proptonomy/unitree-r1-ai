import Foundation
import simd

/// Where the house stands in the real world. The person is never moved: a teleport moves the house so the place they asked for comes to them.
/// world = R(yaw) * house + translation, in RealityKit's axes (x east, y up, z = -north in the house). yaw is the rotation about y.
struct Rig: Equatable {
    var yaw: Float = 0
    var translation = SIMD3<Float>(repeating: 0)

    var rotation: simd_quatf { simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)) }

    func world(fromHouse p: SIMD3<Float>) -> SIMD3<Float> { rotation.act(p) + translation }
    func house(fromWorld p: SIMD3<Float>) -> SIMD3<Float> { rotation.inverse.act(p - translation) }

    /// Which way a forward vector points, as a rotation about y from -z... kept simple: the angle a rotation about y adds to it.
    static func heading(_ v: SIMD3<Float>) -> Float { atan2(v.x, v.z) }

    /// A plan's yaw (MuJoCo: 0 east, pi/2 north) as a direction in the house's axes.
    static func houseDirection(planYaw: Float) -> SIMD3<Float> { SIMD3(cos(planYaw), 0, -sin(planYaw)) }

    /// A plan's position in the house's axes.
    static func housePoint(planX: Float, planY: Float, height: Float = 0) -> SIMD3<Float> { SIMD3(planX, height, -planY) }

    /// Plan coordinates of a point in the house's axes.
    static func plan(_ p: SIMD3<Float>) -> SIMD2<Float> { SIMD2(p.x, -p.z) }

    /// The person, with their head at `head` and looking along `forward`, stands on `point` of the house with the real floor at `floorY`, looking along `planYaw`.
    static func placing(head: SIMD3<Float>, forward: SIMD3<Float>, floorY: Float, on point: SIMD3<Float>, planYaw: Float) -> Rig {
        var f = SIMD3(forward.x, 0, forward.z)
        if simd_length(f) < 0.05 { f = SIMD3(0, 0, -1) }
        let yaw = heading(f) - heading(houseDirection(planYaw: planYaw))
        return Rig(yaw: yaw).moved(head: head, floorY: floorY, on: point)
    }

    /// The same turn as now, with `point` brought under the person's head and the house's floor at that height on the real floor.
    func moved(head: SIMD3<Float>, floorY: Float, on point: SIMD3<Float>) -> Rig {
        var r = self
        let turned = rotation.act(point)
        r.translation = SIMD3(head.x - turned.x, floorY - turned.y, head.z - turned.z)
        return r
    }

    /// The real floor moved under the same place, say when ARKit found it: the same place stays under the head.
    func refloored(oldFloor: Float, newFloor: Float) -> Rig {
        var r = self
        r.translation.y += newFloor - oldFloor
        return r
    }
}

/// The apartment's plan, for telling a pinch where it can go. Plan coordinates: x east, y north, metres.
struct Rect: Equatable, Sendable {
    var x0, x1, y0, y1: Float

    init(_ a: [Float]) {
        x0 = a[0]; x1 = a[1]; y0 = a[2]; y1 = a[3]
    }

    init(x0: Float, x1: Float, y0: Float, y1: Float) {
        self.x0 = x0; self.x1 = x1; self.y0 = y0; self.y1 = y1
    }

    func contains(_ p: SIMD2<Float>, margin: Float = 0) -> Bool {
        p.x >= x0 - margin && p.x <= x1 + margin && p.y >= y0 - margin && p.y <= y1 + margin
    }

    /// Does the line from a to b pass through? (Liang-Barsky.)
    func crossed(from a: SIMD2<Float>, to b: SIMD2<Float>) -> Bool {
        var t0: Float = 0, t1: Float = 1
        let d = b - a
        for (p, q) in [(-d.x, a.x - x0), (d.x, x1 - a.x), (-d.y, a.y - y0), (d.y, y1 - a.y)] {
            if p == 0 {
                if q < 0 { return false }
            } else {
                let r = q / p
                if p < 0 { if r > t1 { return false }; t0 = max(t0, r) } else { if r < t0 { return false }; t1 = min(t1, r) }
            }
        }
        return t0 <= t1
    }
}

struct Plan: Sendable {
    struct Raised: Sendable { var rect: Rect; var height: Float }

    var footprint: Rect
    var walls: [Rect]
    var blockers: [Rect]
    var raised: [Raised]
    var rooms: [(name: String, rect: Rect)]

    enum Refusal: Equatable, Sendable {
        case outside
        case throughWall
        case wall
        case furniture
    }
    enum Decision: Equatable, Sendable {
        case go(SIMD2<Float>, height: Float)
        case refused(Refusal)
    }

    /// Room for a body: nothing closer than this to a wall or to furniture after a jump.
    static let bodyRadius: Float = 0.2

    func floorHeight(at p: SIMD2<Float>) -> Float {
        raised.filter { $0.rect.contains(p) }.map(\.height).max() ?? 0
    }

    func room(at p: SIMD2<Float>) -> String? {
        rooms.first { $0.rect.contains(p) }?.name
    }

    private func clear(_ p: SIMD2<Float>) -> Bool {
        !walls.contains { $0.contains(p, margin: Self.bodyRadius) } && !blockers.contains { $0.contains(p, margin: Self.bodyRadius) }
    }

    /// May someone at `from` jump to `target`? A pinch is aimed by the eyes, so a straight line from where they stand is what they looked along. If they
    /// have walked into a wall (nothing stops them) the wall they stand in doesn't count against them. Near furniture, the nearest free spot within 40 cm is used.
    func decide(from: SIMD2<Float>, target: SIMD2<Float>) -> Decision {
        guard footprint.contains(target) else { return .refused(.outside) }
        for w in walls where !w.contains(from) {
            if w.crossed(from: from, to: target) {
                return .refused(w.contains(target, margin: Self.bodyRadius) && !throughOther(from, target, except: w) ? .wall : .throughWall)
            }
        }
        // On the stairs or the landing, a raised tread is a floor, not furniture.
        if let spot = nearestFree(target) {
            if spot != target, walls.contains(where: { !$0.contains(from) && $0.crossed(from: from, to: spot) }) { return .refused(.throughWall) }
            return .go(spot, height: floorHeight(at: spot))
        }
        return .refused(walls.contains { $0.contains(target, margin: Self.bodyRadius) } ? .wall : .furniture)
    }

    private func throughOther(_ a: SIMD2<Float>, _ b: SIMD2<Float>, except: Rect) -> Bool {
        walls.contains { $0 != except && !$0.contains(a) && $0.crossed(from: a, to: b) }
    }

    /// How far along a level direction before a wall or furniture would cover what's there, to `limit`. Standing inside one, what it's made of is behind the eye and doesn't count.
    func clearDistance(from: SIMD2<Float>, along: SIMD2<Float>, limit: Float) -> Float {
        var distance = limit
        let end = from + along * limit
        for r in walls + blockers where !r.contains(from) && r.crossed(from: from, to: end) {
            var d: Float = 0
            let step: Float = 0.04
            while d < distance, !r.contains(from + along * d) { d += step }
            distance = min(distance, d)
        }
        return distance
    }

    func nearestFree(_ target: SIMD2<Float>, reach: Float = 0.4) -> SIMD2<Float>? {
        if clear(target) { return target }
        var best: SIMD2<Float>?
        var bestD = Float.infinity
        let step: Float = 0.05
        let n = Int(reach / step)
        for i in -n...n {
            for j in -n...n {
                let p = target + SIMD2(Float(i), Float(j)) * step
                let d = simd_length(p - target)
                if d <= reach, d < bestD, footprint.contains(p), clear(p) { best = p; bestD = d }
            }
        }
        return best
    }
}
