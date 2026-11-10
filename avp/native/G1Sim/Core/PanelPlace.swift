import Foundation
import simd

/// Where the space's panel goes, as a window would: put once, off to the side and low, then only where the person drags it. Nothing here knows RealityKit, so the Mac checks it.
/// ARKit's axes: y up, -z ahead.
enum PanelPlace {
    /// Off to the left of where they look, below the eyes, at arm's length: never straight ahead.
    static let sideDegrees: Float = 35, below: Float = 0.3, distance: Float = 0.7
    /// It's lost when it's further than this, or this far round from where they look, for `lostSeconds`.
    static let lostDistance: Float = 2.5, lostDegrees: Float = 100, lostSeconds = 3.0

    static func level(_ forward: SIMD3<Float>) -> SIMD3<Float> {
        let f = SIMD3(forward.x, 0, forward.z)
        return simd_length(f) > 1e-3 ? simd_normalize(f) : SIMD3(0, 0, -1)
    }

    /// Where a new or recalled panel goes.
    static func spot(head: SIMD3<Float>, forward: SIMD3<Float>) -> SIMD3<Float> {
        let f = level(forward), a = sideDegrees * .pi / 180
        // turned left about y: x' = x cos a + z sin a, z' = -x sin a + z cos a
        let side = SIMD3(f.x * cos(a) + f.z * sin(a), 0, -f.x * sin(a) + f.z * cos(a))
        return head + side * distance - SIMD3(0, below, 0)
    }

    /// Turned to face the person, upright.
    static func facing(from p: SIMD3<Float>, to head: SIMD3<Float>) -> simd_quatf {
        let to = head - p
        return simd_quatf(angle: atan2(to.x, to.z), axis: SIMD3(0, 1, 0)) * simd_quatf(angle: -atan2(to.y, simd_length(SIMD2(to.x, to.z))), axis: SIMD3(1, 0, 0))
    }

    /// Out of reach or out of sight, this frame.
    static func outOfView(panel p: SIMD3<Float>, head: SIMD3<Float>, forward: SIMD3<Float>) -> Bool {
        let to = SIMD3(p.x - head.x, 0, p.z - head.z)
        if simd_length(p - head) > lostDistance { return true }
        guard simd_length(to) > 0.05 else { return false }
        let cosine = simd_dot(simd_normalize(to), level(forward))
        return cosine < cos(lostDegrees * .pi / 180)
    }

    /// A drag: where the panel goes when the hand that grabbed it at `grab` is now at `hand`, the panel having been at `start`.
    static func dragged(start: SIMD3<Float>, grab: SIMD3<Float>, hand: SIMD3<Float>) -> SIMD3<Float> { start + (hand - grab) }
}

/// How long it's been out of view, and whether to offer the pill that brings it back.
struct PanelWatch {
    private var since: Double?
    mutating func step(outOfView: Bool, now: Double) -> Bool {
        if !outOfView { since = nil; return false }
        if since == nil { since = now }
        return now - (since ?? now) >= PanelPlace.lostSeconds
    }
}

/// Inside (Be the robot), when to bring the person back to their robot through a fade: it went off by itself and has arrived, or they've walked
/// where it can't follow, more than `apartM` from it for `apartSeconds` (G1 House's RobotController). Behind, the robot walking off is the point.
struct Rejoin {
    static let apartM = 0.9, apartSeconds = 1.2
    private var apartSince: Double?
    private var wasAlone = false

    /// True once, when it's time.
    mutating func step(inside: Bool, distance: Double, goingAlone: Bool, arrived: Bool, now: Double) -> Bool {
        defer { wasAlone = goingAlone }
        guard inside else { apartSince = nil; return false }
        if wasAlone, !goingAlone, arrived { apartSince = nil; return true }
        if goingAlone { apartSince = nil; return false }        // on its way: its arrival brings them
        if distance > Self.apartM {
            if apartSince == nil { apartSince = now }
            if now - (apartSince ?? now) >= Self.apartSeconds { apartSince = nil; return true }
        } else {
            apartSince = nil
        }
        return false
    }
}
