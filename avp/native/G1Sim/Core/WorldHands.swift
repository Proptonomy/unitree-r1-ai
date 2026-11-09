import Foundation
import simd

/// Pinch to pick up. The same grip as avp/mac/house.py's Hands and avp/house_app's HouseHands, for any world's movables: a pinch near something ties it to the hand with a constraint made at compile time
/// (build_world_physics.py's grip_<side>_<body>), at the offset it has now, so nothing jumps, and letting go drops it. The fingers don't carry the load.
final class WorldHands {
    static let gripReach = 0.11, closeAt = 0.7, openAt = 0.35
    let m: UnsafeMutablePointer<mjModel>
    let names: [String]
    private let body: [Int]
    private let halves: [V3]
    private let grips: [[Int]]         // side, tool
    private let site: [Int], wrist: [Int]
    private(set) var holding: [Int?] = [nil, nil]
    private var closedOnNothing = [false, false]

    init(_ model: UnsafeMutablePointer<mjModel>, movables: [String]) {
        m = model
        func id(_ type: mjtObj, _ name: String) -> Int { Int(mj_name2id(model, Int32(type.rawValue), name)) }
        // only what has a grip for both hands: small loose things are moved by being pushed
        let usable = movables.filter { n in sideNames.allSatisfy { id(mjOBJ_EQUALITY, "grip_\($0)_\(n)") >= 0 } && id(mjOBJ_BODY, n) >= 0 }
        names = usable
        body = usable.map { id(mjOBJ_BODY, $0) }
        halves = usable.map { n in
            // how far a body reaches from its centre: the geoms' boxes, in its own frame
            let b = id(mjOBJ_BODY, n)
            var half = V3(0.02, 0.02, 0.02)
            for g in 0..<Int(model.pointee.ngeom) where Int(model.pointee.geom_bodyid[g]) == b {
                let aabb = model.pointee.geom_aabb + 6 * g, pos = model.pointee.geom_pos + 3 * g
                half = simd_max(half, V3(abs(pos[0]) + aabb[3], abs(pos[1]) + aabb[4], abs(pos[2]) + aabb[5]))
            }
            return half
        }
        grips = sideNames.map { s in usable.map { id(mjOBJ_EQUALITY, "grip_\(s)_\($0)") } }
        site = sideNames.map { id(mjOBJ_SITE, "\($0)_grasp") }
        wrist = sideNames.map { id(mjOBJ_BODY, "\($0)_wrist_yaw_link") }
    }

    private var letGo: [Int: Int] = [:]      // thing to ticks left before it can touch a hand again
    private static let clearTicks = 75

    var usable: Bool { !names.isEmpty && site.allSatisfy { $0 >= 0 } }

    /// How far a thing reaches from its centre along a level direction.
    func reach(of name: String, along dir: V2) -> Double {
        guard let t = names.firstIndex(of: name) else { return 0.05 }
        return min(0.45, abs(dir.x) * halves[t].x + abs(dir.y) * halves[t].y)
    }

    /// From the point the pinch closes on to the thing's own box.
    func gap(_ d: UnsafeMutablePointer<mjData>, side s: Int, to name: String) -> Double {
        guard let t = names.firstIndex(of: name) else { return .infinity }
        let inside = mat(d, body[t]).transpose * (p3(d.pointee.site_xpos, site[s]) - p3(d.pointee.xpos, body[t]))
        return simd_length(simd_max(simd_abs(inside) - halves[t], .zero))
    }

    func heldName(_ side: Int) -> String? { holding[side].map { names[$0] } }

    func isHeld(_ name: String) -> Bool { holding.contains { $0.map { names[$0] == name } ?? false } }

    func forget() {
        for t in holding.compactMap({ $0 }) + Array(letGo.keys) { setHeldMask(t, held: false) }
        letGo = [:]
        holding = [nil, nil]
        closedOnNothing = [false, false]
    }

    private func p3(_ a: UnsafeMutablePointer<mjtNum>, _ i: Int) -> V3 { V3(a[3 * i], a[3 * i + 1], a[3 * i + 2]) }

    private func mat(_ d: UnsafeMutablePointer<mjData>, _ b: Int) -> M3 {
        let x = d.pointee.xmat + 9 * b
        return M3(rows: [V3(x[0], x[1], x[2]), V3(x[3], x[4], x[5]), V3(x[6], x[7], x[8])])
    }

    func update(_ d: UnsafeMutablePointer<mjData>, closed: [Double]) {
        guard usable else { return }
        for s in 0..<2 {
            if holding[s] == nil, !closedOnNothing[s], closed[s] > Self.closeAt {
                if let t = nearest(d, side: s) {
                    tie(d, side: s, tool: t)
                    holding[s] = t
                } else {
                    closedOnNothing[s] = true      // a fist in the air doesn't pick up what it later bumps into
                }
            } else if closed[s] < Self.openAt {
                closedOnNothing[s] = false
                if let t = holding[s] {
                    d.pointee.eq_active[grips[s][t]] = false
                    holding[s] = nil
                    letGo[t] = Self.clearTicks
                }
            }
        }
        restoreWhenClear(d)
    }

    /// While a thing's welded to a hand it mustn't touch the fingers: they push against the weld, and on release it's thrown (tasks-train measured 0.8 m across a table).
    /// It keeps hitting the world, and comes back to the hand's mask once it's clear of both wrists, or 1.5 s after it was let go, whichever is first.
    private func setHeldMask(_ t: Int, held: Bool) {
        for g in 0..<Int(m.pointee.ngeom) where Int(m.pointee.geom_bodyid[g]) == body[t] {
            m.pointee.geom_contype[g] = held ? 2 : 1
        }
    }

    private func restoreWhenClear(_ d: UnsafeMutablePointer<mjData>) {
        for (t, left) in letGo {
            if holding.contains(t) {
                letGo[t] = nil
                continue
            }
            let at = p3(d.pointee.xpos, body[t])
            let clear = (0..<2).allSatisfy { simd_length(at - p3(d.pointee.xpos, wrist[$0])) > 0.25 }
            if clear || left <= 1 {
                setHeldMask(t, held: false)
                letGo[t] = nil
            } else {
                letGo[t] = left - 1
            }
        }
    }

    func releaseAll(_ d: UnsafeMutablePointer<mjData>) {
        for s in 0..<2 {
            if let t = holding[s] {
                d.pointee.eq_active[grips[s][t]] = false
                setHeldMask(t, held: false)
            }
        }
        for t in letGo.keys { setHeldMask(t, held: false) }
        letGo = [:]
        forget()
    }

    private func nearest(_ d: UnsafeMutablePointer<mjData>, side s: Int) -> Int? {
        let at = p3(d.pointee.site_xpos, site[s])
        var best: (gap: Double, tool: Int)?
        for t in names.indices where !holding.contains(t) {
            let inside = mat(d, body[t]).transpose * (at - p3(d.pointee.xpos, body[t]))
            let gap = simd_length(simd_max(simd_abs(inside) - halves[t], .zero))
            if best == nil || gap < best!.gap { best = (gap, t) }
        }
        if let best, best.gap < Self.gripReach { return best.tool }
        return nil
    }

    private func tie(_ d: UnsafeMutablePointer<mjData>, side s: Int, tool t: Int) {
        let e = grips[s][t], w = wrist[s], b = body[t]
        let rel = mat(d, w).transpose * (p3(d.pointee.xpos, b) - p3(d.pointee.xpos, w))
        var inv = [mjtNum](repeating: 0, count: 4), out = [mjtNum](repeating: 0, count: 4)
        mju_negQuat(&inv, d.pointee.xquat + 4 * w)
        var q = (0..<4).map { d.pointee.xquat[4 * b + $0] }
        mju_mulQuat(&out, &inv, &q)
        let data = m.pointee.eq_data + Int(mjNEQDATA) * e
        // a weld: anchor at the body's own origin (0 in its frame), the relative pose from the wrist to it
        for k in 0..<3 {
            data[k] = 0
            data[3 + k] = rel[k]
        }
        for k in 0..<4 { data[6 + k] = out[k] }
        data[10] = 1
        d.pointee.eq_active[e] = true
        letGo[t] = nil
        setHeldMask(t, held: true)
    }
}
