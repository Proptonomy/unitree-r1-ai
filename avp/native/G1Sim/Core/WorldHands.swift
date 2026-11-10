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
    /// Ticks since a hand closed on nothing: for `catchTicks` a thing that comes within reach is still taken, as a person closes a little before arriving.
    private var closedFor = [0, 0]
    static var catchTicks = 20         // 0.4 s; CATCH_TICKS in the checks
    /// Closes that caught nothing, with how far the nearest thing was: a pinch that didn't catch, as the person sees it.
    private(set) var missed: [(side: Int, gap: Double)] = []
    private(set) var caught = 0
    private var tick = 0
    private var lostTick: [Int?] = [nil, nil]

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
        closedFor = [0, 0]
        lostTick = [nil, nil]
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

    // What a hand can carry: avp/training/scene.py's grip_limits, so a person's attempts play under the same hold as training's. Dex5 palm-down about 35 N, the wrist 5 N m;
    // pressing down, the palm holds sideways too. Over it 3 ticks running, the thing slips: the weld is re-made where it now is. 5 cm or 0.6 rad from where it was taken: lost.
    static let gripN = 35.0, gripNm = 5.0, palmMu = 0.8, slipTicks = 3, lostM = 0.05, lostRad = 0.6
    var limits = true
    private var over = [0, 0]
    private var taken: [(V3, M3)?] = [nil, nil]
    private(set) var slips = 0, lost = 0

    private func inHand(_ d: UnsafeMutablePointer<mjData>, side s: Int, tool t: Int) -> (V3, M3) {
        let Rw = mat(d, wrist[s])
        return (Rw.transpose * (p3(d.pointee.xpos, body[t]) - p3(d.pointee.xpos, wrist[s])), Rw.transpose * mat(d, body[t]))
    }

    private func limit(_ d: UnsafeMutablePointer<mjData>, side s: Int, tool t: Int) {
        let eq = grips[s][t]
        var rows: [Int] = []
        for r in 0..<Int(d.pointee.nefc) where d.pointee.efc_type[r] == Int32(mjCNSTR_EQUALITY.rawValue) && Int(d.pointee.efc_id[r]) == eq { rows.append(r) }
        guard rows.count >= 3 else { return }
        let f = rows.prefix(3).map { d.pointee.efc_force[$0] }
        let push = max(0, f[2])
        let pull = (f[0] * f[0] + f[1] * f[1] + min(0, f[2]) * min(0, f[2])).squareRoot()
        let torque = rows.count >= 6 ? rows[3..<6].map { d.pointee.efc_force[$0] * d.pointee.efc_force[$0] }.reduce(0, +).squareRoot() : 0
        over[s] = pull > Self.gripN + Self.palmMu * push || torque > Self.gripNm ? over[s] + 1 : 0
        guard over[s] >= Self.slipTicks else { return }
        over[s] = 0
        slips += 1
        tie(d, side: s, tool: t, keepTaken: true)
        guard let (p0, R0) = taken[s] else { return }
        let (p1, R1) = inHand(d, side: s, tool: t)
        let c = (R0.transpose * R1)
        let angle = acos(min(1, max(-1, (c[0][0] + c[1][1] + c[2][2] - 1) / 2)))
        if simd_length(p1 - p0) > Self.lostM || angle > Self.lostRad {
            d.pointee.eq_active[eq] = false
            holding[s] = nil
            closedOnNothing[s] = true       // still closed on nothing: it doesn't take hold again until the hand opens
            closedFor[s] = Self.catchTicks
            lostTick[s] = tick
            letGo[t] = Self.clearTicks
            lost += 1
        }
    }

    func update(_ d: UnsafeMutablePointer<mjData>, closed: [Double]) {
        guard usable else { return }
        tick += 1
        if limits { for s in 0..<2 { if let t = holding[s] { limit(d, side: s, tool: t) } } }
        for s in 0..<2 {
            if holding[s] == nil, closed[s] > Self.closeAt, !closedOnNothing[s] || closedFor[s] < Self.catchTicks {
                if let t = nearest(d, side: s) {
                    tie(d, side: s, tool: t)
                    holding[s] = t
                    caught += 1
                    closedOnNothing[s] = false
                } else if !closedOnNothing[s] {
                    closedOnNothing[s] = true      // a fist in the air doesn't pick up what it later bumps into, past a moment's grace
                    closedFor[s] = 0
                    missed.append((s, nearestGap(d, side: s)))
                } else {
                    closedFor[s] += 1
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

    private func nearestGap(_ d: UnsafeMutablePointer<mjData>, side s: Int) -> Double {
        let at = p3(d.pointee.site_xpos, site[s])
        var best = Double.infinity
        for t in names.indices where !holding.contains(t) {
            let inside = mat(d, body[t]).transpose * (at - p3(d.pointee.xpos, body[t]))
            best = min(best, simd_length(simd_max(simd_abs(inside) - halves[t], .zero)))
        }
        return best
    }

    /// What a hand is doing, for the panel to show: nothing near, something within a pinch, holding it, holding it as it slips, or it was just lost.
    enum State: String, Sendable { case none, near, grabbable, holding, slipping, lost }
    func state(_ d: UnsafeMutablePointer<mjData>, side s: Int) -> State {
        if let lostAt = lostTick[s], tick - lostAt < 75 { return .lost }
        if holding[s] != nil { return over[s] > 0 ? .slipping : .holding }
        let gap = nearestGap(d, side: s)
        return gap < Self.gripReach ? .grabbable : gap < 2.5 * Self.gripReach ? .near : .none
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

    private func tie(_ d: UnsafeMutablePointer<mjData>, side s: Int, tool t: Int, keepTaken: Bool = false) {
        if !keepTaken { taken[s] = inHand(d, side: s, tool: t); over[s] = 0 }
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
