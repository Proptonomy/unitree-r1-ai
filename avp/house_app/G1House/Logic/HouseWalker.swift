import Foundation
import simd

/// avp/mac/walk.py's control law and its Clearance, for the robot in the house: GR00T's Walk policy through its velocity command, never a teleport, keeping out of what it would
/// walk into. What's different from walk.py: the caller says where it's wanted, and it's told how fast the person is moving (as avp/native's Walker): a person walking
/// shouldn't have to wait for it to fall behind first.
func wrapAngleD(_ a: Double) -> Double {
    let r = a + .pi
    return r - 2 * .pi * floor(r / (2 * .pi)) - .pi
}

/// How far each spot on the floor is from anything fixed the robot could walk into: export_house.py writes walk.Clearance's grid, in millimetres.
struct Clearance {
    static let trip = 0.0
    let lo: SIMD2<Double>
    let cell: Double
    let nx: Int, ny: Int
    private let grid: [UInt16]

    init(lo: SIMD2<Double>, cell: Double, nx: Int, ny: Int, grid: [UInt16]) {
        self.lo = lo; self.cell = cell; self.nx = nx; self.ny = ny; self.grid = grid
    }

    /// An empty floor with walls round it, for tests: `blocked` says which metres are solid.
    init(data: Data) throws {
        guard data.count >= 32 else { throw HouseAsset.Failure.truncated }
        func d(_ at: Int) -> Double { data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: Double.self) } }
        func u(_ at: Int) -> Int { data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: at, as: UInt32.self)) } }
        lo = SIMD2(d(0), d(8))
        cell = d(16)
        nx = u(24); ny = u(28)
        guard data.count == 32 + 2 * nx * ny else { throw HouseAsset.Failure.wrongSize }
        var g = [UInt16](repeating: 0, count: nx * ny)
        data.withUnsafeBytes { raw in
            for i in 0..<g.count { g[i] = raw.loadUnaligned(fromByteOffset: 32 + 2 * i, as: UInt16.self) }
        }
        grid = g
    }

    func at(_ p: SIMD2<Double>) -> Double {
        guard p.x.isFinite, p.y.isFinite else { return 0 }
        let i = Int(((p.x - lo.x) / cell).rounded(.down)), j = Int(((p.y - lo.y) / cell).rounded(.down))
        guard i >= 0, j >= 0, i < nx, j < ny else { return 0 }
        return Double(grid[i * ny + j]) * 0.001
    }

    /// The furthest point on the way from a to b that's at least keep from everything; closer than that, it may only move away.
    private func along(_ a: SIMD2<Double>, _ b: SIMD2<Double>, keep: Double) -> SIMD2<Double> {
        let n = Int(simd_length(b - a) / cell) + 1
        var last = a, clear = at(a)
        for i in 1...n {
            let p = a + (b - a) * Double(i) / Double(n)
            let here = at(p)
            if here < keep && here <= clear { return last }
            last = p
            clear = here
        }
        return b
    }

    /// Where the robot should head for at a, wanting b: as far as it can go, sliding along what stops it.
    func reach(_ a: SIMD2<Double>, _ b: SIMD2<Double>, keep: Double) -> SIMD2<Double> {
        let options = [along(a, b, keep: keep), along(a, SIMD2(b.x, a.y), keep: keep), along(a, SIMD2(a.x, b.y), keep: keep)]
        return options.min { simd_length(b - $0) < simd_length(b - $1) }!
    }

    /// How clear to stay for someone starting here: fixed for the walk, or the sway of its gait lets it creep closer each step.
    func keep(from start: SIMD2<Double>) -> Double {
        max(cell, min(HouseWalker.robotR, at(start) - HouseWalker.swayM))
    }

    /// A way from a to b through the doors, as points to walk to: A* on a coarser grid staying `keep` clear, then pulled straight. nil if there's none.
    func route(from a: SIMD2<Double>, to b: SIMD2<Double>) -> [SIMD2<Double>]? {
        // As clear as it can be, and tighter where it must: furniture narrows some of the doorways' approaches.
        for keep in [HouseWalker.routeLineM, 0.3, 0.26] {
            if let path = route(from: a, to: b, keep: keep) { return path }
        }
        return nil
    }

    func route(from a: SIMD2<Double>, to b: SIMD2<Double>, keep: Double) -> [SIMD2<Double>]? {
        let step = 0.08
        let w = Int(Double(nx) * cell / step), h = Int(Double(ny) * cell / step)
        func cellOf(_ p: SIMD2<Double>) -> (Int, Int) { (Int((p.x - lo.x) / step), Int((p.y - lo.y) / step)) }
        func point(_ c: (Int, Int)) -> SIMD2<Double> { lo + SIMD2((Double(c.0) + 0.5) * step, (Double(c.1) + 0.5) * step) }
        func free(_ c: (Int, Int)) -> Bool { c.0 >= 0 && c.1 >= 0 && c.0 < w && c.1 < h && at(point(c)) >= keep }
        func nearestFree(_ p: SIMD2<Double>) -> (Int, Int)? {
            let c = cellOf(p)
            if free(c) { return c }
            for r in 1...8 {
                var best: (Int, Int)?, bestD = Double.infinity
                for i in -r...r {
                    for j in -r...r where abs(i) == r || abs(j) == r {
                        let t = (c.0 + i, c.1 + j)
                        if free(t) {
                            let d = simd_length(point(t) - p)
                            if d < bestD { best = t; bestD = d }
                        }
                    }
                }
                if let best { return best }
            }
            return nil
        }
        guard let start = nearestFree(a), let goal = nearestFree(b) else { return nil }
        let goalPoint = point(goal)
        func id(_ c: (Int, Int)) -> Int { c.0 * h + c.1 }
        var cost = [Double](repeating: .infinity, count: w * h)
        var from = [Int](repeating: -1, count: w * h)
        var open: [(f: Double, c: (Int, Int))] = [(simd_length(point(start) - goalPoint), start)]
        cost[id(start)] = 0
        var found = false
        while !open.isEmpty {
            var bestIndex = 0
            for i in open.indices where open[i].f < open[bestIndex].f { bestIndex = i }
            let current = open.remove(at: bestIndex).c
            if current == goal { found = true; break }
            let g = cost[id(current)]
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let n = (current.0 + dx, current.1 + dy)
                guard free(n) else { continue }
                let next = g + step * ((dx != 0 && dy != 0) ? 1.4143 : 1)
                if next < cost[id(n)] {
                    cost[id(n)] = next
                    from[id(n)] = id(current)
                    open.append((next + simd_length(point(n) - goalPoint), n))
                }
            }
        }
        guard found else { return nil }
        var cells = [goal]
        while let last = cells.last, id(last) != id(start) {
            let f = from[id(last)]
            cells.append((f / h, f % h))
        }
        let points = cells.reversed().map(point)
        // pulled straight: as far as each point can see
        var out: [SIMD2<Double>] = []
        var i = 0
        while i < points.count - 1 {
            var j = points.count - 1
            while j > i + 1, !clearLine(points[i], points[j], keep: keep) { j -= 1 }
            out.append(points[j])
            i = j
        }
        return out.isEmpty ? [goalPoint] : out
    }

    func clearLine(_ a: SIMD2<Double>, _ b: SIMD2<Double>, keep: Double) -> Bool {
        let n = max(1, Int(simd_length(b - a) / cell))
        for i in 0...n where at(a + (b - a) * Double(i) / Double(n)) < keep { return false }
        return true
    }
}

final class HouseWalker {
    static let startM = 0.15, stopM = 0.05
    static let startRad = 25 * Double.pi / 180, stopRad = 6 * Double.pi / 180
    static let gain = 2.0, lagS = 0.4, stopSpeed = 0.2
    static let forwardMax = 1.0, backMax = 0.4, sideMax = 0.3, sideGain = 1 / 0.75, speedMin = 0.12     // forward: the policy's own limit; walk.py's 0.8 is under a person's ordinary pace
    static let turnGain = 1.5, turnMax = 1.0, turnMin = 0.5
    static let accel = 2.5, turnAccel = 3.0
    static let lowM = 0.12, jumpM = 0.8
    static let robotR = 0.3, swayM = 0.06
    static let routeLineM = 0.36                // a planned line keeps this clear: the bathroom door is 0.8 wide
    static let stuckS = 1.5
    static let feedForward = 0.9, personSpeedTau = 0.25

    let clear: Clearance
    private(set) var walking = false
    private(set) var held = false
    private(set) var cmd = SIMD3<Double>(repeating: 0)
    /// Where it stands still, for the soft spring that holds it there (house.hold_at).
    private(set) var anchor: (x: Double, y: Double, yaw: Double)?
    private(set) var goal: SIMD2<Double>?
    private var keep = 0.0
    /// On a planned route, whose line already stays clear: only what its body needs, or a sway through a door reads as walking into it.
    var routeKeep: Double?
    /// Its own pace on a route: momentum carried a 1 m/s robot 13 cm past a waypoint and into a door jamb, and it fell.
    var speedLimit: Double?
    static let routeBodyM = 0.2
    private var wanted: SIMD2<Double>?
    private var rest: SIMD2<Double>?
    private var restYaw = 0.0
    private var last: SIMD2<Double>?
    private var chased: (SIMD2<Double>, Double)?
    private var stuck = 0.0
    private var personVelocity = SIMD2<Double>(repeating: 0)
    private var started = false

    init(clear: Clearance) { self.clear = clear }

    func forget() {
        walking = false; held = false
        cmd = .zero
        anchor = nil; goal = nil; wanted = nil; rest = nil; last = nil; chased = nil
        stuck = 0
        personVelocity = .zero
        started = false
    }

    /// Off on its own, as sent: nobody moving is what starts a walk otherwise.
    func go() {
        walking = true
        chased = nil
        stuck = 0
    }

    var gaveUp: Bool { stuck > Self.stuckS }

    private func toRest(at: SIMD2<Double>, yaw: Double, personYaw: Double) -> SIMD3<Double> {
        walking = false
        anchor = (at.x, at.y, yaw)
        rest = wanted
        restYaw = personYaw
        held = simd_length((wanted ?? at) - at) > Self.startM
        cmd = .zero
        return cmd
    }

    /// target: where they'd have the robot. person: the person's own position, for how fast they're going (nil when it's walking on its own). low: they're bending, which isn't walking.
    /// personYaw: how far they've turned, slowly followed, so a glance doesn't count; that starts a turn. heading: where it ends. All in MuJoCo's world. Returns (vx, vy, wz).
    func update(target: SIMD2<Double>, person: SIMD2<Double>?, low: Bool, personYaw: Double, heading: Double, base at: SIMD2<Double>, velocity: SIMD2<Double>, yaw: Double, dt: Double) -> SIMD3<Double> {
        if !started {
            started = true
            keep = clear.keep(from: at)
        }
        if let routeKeep { keep = routeKeep }
        if anchor == nil { anchor = (at.x, at.y, yaw) }
        if let p = person, let l = last {
            if simd_length(p - l) < Self.jumpM { personVelocity += ((p - l) / dt - personVelocity) * min(1, dt / Self.personSpeedTau) }
        }
        last = person
        if !low || wanted == nil { wanted = target }
        if rest == nil {
            rest = wanted
            restYaw = personYaw
        }
        // over a step, or inside something, after a stumble: not on from there, but out by the way it can
        goal = clear.reach(at, wanted!, keep: keep)
        let e = goal! - at
        let dist = simd_length(e)
        let turn = wrapAngleD(heading - yaw)
        if walking {
            let slow = simd_length(velocity) < Self.stopSpeed
            if (dist < Self.stopM && abs(turn) < Self.stopRad && slow) || noNearer(at: at, yaw: yaw, dt: dt) {
                return toRest(at: at, yaw: yaw, personYaw: personYaw)
            }
        } else if simd_length(wanted! - rest!) > Self.startM
                    || (abs(wrapAngleD(personYaw - restYaw)) > Self.startRad && abs(turn) > Self.startRad)
                    || (held && dist > Self.startM) {
            walking = true
            held = false
            chased = nil
            stuck = 0
        }
        guard walking else { return cmd }
        // Told how fast they're going, so it doesn't lag: but only while it's going where they are. Going short of it, because something's in the way, that push is what drives it into the wall.
        let free = simd_length(wanted! - goal!) < 0.05 && dist > Self.stopM
        let feed = person != nil && !low && free ? Self.feedForward * personVelocity * min(1, dist / 0.3) : .zero
        let want = Self.command(e - Self.lagS * velocity, dist: dist, turn: turn, yaw: yaw, feed: feed, forwardMax: speedLimit ?? Self.forwardMax)
        let limit = SIMD3(Self.accel, Self.accel, Self.turnAccel) * dt
        cmd += simd_clamp(want - cmd, -limit, limit)
        return cmd
    }

    private func noNearer(at: SIMD2<Double>, yaw: Double, dt: Double) -> Bool {
        if let c = chased, simd_length(at - c.0) <= 0.04, abs(wrapAngleD(yaw - c.1)) <= 0.08 {
            stuck += dt
        } else {
            chased = (at, yaw)
            stuck = 0
        }
        return stuck > Self.stuckS
    }

    private static func command(_ e: SIMD2<Double>, dist: Double, turn: Double, yaw: Double, feed: SIMD2<Double>, forwardMax: Double) -> SIMD3<Double> {
        let c = cos(yaw), s = sin(yaw)
        var v = gain * SIMD2(c * e.x + s * e.y, -s * e.x + c * e.y) + SIMD2(c * feed.x + s * feed.y, -s * feed.x + c * feed.y)
        let speed = simd_length(v)
        if dist >= stopM, speed > 0, speed < speedMin, simd_length(e) >= stopM { v *= speedMin / speed }     // not while it's still coasting there
        v.y *= sideGain
        v /= max(1.0, v.x / forwardMax, -v.x / backMax, abs(v.y) / sideMax)     // slower, the same way
        var w = turnGain * turn
        if dist < stopM, abs(turn) >= stopRad { w = (turn < 0 ? -1 : 1) * max(turnMin, abs(w)) }     // turning on the spot
        return SIMD3(v.x, v.y, min(max(w, -turnMax), turnMax))
    }
}
