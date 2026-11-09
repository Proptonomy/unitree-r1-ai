import Foundation
import simd

/// What ARKit has seen of the real room, flattened: a grid over the floor, and in each cell a 64-bit column of 5 cm height bins. A set bit means a
/// real surface at that height. Any set bit at all means ARKit has seen something there: the floor counts as seen, and doesn't count as an obstacle.
///
/// World space, y up. An `ObstacleGrid` is a plain value: the sensor task builds a new one and hands it to the frame loop, which only reads.
struct ObstacleGrid {
    static let cell: Float = 0.08
    static let halfWidth: Float = 16
    static let side = Int(2 * halfWidth / cell)
    static let binHeight: Float = 0.05
    static let bottom: Float = -0.6           // the world's origin is on or near the floor: this is 60 cm below it to 2.6 m above

    var cells = [UInt64](repeating: 0, count: side * side)
    /// Cells with anything seen in them. For the scan: how much of the room has been looked at.
    private(set) var seenCells = 0

    /// False for NaN, infinity and anything so far off it wouldn't fit an Int: Int(Float) traps on those, and a sensor glitch must not take the safety check down with it.
    static func sane(_ v: Float) -> Bool { abs(v) < 1e6 }   // NaN compares false

    static func index(x: Float, z: Float) -> Int? {
        guard sane(x), sane(z) else { return nil }
        let i = Int(((x + halfWidth) / cell).rounded(.down)), j = Int(((z + halfWidth) / cell).rounded(.down))
        guard i >= 0, j >= 0, i < side, j < side else { return nil }
        return j * side + i
    }

    static func bit(y: Float) -> UInt64? {
        guard sane(y) else { return nil }
        let b = Int(((y - bottom) / binHeight).rounded(.down))
        guard b >= 0, b < 64 else { return nil }
        return 1 << UInt64(b)
    }

    /// The bins lying wholly at or above `low`, up to the one holding `high`. Rounding low down, a cutoff of 12 cm was 10 cm in practice, and let floor scan noise through: on the first real run
    /// nearly every reading in a clear room was a 10-20 cm bump. Rounding up, a cutoff is never lower than it says, and up to one bin higher.
    static func band(low: Float, high: Float) -> UInt64 {
        guard sane(low), sane(high) else { return .max }     // no idea where the floor or the head is: everything counts
        let a = max(0, Int(((low - bottom) / binHeight - 0.001).rounded(.up)))
        let b = min(63, Int(((high - bottom) / binHeight).rounded(.down)))
        guard a <= b else { return 0 }
        let width = b - a + 1
        let bits: UInt64 = width >= 64 ? .max : (UInt64(1) << UInt64(width)) - 1
        return bits << UInt64(a)
    }

    mutating func add(_ hits: [CellHit]) {
        for h in hits {
            let i = Int(h.index)
            if cells[i] == 0 { seenCells += 1 }
            cells[i] |= h.mask
        }
    }

    var seenArea: Float { Float(seenCells) * Self.cell * Self.cell }

    /// Metres from `at` (x, z) to the nearest occupied cell in the band, level, out to `radius`. Infinity if none. A point outside the grid has no idea: 0, so the room shows.
    func clearance(at: SIMD2<Float>, low: Float, high: Float, radius: Float = 1.6) -> Float {
        guard Self.index(x: at.x, z: at.y) != nil else { return 0 }
        let band = Self.band(low: low, high: high)
        guard band != 0 else { return .infinity }
        let c = Self.cell
        let reach = Int((radius / c).rounded(.up))
        let ci = Int(((at.x + Self.halfWidth) / c).rounded(.down)), cj = Int(((at.y + Self.halfWidth) / c).rounded(.down))
        var best = radius * radius
        var found = false
        for j in max(0, cj - reach)...min(Self.side - 1, cj + reach) {
            let row = j * Self.side
            // Distance from the point to the nearest edge of the cell: an obstacle at the near corner of a cell is that close, not half a cell further.
            let z0 = -Self.halfWidth + Float(j) * c
            let dz = max(max(z0 - at.y, at.y - (z0 + c)), 0)
            if dz * dz > best { continue }
            for i in max(0, ci - reach)...min(Self.side - 1, ci + reach) {
                if cells[row + i] & band == 0 { continue }
                let x0 = -Self.halfWidth + Float(i) * c
                let dx = max(max(x0 - at.x, at.x - (x0 + c)), 0)
                let d = dx * dx + dz * dz
                if d < best { best = d; found = true }
            }
        }
        return found ? best.squareRoot() : .infinity
    }

    struct Nearest: Equatable {
        var distance: Float
        var offset: SIMD2<Float>       // from `at` to the cell's centre, x and z
        var lowest: Float
        var highest: Float
    }

    /// The nearest occupied cell in the band in each of `sectors` directions round the point, for saying what's close and where. Index 0 starts at +x, going towards +z.
    func nearestBySector(at: SIMD2<Float>, low: Float, high: Float, radius: Float = 1.6, sectors: Int = 8) -> [Nearest?] {
        var out = [Nearest?](repeating: nil, count: sectors)
        guard Self.index(x: at.x, z: at.y) != nil else { return out }
        let band = Self.band(low: low, high: high)
        guard band != 0 else { return out }
        let c = Self.cell
        let reach = Int((radius / c).rounded(.up))
        let ci = Int(((at.x + Self.halfWidth) / c).rounded(.down)), cj = Int(((at.y + Self.halfWidth) / c).rounded(.down))
        for j in max(0, cj - reach)...min(Self.side - 1, cj + reach) {
            for i in max(0, ci - reach)...min(Self.side - 1, ci + reach) {
                let bits = cells[j * Self.side + i] & band
                if bits == 0 { continue }
                let x0 = -Self.halfWidth + Float(i) * c, z0 = -Self.halfWidth + Float(j) * c
                let dx = max(max(x0 - at.x, at.x - (x0 + c)), 0), dz = max(max(z0 - at.y, at.y - (z0 + c)), 0)
                let d = (dx * dx + dz * dz).squareRoot()
                if d > radius { continue }
                let offset = SIMD2(x0 + c / 2 - at.x, z0 + c / 2 - at.y)
                var angle = atan2(offset.y, offset.x)
                if angle < 0 { angle += 2 * .pi }
                let k = min(sectors - 1, Int(angle / (2 * .pi) * Float(sectors)))
                if out[k] == nil || d < out[k]!.distance {
                    let lowest = Self.bottom + Float(bits.trailingZeroBitCount) * Self.binHeight
                    let highest = Self.bottom + Float(64 - bits.leadingZeroBitCount) * Self.binHeight
                    out[k] = Nearest(distance: d, offset: offset, lowest: lowest, highest: highest)
                }
            }
        }
        return out
    }

    /// The share of the disc round `at` where ARKit has seen something at or below `below`: the floor, or what stands on it. A ceiling seen over ground that wasn't says nothing about the ground.
    func knownFraction(at: SIMD2<Float>, below: Float, radius: Float = 0.5) -> Float {
        guard Self.index(x: at.x, z: at.y) != nil else { return 0 }
        let band = Self.band(low: Self.bottom, high: below)
        let c = Self.cell
        let reach = Int((radius / c).rounded(.up))
        let ci = Int(((at.x + Self.halfWidth) / c).rounded(.down)), cj = Int(((at.y + Self.halfWidth) / c).rounded(.down))
        var inside = 0, known = 0
        for j in (cj - reach)...(cj + reach) where j >= 0 && j < Self.side {
            for i in (ci - reach)...(ci + reach) where i >= 0 && i < Self.side {
                let dx = -Self.halfWidth + (Float(i) + 0.5) * c - at.x
                let dz = -Self.halfWidth + (Float(j) + 0.5) * c - at.y
                if dx * dx + dz * dz > radius * radius { continue }
                inside += 1
                if cells[j * Self.side + i] & band != 0 { known += 1 }
            }
        }
        return inside == 0 ? 0 : Float(known) / Float(inside)
    }
}

struct CellHit: Equatable {
    var index: Int32
    var mask: UInt64
}

/// One anchor's triangles as grid hits. Triangles are sampled, not just their corners: ARKit's mesh of a flat wall can have long triangles with nothing but air
/// between its vertices, and an obstacle map from vertices alone would have holes exactly where a wall is plainest.
enum Rasterise {
    static let spacing: Float = 0.06

    static func hits(vertices: [SIMD3<Float>], triangles: [UInt32], transform: simd_float4x4) -> [CellHit] {
        var found: [Int32: UInt64] = [:]
        let world = vertices.map { v -> SIMD3<Float> in
            let p = transform * SIMD4(v.x, v.y, v.z, 1)
            return SIMD3(p.x, p.y, p.z)
        }
        func mark(_ p: SIMD3<Float>) {
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite,
                  let i = ObstacleGrid.index(x: p.x, z: p.z), let b = ObstacleGrid.bit(y: p.y) else { return }
            found[Int32(i), default: 0] |= b
        }
        var t = 0
        while t + 2 < triangles.count {
            let ia = Int(triangles[t]), ib = Int(triangles[t + 1]), ic = Int(triangles[t + 2])
            t += 3
            guard ia < world.count, ib < world.count, ic < world.count else { continue }
            let a = world[ia], b = world[ib], c = world[ic]
            guard ObstacleGrid.sane(a.x + a.y + a.z), ObstacleGrid.sane(b.x + b.y + b.z), ObstacleGrid.sane(c.x + c.y + c.z) else { continue }
            let longest = max(simd_length(b - a), max(simd_length(c - b), simd_length(a - c)))
            let n = min(128, max(1, Int((longest / spacing).rounded(.up))))
            if n == 1 { mark(a); mark(b); mark(c); continue }
            for i in 0...n {
                for j in 0...(n - i) {
                    let u = Float(i) / Float(n), v = Float(j) / Float(n)
                    mark(a + (b - a) * u + (c - a) * v)
                }
            }
        }
        return found.map { CellHit(index: $0.key, mask: $0.value) }
    }
}

/// Every anchor's hits, so an anchor ARKit updates or removes takes its old surfaces with it.
struct ObstacleStore {
    private var anchors: [UUID: [CellHit]] = [:]

    mutating func set(_ id: UUID, _ hits: [CellHit]) { anchors[id] = hits }
    mutating func remove(_ id: UUID) { anchors[id] = nil }

    func grid() -> ObstacleGrid {
        var g = ObstacleGrid()
        for hits in anchors.values { g.add(hits) }
        return g
    }
}

/// The height band a person's body can hit: above the floor (not the floor itself, or its bumps) up to just over their head. Above that is the ceiling and lamps, which a person fits under.
/// 25 cm: the first real run had readings of 0-30 cm everywhere at 10-20 cm high, so the house never showed, in a room the person walked 1.3 m across. Which means anything lower, a low stool,
/// a bag, a pet, doesn't fade the house. The window says so.
enum BodyBand {
    static let aboveFloor: Float = 0.25
    static let overHead: Float = 0.2

    static func low(floorY: Float) -> Float { floorY + aboveFloor }
    static func high(head: Float) -> Float { head + overHead }
}
