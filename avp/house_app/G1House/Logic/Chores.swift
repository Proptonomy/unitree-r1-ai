import Foundation
import simd

/// What the app's checklist asks, from where things actually are in the simulation.
struct RobotMeta: Decodable {
    struct Sheet: Decodable { var nx: Int; var ny: Int; var order: [Int] }
    struct Spot: Decodable { var x: Double; var y: Double; var yaw: Double }
    struct Station: Decodable { var x: Double; var y: Double; var yaw: Double; var what: String }
    var sheetGrid: Sheet
    var start: Spot
    var tools: [String: [Double]]
    var crumbs: Int
    var bed: [Double]
    var basket: [Double]
    var counter: [Double]
    var counterTop: Double
    var stairs: [Double]
    var stations: [String: Station]
}

struct ChoreState: Equatable, Sendable {
    var sheetOff: Double = 0        // share of the sheet no longer over the bed
    var pillowInBasket = false
    var crumbsOff = 0
    var crumbsTotal = 0
    var laundryOnStairs = false

    var sheetDone: Bool { sheetOff >= ChoreCheck.sheetDoneShare }
    var crumbsDone: Bool { crumbsTotal > 0 && Double(crumbsOff) >= ChoreCheck.crumbsDoneShare * Double(crumbsTotal) }
    var doneCount: Int { [sheetDone, pillowInBasket, crumbsDone, laundryOnStairs].filter { $0 }.count }
}

struct ChoreCheck {
    static let sheetDoneShare = 0.6, crumbsDoneShare = 0.75
    static let basketRim = 0.68, basketSlack = 0.12, stepAboveFloor = 0.12, crumbMovedM = 0.12
    let bed: [Double], basket: [Double], counter: [Double], counterTop: Double, stairs: [Double]
    /// As things lay at the start. A sheet hangs a third of itself over the bed's sides before anyone touches it, and some crumbs lie past the counter's front edge.
    var sheetOffAtStart = 0.0
    var crumbsAtStart: [SIMD3<Double>] = []

    mutating func remember(sheet: [SIMD3<Double>], crumbs: [SIMD3<Double>]) {
        sheetOffAtStart = rawSheetOff(sheet)
        crumbsAtStart = crumbs
    }

    private func rawSheetOff(_ sheet: [SIMD3<Double>]) -> Double {
        sheet.isEmpty ? 0 : Double(sheet.filter { !inside(bed, $0) }.count) / Double(sheet.count)
    }

    init(_ m: RobotMeta) {
        bed = m.bed; basket = m.basket; counter = m.counter; counterTop = m.counterTop; stairs = m.stairs
    }

    init(bed: [Double], basket: [Double], counter: [Double], counterTop: Double, stairs: [Double]) {
        self.bed = bed; self.basket = basket; self.counter = counter; self.counterTop = counterTop; self.stairs = stairs
    }

    private func inside(_ r: [Double], _ p: SIMD3<Double>) -> Bool { p.x >= r[0] && p.x <= r[1] && p.y >= r[2] && p.y <= r[3] }

    /// sheet: its vertices. A hand holding something counts it as not there yet: carrying the laundry over the stairs isn't having put it down.
    func state(sheet: [SIMD3<Double>], pillow: SIMD3<Double>, pillowHeld: Bool, crumbs: [SIMD3<Double>], laundry: SIMD3<Double>, laundryHeld: Bool) -> ChoreState {
        var s = ChoreState()
        s.sheetOff = max(0, min(1, (rawSheetOff(sheet) - sheetOffAtStart) / max(1 - sheetOffAtStart, 0.01)))
        // a pillow's wider than the basket's opening: it sits in it or on it, its middle over it, or just past its rim
        let opening = [basket[0] - Self.basketSlack, basket[1] + Self.basketSlack, basket[2] - Self.basketSlack, basket[3] + Self.basketSlack]
        s.pillowInBasket = !pillowHeld && inside(opening, pillow) && pillow.z < Self.basketRim
        s.crumbsTotal = crumbs.count
        s.crumbsOff = crumbs.enumerated().filter { i, c in
            let start = i < crumbsAtStart.count ? crumbsAtStart[i] : c
            return c.z < counterTop - 0.05 || simd_length(SIMD2(c.x - start.x, c.y - start.y)) > Self.crumbMovedM
        }.count
        s.laundryOnStairs = !laundryHeld && inside(stairs, laundry) && laundry.z > Self.stepAboveFloor
        return s
    }
}

/// The sheet's cloth grid as a smooth surface: physics has 21 cm between points, and an eye at arm's length sees every corner of that. Catmull-Rom passes through the points, so it doesn't
/// sink into the mattress the way a smoothing filter does.
struct ClothSurface {
    let nx: Int, ny: Int, k: Int
    let fineX: Int, fineY: Int
    let indices: [UInt32]
    private let weightsX: [(i: (Int, Int, Int, Int), w: SIMD4<Float>)]
    private let weightsY: [(i: (Int, Int, Int, Int), w: SIMD4<Float>)]
    private var midX: [SIMD3<Float>]

    private static func weights(_ n: Int, _ k: Int) -> [(i: (Int, Int, Int, Int), w: SIMD4<Float>)] {
        var out: [(i: (Int, Int, Int, Int), w: SIMD4<Float>)] = []
        for cell in 0..<(n - 1) {
            for s in 0..<k {
                let t = Float(s) / Float(k), t2 = t * t, t3 = t2 * t
                let w = SIMD4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)
                out.append(((max(cell - 1, 0), cell, cell + 1, min(cell + 2, n - 1)), w))
            }
        }
        out.append(((max(n - 2, 0), n - 1, n - 1, n - 1), SIMD4(0, 1, 0, 0)))
        return out
    }

    init(nx: Int, ny: Int, k: Int = 3) {
        self.nx = nx; self.ny = ny; self.k = k
        fineX = (nx - 1) * k + 1
        fineY = (ny - 1) * k + 1
        weightsX = Self.weights(nx, k)
        weightsY = Self.weights(ny, k)
        midX = [SIMD3<Float>](repeating: .zero, count: fineX * ny)
        var idx = [UInt32]()
        idx.reserveCapacity((fineX - 1) * (fineY - 1) * 6)
        for i in 0..<(fineX - 1) {
            for j in 0..<(fineY - 1) {
                let a = UInt32(i * fineY + j), b = UInt32((i + 1) * fineY + j), c = UInt32((i + 1) * fineY + j + 1), d = UInt32(i * fineY + j + 1)
                idx += [a, b, c, a, c, d]
            }
        }
        indices = idx
    }

    var vertexCount: Int { fineX * fineY }

    /// grid[i * ny + j]: x index i, y index j. out: position then normal, 6 floats a vertex, x-major as `indices` wants.
    mutating func evaluate(grid: [SIMD3<Float>], into out: UnsafeMutableBufferPointer<Float>) {
        precondition(grid.count == nx * ny && out.count >= vertexCount * 6)
        for fx in 0..<fineX {
            let (a, w) = weightsX[fx]
            for j in 0..<ny {
                midX[fx * ny + j] = grid[a.0 * ny + j] * w[0] + grid[a.1 * ny + j] * w[1] + grid[a.2 * ny + j] * w[2] + grid[a.3 * ny + j] * w[3]
            }
        }
        var fine = [SIMD3<Float>](repeating: .zero, count: fineX * fineY)
        for fx in 0..<fineX {
            for fy in 0..<fineY {
                let (a, w) = weightsY[fy]
                fine[fx * fineY + fy] = midX[fx * ny + a.0] * w[0] + midX[fx * ny + a.1] * w[1] + midX[fx * ny + a.2] * w[2] + midX[fx * ny + a.3] * w[3]
            }
        }
        for fx in 0..<fineX {
            for fy in 0..<fineY {
                let at = fx * fineY + fy
                let dx = fine[min(fx + 1, fineX - 1) * fineY + fy] - fine[max(fx - 1, 0) * fineY + fy]
                let dy = fine[fx * fineY + min(fy + 1, fineY - 1)] - fine[fx * fineY + max(fy - 1, 0)]
                var n = simd_cross(dx, dy)
                let l = simd_length(n)
                n = l > 1e-8 ? n / l : SIMD3(0, 0, 1)
                let p = fine[at]
                out[6 * at] = p.x; out[6 * at + 1] = p.y; out[6 * at + 2] = p.z
                out[6 * at + 3] = n.x; out[6 * at + 4] = n.y; out[6 * at + 5] = n.z
            }
        }
    }
}
