// Bakes a world's light. Reads a visual.g1h of version 1 and writes version 2: path-traced daylight, bounce and lamps in lightmaps on flat surfaces and per vertex on the rest, generated wood,
// tile, paint and fabric multiplied in, and a reflection probe. Nothing needs a live light after this.
//
//   avp/house_app/bake/build.sh && ~/.cache/g1house-swiftpm/house-bake <in.g1h> <out.g1h> [--spp 1024] [--sun azimuth,elevation] [--exposure x] [--probes-from baked.g1h]
import CoreGraphics
import Foundation
import ImageIO
import simd
import UniformTypeIdentifiers

var args = Array(CommandLine.arguments.dropFirst())
func option(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    let v = args[i + 1]
    args.removeSubrange(i...(i + 1))
    return v
}
let spp = Int(option("--spp") ?? "") ?? 1024
let sunOption = option("--sun")
let exposureOption = option("--exposure").flatMap(Float.init)
var densityScale = Float(option("--detail") ?? "") ?? 1
/// MB of lightmapped textures, with mips: past it, every chart's texels grow until it fits. An M5 headset has the memory; a whole app with a world and a robot has other things in it.
let textureBudgetMB = Float(option("--texture-budget") ?? "") ?? 150
/// --drop robot,prop: a world for an app that draws those itself. They're never in the way of the light either way.
let dropKinds = Set((option("--drop") ?? "").split(separator: ",").map(String.init))
/// --probes-from <baked.g1h>: re-trace only the rooms' light probes, into a copy of that baked world (written to <out.g1h>); its lightmaps, meshes and every other texture
/// are kept byte for byte. The light is traced as a full bake does, since the exposure and white balance come from the walls' light.
let probesFrom = option("--probes-from")
guard args.count == 2 else {
    print("usage: house-bake <in.g1h> <out.g1h> [--spp n] [--sun azimuth,elevation] [--exposure x] [--detail scale]")
    exit(2)
}
let t0 = Date()
func log(_ s: String) { print(String(format: "%6.1f s  ", Date().timeIntervalSince(t0)) + s) }

let detailDir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["BAKE_DETAIL"] ?? (NSHomeDirectory() + "/.cache/g1house/textures/detail"))
let loadedDetail = loadDetailMaps(detailDir)
let asset = try HouseAsset.load(URL(fileURLWithPath: args[0]))
let source = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: args[0])).subdata(in: 12..<(12 + Int(Data(contentsOf: URL(fileURLWithPath: args[0])).withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) })))) as! [String: Any]
log("read \(asset.meshes.count) groups, \(asset.header.triangles) triangles; generated detail maps: \(loadedDetail.isEmpty ? "none, procedural only" : loadedDetail.joined(separator: " "))")

// ---- what blocks light, and what colour it comes back
var occV: [SIMD3<Float>] = [], occI: [UInt32] = [], occA: [SIMD3<Float>] = []
for m in asset.meshes where !["sky", "glass", "robot", "prop"].contains(m.group.kind) {
    let k = UInt32(occV.count)
    occV += m.positions
    occI += m.indices.map { $0 + k }
    let lin = SIMD3(toLinear(m.group.rgba[0]), toLinear(m.group.rgba[1]), toLinear(m.group.rgba[2]))
    // the mean of the patterns on it: floorboards are darker than their base colour
    let a = m.group.kind == "floor" ? lin * 0.78 : lin
    occA += [SIMD3<Float>](repeating: plausible(a), count: m.indices.count / 3)
}

var rig = LightRig()
var sunAz: Float = 215, sunEl: Float = 38
if let sun = source["sun"] as? [String: Double] {
    sunAz = Float(sun["azimuth_deg"] ?? Double(sunAz))
    sunEl = Float(sun["elevation_deg"] ?? Double(sunEl))
}
if let s = sunOption?.split(separator: ",").compactMap({ Float($0) }), s.count == 2 { sunAz = s[0]; sunEl = s[1] }
// azimuth: degrees from east (+x) towards north (-z here). The direction to the sun.
rig.sunDir = simd_normalize(SIMD3(cos(sunEl * .pi / 180) * cos(sunAz * .pi / 180), sin(sunEl * .pi / 180), -cos(sunEl * .pi / 180) * sin(sunAz * .pi / 180)))
// Lamps on low, for the rooms the daylight doesn't reach: a person doesn't notice them until they're in the hall.
// About 3200 K: warm, but at 2700 K a white bathroom lit only by its lamp came out olive. At its own height (`z`, a sloping ceiling's), or under the flat ceiling.
rig.lamps = asset.header.lamps.map { (SIMD3($0.x, ($0.z ?? asset.header.wallHeight) - 0.03, -$0.y), SIMD3<Float>(1.0, 0.87, 0.72) * 5.0) }
let tracer = try Tracer(vertices: occV, indices: occI, albedo: occA, rig: rig)
log("\(occI.count / 3) triangles in the ray tracer; sun az \(sunAz) el \(sunEl); \(rig.lamps.count) lamps")

// ---- flat, big and few triangles: a chart in a lightmap. The rest: light per vertex.
struct Chart {
    var group: Int
    var triangles: [Int]            // index of the triangle's first index in the group
    var origin: SIMD3<Float>
    var uAxis: SIMD3<Float>, vAxis: SIMD3<Float>, normal: SIMD3<Float>
    var width: Float, height: Float
    var finish: Finish
    var base: SIMD3<Float>
    // light lattice
    var lightW = 0, lightH = 0
    var light: [SIMD3<Float>] = []
    var valid: [Bool] = []
    // place in the atlas
    var atlas = 0
    var px = 0, py = 0, pw = 0, ph = 0
    var density: Float = 0
}

struct Weld: Hashable { var x: Int32, y: Int32, z: Int32 }
func weld(_ p: SIMD3<Float>) -> Weld { Weld(x: Int32((p.x * 500).rounded()), y: Int32((p.y * 500).rounded()), z: Int32((p.z * 500).rounded())) }

let minChartArea: Float = 0.03, minTriangleArea: Float = 0.0035, minChartSide: Float = 0.07
var charts: [Chart] = []
var charted: [[Bool]] = []
var finishOf: [Finish] = []
let materialField = (source["groups"] as? [[String: Any]])?.map { $0["material"] as? String } ?? []
for (gi, m) in asset.meshes.enumerated() {
    let g = m.group
    let finish = guessFinish(kind: g.kind, name: g.name, material: gi < materialField.count ? materialField[gi] : nil, rgba: g.rgba, metallic: g.metallic)
    finishOf.append(finish)
    let triCount = m.indices.count / 3
    var flag = [Bool](repeating: false, count: triCount)
    defer { charted.append(flag) }
    if ["sky", "glass", "robot", "prop"].contains(g.kind) { continue }
    // Coplanar triangles that touch: union-find over shared corners, per plane.
    struct Plane: Hashable { var nx: Int32, ny: Int32, nz: Int32, d: Int32 }
    var byPlane: [Plane: [Int]] = [:]
    for t in 0..<triCount {
        let a = m.positions[Int(m.indices[3 * t])], b = m.positions[Int(m.indices[3 * t + 1])], c = m.positions[Int(m.indices[3 * t + 2])]
        var n = simd_cross(b - a, c - a)
        let l = simd_length(n)
        guard l > 1e-7 else { continue }
        n /= l
        let key = Plane(nx: Int32((n.x * 60).rounded()), ny: Int32((n.y * 60).rounded()), nz: Int32((n.z * 60).rounded()), d: Int32((simd_dot(n, a) * 200).rounded()))
        byPlane[key, default: []].append(t)
    }
    for (_, tris) in byPlane {
        var parent = Array(tris.indices)
        func find(_ i: Int) -> Int {
            var r = i
            while parent[r] != r { r = parent[r] }
            var c = i
            while parent[c] != r { (parent[c], c) = (r, parent[c]) }
            return r
        }
        var corner: [Weld: Int] = [:]
        for (k, t) in tris.enumerated() {
            for j in 0..<3 {
                let w = weld(m.positions[Int(m.indices[3 * t + j])])
                if let o = corner[w] { parent[find(k)] = find(o) } else { corner[w] = k }
            }
        }
        var parts: [Int: [Int]] = [:]
        for (k, t) in tris.enumerated() { parts[find(k), default: []].append(t) }
        for (_, part) in parts {
            var area: Float = 0
            for t in part {
                let a = m.positions[Int(m.indices[3 * t])], b = m.positions[Int(m.indices[3 * t + 1])], c = m.positions[Int(m.indices[3 * t + 2])]
                area += simd_length(simd_cross(b - a, c - a)) / 2
            }
            guard area >= minChartArea, area / Float(part.count) >= minTriangleArea else { continue }
            let t0 = part[0]
            let a = m.positions[Int(m.indices[3 * t0])], b = m.positions[Int(m.indices[3 * t0 + 1])], c = m.positions[Int(m.indices[3 * t0 + 2])]
            let n = simd_normalize(simd_cross(b - a, c - a))
            // The tightest box round it, trying the world's axes and each edge's direction: a rectangle's long diagonal isn't what a board runs along, and a tilted chart wastes most of its texture.
            var directions: [SIMD3<Float>] = [SIMD3(1, 0, 0), SIMD3(0, 0, 1), SIMD3(0, 1, 0)]
            for t in part.prefix(24) {
                let p0 = m.positions[Int(m.indices[3 * t])], p1 = m.positions[Int(m.indices[3 * t + 1])], p2 = m.positions[Int(m.indices[3 * t + 2])]
                directions += [p1 - p0, p2 - p1, p0 - p2]
            }
            var u = SIMD3<Float>(1, 0, 0), v = SIMD3<Float>(0, 1, 0)
            var lo = SIMD2<Float>(repeating: 0), hi = SIMD2<Float>(repeating: 0)
            var bestArea = Float.infinity
            for dir in directions {
                let inPlane = dir - n * simd_dot(dir, n)
                guard simd_length(inPlane) > 1e-3 else { continue }
                let cu = simd_normalize(inPlane), cv = simd_cross(n, cu)
                var l = SIMD2<Float>(repeating: .infinity), h = SIMD2<Float>(repeating: -.infinity)
                for t in part {
                    for j in 0..<3 {
                        let p = m.positions[Int(m.indices[3 * t + j])]
                        let q = SIMD2(simd_dot(p, cu), simd_dot(p, cv))
                        l = simd_min(l, q); h = simd_max(h, q)
                    }
                }
                let area = (h.x - l.x) * (h.y - l.y)
                if area < bestArea * 0.995 {
                    bestArea = area
                    u = cu; v = cv; lo = l; hi = h
                }
            }
            // long side along u: that's what grain runs along
            if hi.y - lo.y > hi.x - lo.x {
                (u, v) = (v, -u)
                let l2 = SIMD2(lo.y, -hi.x), h2 = SIMD2(hi.y, -lo.x)
                lo = l2; hi = h2
            }
            // A sliver isn't a surface: the facets of a curtain's folds or a window frame's edge. Their vertices carry their light well enough.
            guard min(hi.x - lo.x, hi.y - lo.y) >= minChartSide else { continue }
            let origin = a + u * (lo.x - simd_dot(a, u)) + v * (lo.y - simd_dot(a, v))
            let base = plausible(SIMD3(toLinear(g.rgba[0]), toLinear(g.rgba[1]), toLinear(g.rgba[2])))
            charts.append(Chart(group: gi, triangles: part, origin: origin, uAxis: u, vAxis: v, normal: n, width: hi.x - lo.x, height: hi.y - lo.y, finish: finish, base: base))
            for t in part { flag[t] = true }
        }
    }
}
let chartedTris = charted.enumerated().map { $0.element.filter { $0 }.count }.reduce(0, +)
log("\(charts.count) charts over \(chartedTris) triangles")

// ---- the light on each chart, on a coarse lattice
let lightCell: Float = 0.025
func pointInTriangle(_ p: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>, _ c: SIMD2<Float>, grow: Float) -> Bool {
    func side(_ p: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float {
        let e = b - a
        let l = max(simd_length(e), 1e-6)
        return (e.x * (p.y - a.y) - e.y * (p.x - a.x)) / l
    }
    let s0 = side(p, a, b), s1 = side(p, b, c), s2 = side(p, c, a)
    let up = s0 >= -grow && s1 >= -grow && s2 >= -grow
    let down = s0 <= grow && s1 <= grow && s2 <= grow
    return up || down
}
func closestPoint(_ p: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>, _ c: SIMD2<Float>) -> SIMD2<Float> {
    if pointInTriangle(p, a, b, c, grow: 0) { return p }
    func onSegment(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> SIMD2<Float> {
        let e = b - a
        let t = max(0, min(1, simd_dot(p - a, e) / max(simd_dot(e, e), 1e-9)))
        return a + e * t
    }
    return [onSegment(a, b), onSegment(b, c), onSegment(c, a)].min { simd_length($0 - p) < simd_length($1 - p) }!
}
/// A step of about 1.5 cm from a point on a chart's edge to well inside it.
func inwardStep(_ at: SIMD2<Float>, _ tris: [(SIMD2<Float>, SIMD2<Float>, SIMD2<Float>)]) -> SIMD2<Float> {
    var best = SIMD2<Float>.zero, score: Float = -1
    for k in 0..<16 {
        let a = Float(k) / 16 * 2 * .pi
        let d = SIMD2(cos(a), sin(a)) * 0.015
        let probe = at + d
        if tris.contains(where: { pointInTriangle(probe, $0.0, $0.1, $0.2, grow: -0.004) }) {
            // the direction with the most surface behind it
            let further = at + d * 2
            let s: Float = tris.contains(where: { pointInTriangle(further, $0.0, $0.1, $0.2, grow: 0) }) ? 2 : 1
            if s > score { score = s; best = d }
        }
    }
    return best
}
var samples: [(p: SIMD3<Float>, n: SIMD3<Float>)] = []
var sampleOwner: [(chart: Int, cell: Int)] = []
for c in charts.indices {
    let chart = charts[c]
    let m = asset.meshes[chart.group]
    let cell = max(lightCell, sqrt(chart.width * chart.height) > 6 ? 0.03 : lightCell)
    let w = max(2, Int((chart.width / cell).rounded(.up)) + 1), h = max(2, Int((chart.height / cell).rounded(.up)) + 1)
    charts[c].lightW = w
    charts[c].lightH = h
    charts[c].light = [SIMD3<Float>](repeating: .zero, count: w * h)
    charts[c].valid = [Bool](repeating: false, count: w * h)
    let tri2D = chart.triangles.map { t -> (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>) in
        func f(_ j: Int) -> SIMD2<Float> {
            let p = m.positions[Int(m.indices[3 * t + j])] - chart.origin
            return SIMD2(simd_dot(p, chart.uAxis), simd_dot(p, chart.vAxis))
        }
        return (f(0), f(1), f(2))
    }
    let dx = chart.width / Float(w - 1), dy = chart.height / Float(h - 1)
    for y in 0..<h {
        for x in 0..<w {
            let q = SIMD2(Float(x) * dx, Float(y) * dy)
            guard let host = tri2D.first(where: { pointInTriangle(q, $0.0, $0.1, $0.2, grow: max(dx, dy) * 0.8) }) else { continue }
            // Off a surface's edge and beyond it is the far side of whatever it meets: above the ceiling, the sky. Every point goes where the surface really is, a little in from any edge.
            var at = q
            if !tri2D.contains(where: { pointInTriangle(q, $0.0, $0.1, $0.2, grow: -0.012) }) {
                let centroid = (host.0 + host.1 + host.2) / 3
                var best = host.0, bestD = Float.infinity
                for t in tri2D {
                    let e = closestPoint(q, t.0, t.1, t.2)
                    let d = simd_length(e - q)
                    if d < bestD { bestD = d; best = e }
                }
                _ = centroid
                // in from the edge it was snapped to, along the direction into the nearest triangle
                let inward = inwardStep(best, tri2D)
                at = best + inward
            }
            let p = chart.origin + chart.uAxis * at.x + chart.vAxis * at.y
            samples.append((p, chart.normal))
            sampleOwner.append((c, y * w + x))
        }
    }
}
log("\(samples.count) lattice points")

// A point just inside a wall's end, or under a cabinet, sees back faces: not a surface anyone can see. Its light comes from its neighbours.
var traced = tracer.trace(samples, spp: spp)
/// Contact darkening on top of the traced light: the path tracer has it, but a 2.5 cm lattice blurred, and light per vertex, soften it. Real rooms show it where things meet.
let aoStrength: Float = Float(ProcessInfo.processInfo.environment["BAKE_AO"] ?? "") ?? 0.35
func applyOcclusion(_ light: inout [(rgb: SIMD3<Float>, back: Float)], _ points: [(p: SIMD3<Float>, n: SIMD3<Float>)]) {
    guard aoStrength > 0 else { return }
    let occ = tracer.occlusion(points, spp: 256, distance: 0.35)
    for i in light.indices { light[i].rgb *= max(0, 1 - aoStrength * min(1, occ[i] * 1.6)) }
}
applyOcclusion(&traced, samples)
// A chart wound the wrong way has its lattice inside the thing. A generator's boxes can be, and without face culling nobody would know until its door comes out black.
var backSum = [Float](repeating: 0, count: charts.count), backCount = [Float](repeating: 0, count: charts.count)
for (i, o) in sampleOwner.enumerated() {
    backSum[o.chart] += traced[i].back
    backCount[o.chart] += 1
}
let inverted = charts.indices.filter { backCount[$0] > 0 && backSum[$0] / backCount[$0] > 0.5 }
if !inverted.isEmpty {
    let set = Set(inverted)
    let picks = sampleOwner.indices.filter { set.contains(sampleOwner[$0].chart) }
    let again = tracer.trace(picks.map { i in (samples[i].p, -samples[i].n) }, spp: spp)
    var sumAgain = [Int: Float](), countAgain = [Int: Float]()
    var lightBefore = [Int: Float](), lightAfter = [Int: Float]()
    let lum = SIMD3<Float>(0.2126, 0.7152, 0.0722)
    for (k, i) in picks.enumerated() {
        let c = sampleOwner[i].chart
        sumAgain[c, default: 0] += again[k].back
        countAgain[c, default: 0] += 1
        lightBefore[c, default: 0] += simd_dot(traced[i].rgb, lum)
        lightAfter[c, default: 0] += simd_dot(again[k].rgb, lum)
    }
    // the other side has to be better on both counts: facing out, and lit. What faces a wall sees fewer back faces and no light.
    func better(_ c: Int) -> Bool { sumAgain[c]! / countAgain[c]! < backSum[c] / backCount[c] && lightAfter[c]! > lightBefore[c]! }
    var flippedCharts = 0
    for (k, i) in picks.enumerated() where better(sampleOwner[i].chart) { traced[i] = again[k] }
    for c in inverted where better(c) {
        charts[c].normal = -charts[c].normal
        flippedCharts += 1
    }
    log("\(flippedCharts) charts faced the other way")
}
for (i, o) in sampleOwner.enumerated() {
    guard traced[i].back < 0.25 else { continue }
    charts[o.chart].light[o.cell] = traced[i].rgb
    charts[o.chart].valid[o.cell] = true
}
log("lightmaps traced")

func fillAndSmooth(_ c: inout Chart) {
    let w = c.lightW, h = c.lightH
    // grow valid light outwards, so a texture's filtering never meets black
    for _ in 0..<40 {
        var changed = false
        var next = c.light, nextValid = c.valid
        for y in 0..<h {
            for x in 0..<w where !c.valid[y * w + x] {
                var sum = SIMD3<Float>.zero, n: Float = 0
                for (ax, ay) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1), (x - 1, y - 1), (x + 1, y + 1), (x - 1, y + 1), (x + 1, y - 1)] where ax >= 0 && ay >= 0 && ax < w && ay < h && c.valid[ay * w + ax] {
                    sum += c.light[ay * w + ax]; n += 1
                }
                if n > 0 {
                    next[y * w + x] = sum / n
                    nextValid[y * w + x] = true
                    changed = true
                }
            }
        }
        c.light = next
        c.valid = nextValid
        if !changed { break }
    }
    // a small blur against the path tracer's noise: 5 cm is under any shadow edge worth keeping, and hard sun edges come out soft anyway
    var blurred = c.light
    for y in 0..<h {
        for x in 0..<w {
            var sum = SIMD3<Float>.zero, n: Float = 0
            for ay in max(0, y - 1)...min(h - 1, y + 1) {
                for ax in max(0, x - 1)...min(w - 1, x + 1) {
                    let weight: Float = (ax == x ? 2 : 1) * (ay == y ? 2 : 1)
                    sum += c.light[ay * w + ax] * weight
                    n += weight
                }
            }
            blurred[y * w + x] = sum / n
        }
    }
    c.light = blurred
}
for c in charts.indices { fillAndSmooth(&charts[c]) }
if ProcessInfo.processInfo.environment["BAKE_DEBUG_CHARTS"] != nil {
    let lumW = SIMD3<Float>(0.2126, 0.7152, 0.0722)
    for (i, c) in charts.enumerated() where c.finish.name == "paint" {
        let m = c.light.map { simd_dot($0, lumW) }.reduce(0, +) / Float(max(c.light.count, 1))
        if abs(c.normal.y) < 0.1, min(c.width, c.height) < 0.3, m > 0.9 { print(String(format: "chart %d %@ %.2f x %.2f at %.2f %.2f %.2f n %.2f %.2f %.2f mean %.2f valid %d/%d", i, asset.meshes[c.group].group.name, c.width, c.height, c.origin.x, c.origin.y, c.origin.z, c.normal.x, c.normal.y, c.normal.z, m, c.valid.filter { $0 }.count, c.valid.count)) }
    }
}
// Sky and sun, drawn to match the light they gave: one dome with a picture on it replaces the world's bands of colour.

// ---- the light at every other vertex
var vertexSamples: [(p: SIMD3<Float>, n: SIMD3<Float>)] = []
var vertexOwner: [(g: Int, v: Int)] = []
var vertexLight: [[SIMD3<Float>]] = asset.meshes.map { [SIMD3<Float>](repeating: .zero, count: $0.positions.count) }
for (gi, m) in asset.meshes.enumerated() where m.group.kind != "sky" && m.group.kind != "glass" {
    var used = [Bool](repeating: false, count: m.positions.count)
    for t in 0..<(m.indices.count / 3) where !charted[gi][t] {
        for j in 0..<3 { used[Int(m.indices[3 * t + j])] = true }
    }
    for v in m.positions.indices where used[v] {
        let n = simd_length(m.normals[v]) > 0.5 ? simd_normalize(m.normals[v]) : SIMD3(0, 1, 0)
        vertexSamples.append((m.positions[v] + n * 0.004, n))
        vertexOwner.append((gi, v))
    }
}
log("\(vertexSamples.count) vertices")
let vertexSpp = min(spp, 512)
var vertexTraced = tracer.trace(vertexSamples, spp: vertexSpp)
// An open shell's normal may face into the thing: a vertex that sees mostly back faces is tried the other way.
var flipped: [Int] = []
var vertexFlipped = Set<Int>()
for i in vertexTraced.indices where vertexTraced[i].back > 0.5 { flipped.append(i) }
if !flipped.isEmpty {
    let again = tracer.trace(flipped.map { i in
        let s = vertexSamples[i]
        return (s.p - s.n * 0.008, -s.n)
    }, spp: vertexSpp / 2)
    // Only if that side really is the lit one: folds and shells show back faces from their good side too, and the side towards the wall is dark.
    let lum = SIMD3<Float>(0.2126, 0.7152, 0.0722)
    for (k, i) in flipped.enumerated() where again[k].back < vertexTraced[i].back && simd_dot(again[k].rgb, lum) > simd_dot(vertexTraced[i].rgb, lum) {
        vertexTraced[i] = again[k]
        vertexFlipped.insert(i)
    }
}
var vertexValid: [[Bool]] = asset.meshes.map { [Bool](repeating: true, count: $0.positions.count) }
let vertexUsed = vertexSamples.enumerated().map { i, s in vertexFlipped.contains(i) ? (p: s.p - s.n * 0.008, n: -s.n) : s }
applyOcclusion(&vertexTraced, vertexUsed)
for (i, o) in vertexOwner.enumerated() {
    vertexLight[o.g][o.v] = vertexTraced[i].rgb
    // Inside something from either side: nobody can see this point lit from where it stands, and a triangle that reaches it mustn't go black on the way there.
    vertexValid[o.g][o.v] = vertexTraced[i].back < 0.45
}
// Their light comes from their neighbours on the mesh, spreading until every one has some.
for (gi, m) in asset.meshes.enumerated() where m.group.kind != "sky" && m.group.kind != "glass" {
    guard vertexValid[gi].contains(false) else { continue }
    var valid = vertexValid[gi]
    for _ in 0..<24 {
        var changed = false
        var sum = [SIMD3<Float>](repeating: .zero, count: m.positions.count)
        var count = [Float](repeating: 0, count: m.positions.count)
        for t in 0..<(m.indices.count / 3) where !charted[gi][t] {
            let a = Int(m.indices[3 * t]), b = Int(m.indices[3 * t + 1]), c = Int(m.indices[3 * t + 2])
            for (x, y) in [(a, b), (b, c), (c, a), (b, a), (c, b), (a, c)] where valid[y] && !valid[x] {
                sum[x] += vertexLight[gi][y]
                count[x] += 1
            }
        }
        for v in m.positions.indices where !valid[v] && count[v] > 0 {
            vertexLight[gi][v] = sum[v] / count[v]
            valid[v] = true
            changed = true
        }
        if !changed { break }
    }
}
// Smoothed over each group's triangles, once, against noise. Vertices of the same corner with different normals are left separate: that's an edge.
for (gi, m) in asset.meshes.enumerated() where m.group.kind != "sky" && m.group.kind != "glass" {
    var sum = vertexLight[gi], count = [Float](repeating: 1, count: m.positions.count)
    for t in 0..<(m.indices.count / 3) where !charted[gi][t] {
        let a = Int(m.indices[3 * t]), b = Int(m.indices[3 * t + 1]), c = Int(m.indices[3 * t + 2])
        for (x, y) in [(a, b), (b, c), (c, a), (b, a), (c, b), (a, c)] {
            sum[x] += vertexLight[gi][y] * 0.5
            count[x] += 0.5
        }
    }
    for v in m.positions.indices { vertexLight[gi][v] = sum[v] / count[v] }
}
log("vertices traced")

// ---- exposure: what a person's eye settles on in these rooms
let wallLums = charts.filter { $0.finish.name == "paint" }.flatMap { c in stride(from: 0, to: c.light.count, by: 7).map { simd_dot(c.light[$0], SIMD3(0.2126, 0.7152, 0.0722)) } }.sorted()
let median = wallLums.isEmpty ? 1 : wallLums[wallLums.count / 2]
// radiance off a white wall at that median light, up to about 62% of the screen
// a white wall (albedo 0.82) at the median wall's light to 1.25 in scene-linear: about 205 of 255 through AgX, as a photographer exposes a white room
let exposure = exposureOption ?? (1.35 / max(median * 0.82 / .pi, 0.01))
log(String(format: "median wall irradiance %.3f, exposure %.2f", median, exposure))
// White balance: most of the way to neutral on the walls' average, leaving them a little warm. Eyes do this in any room.
var wallMean = SIMD3<Float>(repeating: 0)
var wallN: Float = 0
for c in charts where c.finish.name == "paint" {
    for i in stride(from: 0, to: c.light.count, by: 7) { wallMean += c.light[i]; wallN += 1 }
}
wallMean /= max(wallN, 1)
let neutral = simd_dot(wallMean, SIMD3(0.2126, 0.7152, 0.0722))
let balance: SIMD3<Float> = {
    let raw = SIMD3(neutral / max(wallMean.x, 1e-4), neutral / max(wallMean.y, 1e-4), neutral / max(wallMean.z, 1e-4))
    // Most of the way, not all: a person's eye adapts, but not so far that a lamp stops looking warm against the daylight, or the shade by a north window cool.
    return SIMD3(pow(raw.x, 0.92), pow(raw.y, 0.92), pow(raw.z, 0.92))
}()
log("white balance \(balance)")

/// AgX (Troy Sobotka's, in Benjamin Wrensch's polynomial fit), as Blender's default view transform: scene-linear light in, display-encoded colour out. It rolls highlights off without
/// skewing their hue the way a per-channel curve does, so a sunlit wall stays the wall's colour and a lamp stays warm. A little saturation back on, which AgX's base look takes out.
let agxPower: Float = Float(ProcessInfo.processInfo.environment["AGX_POWER"] ?? "") ?? 1.3
let agxSaturation: Float = Float(ProcessInfo.processInfo.environment["AGX_SAT"] ?? "") ?? 1.35
func agx(_ c: SIMD3<Float>) -> SIMD3<Float> {
    let r0 = SIMD3<Float>(0.842479062253094, 0.0784335999999992, 0.0792237451477643)
    let r1 = SIMD3<Float>(0.0423282422610123, 0.878468636469772, 0.0791661274605434)
    let r2 = SIMD3<Float>(0.0423756549057051, 0.0784336, 0.879142973793104)
    var v = SIMD3(simd_dot(r0, c), simd_dot(r1, c), simd_dot(r2, c))
    let lo: Float = -12.47393, hi: Float = 4.026069
    v = SIMD3(log2(max(v.x, 1e-10)), log2(max(v.y, 1e-10)), log2(max(v.z, 1e-10)))
    v = (simd_clamp(v, SIMD3(repeating: lo), SIMD3(repeating: hi)) - lo) / (hi - lo)
    let x2 = v * v, x4 = x2 * x2
    var y = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232
    let i0 = SIMD3<Float>(1.19687900512017, -0.0980208811401368, -0.0990297440797205)
    let i1 = SIMD3<Float>(-0.0528968517574562, 1.15190312990417, -0.0989611768448433)
    let i2 = SIMD3<Float>(-0.0529716355144438, -0.0980434501171241, 1.15107367264116)
    y = SIMD3(simd_dot(i0, y), simd_dot(i1, y), simd_dot(i2, y))
    // AgX's "punchy" look: its base is flat by design, for grading. A room needs the contrast and colour back.
    y = simd_clamp(y, SIMD3(repeating: 0), SIMD3(repeating: 1))
    y = SIMD3(pow(y.x, agxPower), pow(y.y, agxPower), pow(y.z, agxPower))
    let luma = simd_dot(y, SIMD3(0.2126, 0.7152, 0.0722))
    y = luma + (y - luma) * agxSaturation
    return simd_clamp(y, SIMD3(repeating: 0), SIMD3(repeating: 1))
}
/// AgX to linear light again, for what's mixed before it's written (the landscape)
func agxLinear(_ c: SIMD3<Float>) -> SIMD3<Float> { let d = agx(c); return SIMD3(toLinear(d.x), toLinear(d.y), toLinear(d.z)) }
func byte(_ d: Float) -> UInt8 { UInt8(max(0, min(255, d * 255 + 0.5))) }

/// A soft shoulder, so a sunlit patch keeps its colour and nothing burns out flat. Linear in, linear out.
func tone(_ x: Float) -> Float {
    let w: Float = 3.2
    return x * (1 + x / (w * w)) / (1 + x)
}
/// Light as a multiplier on albedo, scene-linear: AgX takes it to the display after the albedo's in.
func lit(_ e: SIMD3<Float>) -> SIMD3<Float> { e * balance * exposure / .pi }

/// Real reflectances: no paint reflects more than about 85% (white emulsion is 0.8-0.85), nothing but soot under 3%. A 0.97 wall glared flat and fed the bounce more than any room gets.
func plausible(_ c: SIMD3<Float>) -> SIMD3<Float> {
    let top = max(c.x, max(c.y, c.z))
    var o = top > 0.82 ? c * (0.82 / top) : c
    o = simd_max(o, SIMD3(repeating: 0.025))
    return o
}

let bevelled: Set<String> = ["wood", "plastic", "stone", "ceramic", "gloss", "metal"]
// ---- atlases: one per finish, so one draw call and one material
struct Atlas { var finish: Finish; var width: Int; var height: Int; var charts: [Int] }
var atlases: [Atlas] = []
let byFinish = Dictionary(grouping: charts.indices, by: { charts[$0].finish.name })
let maxAtlas = 4096
while true {
atlases = []
for (name, list) in byFinish.sorted(by: { $0.key < $1.key }) {
    var density = finishes[name]!.density * densityScale
    while true {
        var area = 0
        for c in list {
            let w = Int((charts[c].width / density).rounded(.up)) + 6, h = Int((charts[c].height / density).rounded(.up)) + 6
            area += w * h
        }
        if Float(area) * 1.2 <= Float(maxAtlas * maxAtlas) && list.allSatisfy({ charts[$0].width / density + 6 < Float(maxAtlas) && charts[$0].height / density + 6 < Float(maxAtlas) }) { break }
        density *= 1.15
    }
    // shelves, tallest first, across a power-of-two width
    let order = list.sorted { charts[$0].height > charts[$1].height }
    var area = 0
    for c in list { area += (Int(charts[c].width / density) + 7) * (Int(charts[c].height / density) + 7) }
    var width = 256
    while width * width < Int(Float(area) * 1.15) && width < maxAtlas { width *= 2 }
    width = max(width, min(maxAtlas, (order.map { Int(charts[$0].width / density) + 7 }.max() ?? 0)))
    var pow2 = 256; while pow2 < width { pow2 *= 2 }
    width = pow2
    var x = 0, y = 0, shelf = 0
    for c in order {
        let w = Int((charts[c].width / density).rounded(.up)) + 6, h = Int((charts[c].height / density).rounded(.up)) + 6
        if x + w > width { x = 0; y += shelf; shelf = 0 }
        charts[c].atlas = atlases.count
        charts[c].px = x; charts[c].py = y; charts[c].pw = w; charts[c].ph = h
        charts[c].density = density
        x += w
        shelf = max(shelf, h)
    }
    let height = y + shelf
    atlases.append(Atlas(finish: finishes[name]!, width: width, height: max(height, 4), charts: order))
    log(String(format: "atlas %@: %d x %d, %.1f mm a texel, %d charts", name, width, max(height, 4), density * 1000, list.count))
}
    let mb = Float(atlases.reduce(0) { $0 + $1.width * $1.height }) * 4 * 4 / 3 / 1e6
    if mb <= textureBudgetMB || densityScale > 4 { break }
    densityScale *= 1.12
    log(String(format: "atlases %.0f MB, over the %.0f MB budget: texels %.2f times their size", mb, textureBudgetMB, densityScale))
}

func lightAt(_ c: Chart, u: Float, v: Float) -> SIMD3<Float> {
    let fx = max(0, min(Float(c.lightW - 1), u / max(c.width, 1e-5) * Float(c.lightW - 1)))
    let fy = max(0, min(Float(c.lightH - 1), v / max(c.height, 1e-5) * Float(c.lightH - 1)))
    let x0 = Int(fx), y0 = Int(fy), x1 = min(x0 + 1, c.lightW - 1), y1 = min(y0 + 1, c.lightH - 1)
    let a = fx - Float(x0), b = fy - Float(y0)
    let l00 = c.light[y0 * c.lightW + x0], l10 = c.light[y0 * c.lightW + x1], l01 = c.light[y1 * c.lightW + x0], l11 = c.light[y1 * c.lightW + x1]
    return (l00 * (1 - a) + l10 * a) * (1 - b) + (l01 * (1 - a) + l11 * a) * b
}

func pngData(_ pixels: inout [UInt8], width: Int, height: Int) -> Data {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let image = pixels.withUnsafeMutableBytes { raw -> CGImage in
        CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!.makeImage()!
    }
    let out = NSMutableData()
    let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, image, nil)
    CGImageDestinationFinalize(dest)
    return out as Data
}

var textures: [(meta: [String: Any], data: Data)] = []
// atlas textures
var atlasTexture: [Int] = []
let roughFinishes: Set<String> = ["wood-floor", "stone", "metal", "tile", "metro", "wood"]
var roughTexture: [Int: Int] = [:]
for (ai, atlas) in atlases.enumerated() {
    var pixels = [UInt8](repeating: 255, count: atlas.width * atlas.height * 4)
    pixels.withUnsafeMutableBytes { raw in
        let out = raw.bindMemory(to: UInt8.self)
        let base = UnsafeMutablePointer(out.baseAddress!)
        let w = atlas.width
        DispatchQueue.concurrentPerform(iterations: atlas.charts.count) { k in
            let c = charts[atlas.charts[k]]
            for y in 0..<c.ph {
                for x in 0..<c.pw {
                    // 3 texels of gutter all round, repeating the edge, for filtering and mip levels
                    let cu = max(0, min(Float(c.pw - 6), Float(x - 3) + 0.5)) * c.density
                    let cv = max(0, min(Float(c.ph - 6), Float(y - 3) + 0.5)) * c.density
                    let u = min(cu, c.width), v = min(cv, c.height)
                    let p = c.origin + c.uAxis * u + c.vAxis * v
                    var a = albedo(c.finish, base: c.base, p: p, u: u, v: v, density: c.density)
                    var e = lit(lightAt(c, u: u, v: v))
                    // A bevel: no real edge is sharp, and a rounded one catches the light the faces either side of it miss. Furniture only (walls meet floors in corners, not edges).
                    // About 4 mm, never thinner than a texel and a half, brighter towards the edge, and on wood and paint a little worn there.
                    if bevelled.contains(c.finish.name), c.group < asset.meshes.count, asset.meshes[c.group].group.kind == "static" {
                        let d = min(min(u, c.width - u), min(v, c.height - v))
                        let band = max(0.004, c.density * 1.5)
                        if d < band {
                            let t = 1 - d / band
                            e *= 1 + 0.22 * t * (0.6 + 0.4 * max(0, c.normal.y + 0.3))
                            if c.finish.name == "wood" || c.finish.name == "plastic" { a = a * (1 - 0.35 * t) + plausible(a * 1.35) * (0.35 * t) }
                        }
                    }
                    let at = ((c.py + y) * w + c.px + x) * 4
                    let colour = agx(a * e)
                    base[at] = byte(colour.x)
                    base[at + 1] = byte(colour.y)
                    base[at + 2] = byte(colour.z)
                }
            }
        }
    }
    // What no chart covers: the mean of what they do, not white, or its mip levels bleed a pale edge round every chart seen from afar.
    do {
        var sum = SIMD3<Double>.zero, n = 0.0
        var covered = [Bool](repeating: false, count: atlas.width * atlas.height)
        for k in atlas.charts {
            let c = charts[k]
            for y in c.py..<min(c.py + c.ph, atlas.height) {
                for x in c.px..<min(c.px + c.pw, atlas.width) {
                    covered[y * atlas.width + x] = true
                    let at = (y * atlas.width + x) * 4
                    sum += SIMD3(Double(pixels[at]), Double(pixels[at + 1]), Double(pixels[at + 2]))
                    n += 1
                }
            }
        }
        let mean = sum / max(n, 1)
        for i in covered.indices where !covered[i] {
            pixels[4 * i] = UInt8(mean.x); pixels[4 * i + 1] = UInt8(mean.y); pixels[4 * i + 2] = UInt8(mean.z)
        }
    }
    let png = pngData(&pixels, width: atlas.width, height: atlas.height)
    atlasTexture.append(textures.count)
    textures.append((["name": "atlas-\(atlas.finish.name)", "width": atlas.width, "height": atlas.height, "mips": true], png))
    log("composed \(atlas.finish.name): \(png.count / 1024) KB PNG, \(atlas.width * atlas.height * 4 * 4 / 3 / 1024 / 1024) MB in memory")
    // Roughness that varies, at half resolution in the same layout, for the finishes whose reflections people see: a floor, a worktop, steel, tiles, furniture wood.
    if roughFinishes.contains(atlas.finish.name) {
        let rw = max(1, atlas.width / 2), rh = max(1, atlas.height / 2)
        var rough = [UInt8](repeating: UInt8(min(255, atlas.finish.roughness * 255)), count: rw * rh * 4)
        rough.withUnsafeMutableBytes { raw in
            let out = raw.bindMemory(to: UInt8.self).baseAddress!
            DispatchQueue.concurrentPerform(iterations: atlas.charts.count) { k in
                let c = charts[atlas.charts[k]]
                for y in (c.py / 2)..<min((c.py + c.ph) / 2 + 1, rh) {
                    for x in (c.px / 2)..<min((c.px + c.pw) / 2 + 1, rw) {
                        let u = min(max(0, (Float(2 * x - c.px - 3) + 1) * c.density), c.width), v = min(max(0, (Float(2 * y - c.py - 3) + 1) * c.density), c.height)
                        let p = c.origin + c.uAxis * u + c.vAxis * v
                        let r = max(0.04, min(1, c.finish.roughness * roughnessBreakup(c.finish, p: p, u: u, v: v)))
                        let at = (y * rw + x) * 4
                        out[at] = UInt8(r * 255 + 0.5); out[at + 1] = out[at]; out[at + 2] = out[at]
                    }
                }
            }
        }
        roughTexture[ai] = textures.count
        textures.append((["name": "rough-\(atlas.finish.name)", "width": rw, "height": rh, "mips": true], pngData(&rough, width: rw, height: rh)))
    }
}

// ---- the palette, for light per vertex: 8 x 2 texels per colour. u along a block is how much light, sampled at levels that crowd towards the dark, each texel AgX's display of that light on
// that colour; v is how warm. Filtering between neighbouring texels follows AgX's curve closely, and there are no vertices to split.
let paletteSteps = 8, paletteMax: Float = 3.0
func paletteLevel(_ k: Int) -> Float { paletteMax * pow(Float(k) / Float(paletteSteps - 1), 2) }
let coolTint = SIMD3<Float>(0.95, 0.99, 1.05), warmTint = SIMD3<Float>(1.13, 0.99, 0.82)
/// Bright colours can't show more than white: what full level means for each, so level stays light and light stays right.
func paletteRange(_ colour: SIMD3<Float>) -> Float {
    let top = max(max(colour.x, colour.y), colour.z) * 1.13
    return min(1.45, 1 / max(top, 0.05))
}
struct Key: Hashable { var c: SIMD3<Int32>; var finish: String }
var paletteIndex: [Key: Int] = [:]
var paletteColours: [SIMD3<Float>] = []
func paletteSlot(_ g: HouseHeader.Group, _ f: Finish) -> Int {
    let c = SIMD3(Int32((g.rgba[0] * 255).rounded()), Int32((g.rgba[1] * 255).rounded()), Int32((g.rgba[2] * 255).rounded()))
    let key = Key(c: c, finish: f.name)
    if let i = paletteIndex[key] { return i }
    let i = paletteColours.count
    paletteIndex[key] = i
    paletteColours.append(plausible(SIMD3(toLinear(g.rgba[0]), toLinear(g.rgba[1]), toLinear(g.rgba[2]))))
    return i
}

// ---- the output: chunks in space, so what's behind you can be culled
struct OutGroup {
    var name: String, kind: String, rgba: [Float], finish: Finish?
    var positions: [SIMD3<Float>] = [], normals: [SIMD3<Float>] = [], uvs: [SIMD2<Float>] = [], indices: [UInt32] = []
    var texture: Int?
    var roughness: Int?
    var map: [Int: UInt32] = [:]
}
var out: [String: OutGroup] = [:]
let chunkSize: Float = 4
func chunkKey(_ p: SIMD3<Float>) -> String { "\(Int((p.x / chunkSize).rounded(.down))),\(Int((p.z / chunkSize).rounded(.down)))" }

// charts: their own vertices
for c in charts.indices {
    let chart = charts[c]
    let m = asset.meshes[chart.group]
    let atlas = atlases[chart.atlas]
    let kept = ["floor", "tile", "wall", "ceiling", "robot", "prop"].contains(m.group.kind) ? m.group.kind : "static"
    let key = "\(atlas.finish.name)-\(kept)" + (kept == "prop" || kept == "robot" ? "-\(m.group.name)" : "")
    var g = out[key] ?? OutGroup(name: key, kind: kept, rgba: m.group.rgba, finish: atlas.finish, texture: atlasTexture[chart.atlas], roughness: roughTexture[chart.atlas])
    g.map = [:]
    for t in chart.triangles {
        for j in 0..<3 {
            let v = Int(m.indices[3 * t + j])
            if let k = g.map[v] {
                g.indices.append(k)
                continue
            }
            let q = m.positions[v] - chart.origin
            let u = simd_dot(q, chart.uAxis), w = simd_dot(q, chart.vAxis)
            let px = Float(chart.px) + 3 + u / chart.density, py = Float(chart.py) + 3 + w / chart.density
            g.map[v] = UInt32(g.positions.count)
            g.indices.append(UInt32(g.positions.count))
            g.positions.append(m.positions[v])
            g.normals.append(chart.normal)
            g.uvs.append(SIMD2(px / Float(atlas.width), py / Float(atlas.height)))
        }
    }
    out[key] = g
}
// everything else: palette UVs
var paletteUses: [(group: String, index: Int)] = []
struct PendingUV { var group: String; var at: Int; var slot: Int; var level: Float; var warm: Float }
var pending: [PendingUV] = []
for (gi, m) in asset.meshes.enumerated() {
    let g = m.group
    if g.kind == "sky" || g.kind == "glass" {
        out["\(g.name)#\(gi)"] = OutGroup(name: g.name, kind: g.kind, rgba: g.rgba, finish: nil, positions: m.positions, normals: m.normals, uvs: [], indices: m.indices, texture: nil)
        continue
    }
    let finish = finishOf[gi]
    let slot = paletteSlot(g, finish)
    for t in 0..<(m.indices.count / 3) where !charted[gi][t] {
        let a = m.positions[Int(m.indices[3 * t])], b = m.positions[Int(m.indices[3 * t + 1])], c = m.positions[Int(m.indices[3 * t + 2])]
        let centre = (a + b + c) / 3
        // what moves stays apart from what's built: a robot or a prop may be hidden as a whole
        let moving = g.kind == "robot" || g.kind == "prop"
        let key = moving ? "\(g.kind)-\(g.name)-\(finish.name)" : "\(finish.name)-v-\(chunkKey(centre))"
        var o = out[key] ?? OutGroup(name: moving ? g.name : key, kind: moving ? g.kind : "static", rgba: g.rgba, finish: finish)
        if o.map.isEmpty && !o.positions.isEmpty { /* keeps building */ }
        for j in 0..<3 {
            let v = Int(m.indices[3 * t + j])
            let mapKey = gi << 40 | v
            if let k = o.map[mapKey] {
                o.indices.append(k)
                continue
            }
            let e = lit(vertexLight[gi][v])
            let lum = simd_dot(e, SIMD3(0.2126, 0.7152, 0.0722))
            // where on the block: the inverse of paletteLevel, 0 to steps - 1
            let level = sqrt(max(0, min(1, lum / paletteMax))) * Float(paletteSteps - 1)
            // how warm: the red-to-blue ratio this light has, between the two tints'
            let warm = max(0, min(1, (e.x / max(e.z, 1e-3) - 0.905) / (1.378 - 0.905)))
            o.map[mapKey] = UInt32(o.positions.count)
            o.indices.append(UInt32(o.positions.count))
            o.positions.append(m.positions[v])
            o.normals.append(m.normals[v])
            pending.append(PendingUV(group: key, at: o.uvs.count, slot: slot, level: level, warm: warm))
            o.uvs.append(.zero)
        }
        out[key] = o
    }
}
// the palette texture, now its size is known
let blocks = paletteColours.count
let perRow = 256 / paletteSteps
let palWidth = min(perRow, max(1, blocks)) * paletteSteps, palRows = max(1, (blocks + perRow - 1) / perRow), palHeight = palRows * 2
if blocks > 0 {
    var pixels = [UInt8](repeating: 255, count: palWidth * palHeight * 4)
    for (i, colour) in paletteColours.enumerated() {
        let bx = (i % perRow) * paletteSteps, by = (i / perRow) * 2
        for k in 0..<paletteSteps {
            for (y, tint) in [(0, coolTint), (1, warmTint)] {
                let c = agx(colour * tint * paletteLevel(k))
                let at = ((by + y) * palWidth + bx + k) * 4
                pixels[at] = byte(c.x); pixels[at + 1] = byte(c.y); pixels[at + 2] = byte(c.z)
            }
        }
    }
    let png = pngData(&pixels, width: palWidth, height: palHeight)
    let palTex = textures.count
    textures.append((["name": "palette", "width": palWidth, "height": palHeight, "mips": false], png))
    for p in pending {
        let bx = (p.slot % perRow) * paletteSteps, by = (p.slot / perRow) * 2
        // between the texel centres of its block, and never past them
        let u = (Float(bx) + 0.5 + p.level) / Float(palWidth), v = (Float(by) + 0.5 + p.warm) / Float(palHeight)
        out[p.group]!.uvs[p.at] = SIMD2(u, v)
        out[p.group]!.texture = palTex
    }
    log("palette: \(blocks) colours, \(palWidth) x \(palHeight)")
}

// ---- the reflection probe: what the room looks like from about the middle, at eye height
let f = asset.header.footprint
let centre = SIMD3((f[0] + f[1]) / 2, 1.5, -(f[2] + f[3]) / 2)
let probeW = 192, probeH = 96
var probeRays: [(p: SIMD3<Float>, n: SIMD3<Float>)] = []
for y in 0..<probeH {
    for x in 0..<probeW {
        let lon = (Float(x) + 0.5) / Float(probeW) * 2 * .pi, lat = (Float(y) + 0.5) / Float(probeH) * .pi
        probeRays.append((centre, SIMD3(sin(lat) * sin(lon), cos(lat), sin(lat) * cos(lon))))
    }
}
let probe = tracer.trace(probeRays, spp: 256, radianceMode: true)
var probePixels = [UInt8](repeating: 255, count: probeW * probeH * 4)
for i in probe.indices {
    let l = probe[i].rgb * balance * exposure
    let d = agx(l)
    probePixels[4 * i] = byte(d.x); probePixels[4 * i + 1] = byte(d.y); probePixels[4 * i + 2] = byte(d.z)
}
let probeTex = textures.count
textures.append((["name": "probe", "width": probeW, "height": probeH, "mips": false], pngData(&probePixels, width: probeW, height: probeH)))
// A probe per room, at chest height, as near its middle as is open: what moves (the robot, what it carries) is lit by the room it's in, not by the flat's average.
// The middle of a room's rectangle can be inside a wall (b11_201's hall) or a wardrobe (j3_4), where every ray hits a back face and the probe came out black:
// points over the rectangle are tried, nearest the middle first, at 1.25 and 1.6 m, and the first that isn't inside anything is used.
// A room that's black from anywhere (a closet with no door and no lamp) gets no probe: what's there is lit by the nearest room that has one.
var roomProbes: [[String: Any]] = []
var probePictures: [(room: String, data: Data, x: Float, y: Float)] = []
func sphere(_ at: SIMD3<Float>, _ w: Int, _ h: Int) -> [(p: SIMD3<Float>, n: SIMD3<Float>)] {
    var rays: [(p: SIMD3<Float>, n: SIMD3<Float>)] = []
    for y in 0..<h {
        for x in 0..<w {
            let lon = (Float(x) + 0.5) / Float(w) * 2 * .pi, lat = (Float(y) + 0.5) / Float(h) * .pi
            rays.append((at, SIMD3(sin(lat) * sin(lon), cos(lat), sin(lat) * cos(lon))))
        }
    }
    return rays
}
for room in asset.header.rooms {
    let mid = SIMD2((room.x0 + room.x1) / 2, (room.y0 + room.y1) / 2)
    var spots: [SIMD3<Float>] = []
    for i in 0..<5 {
        for j in 0..<5 {
            let x = room.x0 + (room.x1 - room.x0) * (0.1 + 0.2 * Float(i)), y = room.y0 + (room.y1 - room.y0) * (0.1 + 0.2 * Float(j))
            for h in [Float(1.25), 1.6] { spots.append(SIMD3(x, h, -y)) }
        }
    }
    spots.sort { simd_distance(SIMD2($0.x, -$0.z), mid) + abs($0.y - 1.25) * 0.3 < simd_distance(SIMD2($1.x, -$1.z), mid) + abs($1.y - 1.25) * 0.3 }
    spots.insert(SIMD3(mid.x, 1.25, -mid.y), at: 0)
    var at = spots[0], best: Float = 2
    for s in spots {
        let quick = tracer.trace(sphere(s, 32, 16), spp: 1, radianceMode: true)
        let back = quick.map(\.back).reduce(0, +) / Float(quick.count)
        if back < best { best = back; at = s }
        if back < 0.02 { break }
    }
    let r = tracer.trace(sphere(at, 128, 64), spp: 64, radianceMode: true)
    var px = [UInt8](repeating: 255, count: 128 * 64 * 4)
    var sum = 0
    for i in r.indices {
        let l = r[i].rgb * balance * exposure
        let d = agx(l)
        px[4 * i] = byte(d.x); px[4 * i + 1] = byte(d.y); px[4 * i + 2] = byte(d.z)
        sum += Int(px[4 * i]) + Int(px[4 * i + 1]) + Int(px[4 * i + 2])
    }
    let mean = Float(sum) / Float(r.count * 3)
    let moved = simd_distance(SIMD2(at.x, -at.z), mid)
    if mean < 4 {
        log(String(format: "probe %@: black from every point (back faces %.2f): none, the nearest room's light stands in", room.name, best))
        continue
    }
    if moved > 0.01 || at.y != 1.25 { log(String(format: "probe %@: %.2f m from the middle, at %.2f m (back faces %.2f there)", room.name, moved, at.y, best)) }
    let png = pngData(&px, width: 128, height: 64)
    probePictures.append((room.name, png, at.x, -at.z))
    roomProbes.append(["texture": textures.count, "x": at.x, "y": -at.z])
    textures.append((["name": "probe-\(room.name)", "width": 128, "height": 64, "mips": false], png))
}
log("probe traced, and \(roomProbes.count) for the rooms")
if let probesFrom {
    try replaceProbes(baked: URL(fileURLWithPath: probesFrom), out: URL(fileURLWithPath: args[1]), pictures: probePictures)
    log("probes written into a copy of \(probesFrom)")
    exit(0)
}

/// A baked world with only its room probes changed: a room whose probe moved gets its new picture (its texture slot reused), one whose probe stayed put keeps its old
/// picture byte for byte, and a room now black from everywhere has none.
func replaceProbes(baked: URL, out: URL, pictures: [(room: String, data: Data, x: Float, y: Float)]) throws {
    let data = try Data(contentsOf: baked)
    func u32(_ at: Int) -> Int { data.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: UInt32.self))) } }
    guard data.prefix(4) == Data("G1HS".utf8), u32(4) == 2 else { throw NSError(domain: "bake", code: 1, userInfo: [NSLocalizedDescriptionKey: "not a baked world"]) }
    let n = u32(8)
    var header = try JSONSerialization.jsonObject(with: data.subdata(in: 12..<(12 + n))) as! [String: Any]
    var meta = header["textures"] as! [[String: Any]]
    let texBytes = meta.reduce(0) { $0 + ($1["bytes"] as! Int) }
    let meshes = data.subdata(in: (12 + n)..<(data.count - texBytes))
    var blobs: [Data] = []
    var at = data.count - texBytes
    for m in meta { let b = m["bytes"] as! Int; blobs.append(data.subdata(in: at..<(at + b))); at += b }
    var probes: [[String: Any]] = []
    let old = (header["probes"] as? [[String: Any]]) ?? []
    for p in pictures {
        let name = "probe-\(p.room)"
        if let o = old.first(where: { (meta[$0["texture"] as! Int]["name"] as? String) == name }),
           abs(((o["x"] as? NSNumber)?.floatValue ?? .nan) - p.x) < 0.001, abs(((o["y"] as? NSNumber)?.floatValue ?? .nan) - p.y) < 0.001 {
            probes.append(o)
            continue
        }
        let slot: Int
        if let i = meta.firstIndex(where: { $0["name"] as? String == name }) { slot = i } else {
            slot = meta.count
            meta.append(["name": name, "width": 128, "height": 64, "mips": false]); blobs.append(Data())
        }
        blobs[slot] = p.data
        meta[slot]["bytes"] = p.data.count
        probes.append(["texture": slot, "x": p.x, "y": p.y])
    }
    header["probes"] = probes
    header["textures"] = meta
    var text = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    text.append(Data(repeating: 0x20, count: (4 - text.count % 4) % 4))
    var file = Data("G1HS".utf8)
    var version = UInt32(2).littleEndian, length = UInt32(text.count).littleEndian
    withUnsafeBytes(of: &version) { file.append(contentsOf: $0) }
    withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
    file.append(text)
    file.append(meshes)
    for b in blobs { file.append(b) }
    try file.write(to: out)
}

/// What's out of the window is seen as the eye sees it from a room: brighter than the room, but with its colour. Its light doesn't depend on the room, so neither does this.
let outdoorExposure: Float = 0.55
// ---- the sky: the same function the light came from (Tracer's sky), with soft clouds, on a dome that doesn't care where you stand
func skyColour(_ d: SIMD3<Float>) -> SIMD3<Float> {
    let t = pow(max(0, min(1, max(d.y, 0))), 0.45)
    var c = SIMD3<Float>(1.35, 1.42, 1.52) * (1 - t) + SIMD3<Float>(0.42, 0.62, 1.05) * t
    let s = max(0, simd_dot(d, simd_normalize(rig.sunDir)))
    c += SIMD3<Float>(1.0, 0.85, 0.65) * pow(s, 12) * 0.5
    c += SIMD3<Float>(1, 0.95, 0.85) * pow(s, 900) * 6
    return c
}
func cloudNoise(_ x: Float, _ y: Float) -> Float { albedoNoise(x, y) }
extension SIMD3 where Scalar == Float {
    var toned: SIMD3<Float> { agxLinear(self) }
}
let skyW = 2048, skyH = 512
var skyPixels = [UInt8](repeating: 255, count: skyW * skyH * 4)
skyPixels.withUnsafeMutableBytes { raw in
    let base = raw.bindMemory(to: UInt8.self).baseAddress!
    DispatchQueue.concurrentPerform(iterations: skyH) { y in
        for x in 0..<skyW {
            let lon = (Float(x) + 0.5) / Float(skyW) * 2 * .pi, el = (1 - (Float(y) + 0.5) / Float(skyH)) * .pi / 2
            let d = SIMD3(cos(el) * sin(lon), sin(el), cos(el) * cos(lon))
            var c = skyColour(d)
            // clouds, flattened towards the horizon as a real layer is
            let scale: Float = 1 / max(d.y + 0.12, 0.12)
            let cover = cloudNoise(d.x * scale * 2.2 + 3, d.z * scale * 2.2 + 7)
            let amount = max(0, min(1, (cover - 0.5) / 0.22)) * max(0, min(1, d.y * 6))
            c = c * (1 - amount) + SIMD3<Float>(1.5, 1.48, 1.45) * amount
            let l = c * outdoorExposure
            let at = (y * skyW + x) * 4
            let shown = agx(l)
            base[at] = byte(shown.x); base[at + 1] = byte(shown.y); base[at + 2] = byte(shown.z)
        }
    }
}
let skyTex = textures.count
textures.append((["name": "sky", "width": skyW, "height": skyH, "mips": true], pngData(&skyPixels, width: skyW, height: skyH)))
do {
    var dome = OutGroup(name: "sky-dome", kind: "sky", rgba: [1, 1, 1, 1], finish: Finish(name: "sky", pattern: .plain, unlit: true, roughness: 1, metallic: 0, specular: 0, culling: "none", density: 1), texture: skyTex)
    let R: Float = 450, rings = 12, seg = 64
    for j in 0...rings {
        for i in 0...seg {
            let u = Float(i) / Float(seg), v = Float(j) / Float(rings)
            let lon = u * 2 * .pi, el = (1 - v) * .pi / 2
            let d = SIMD3(cos(el) * sin(lon), sin(el), cos(el) * cos(lon))
            dome.positions.append(centre + d * R - SIMD3(0, centre.y, 0))
            dome.normals.append(-d)
            dome.uvs.append(SIMD2(u, v))
        }
    }
    for j in 0..<rings {
        for i in 0..<seg {
            let a = UInt32(j * (seg + 1) + i), b = a + 1, c = a + UInt32(seg + 1), d = c + 1
            dome.indices += [a, c, b, b, c, d]
        }
    }
    out["sky-dome"] = dome
    // the world's own bands are replaced. Its ground and hills stay, painted: mottled fields, and each hill's colour going to the sky's at its top, as distance does
    for k in out.keys where k.hasPrefix("sky") && k != "sky-dome" { out[k] = nil }
    let haze = (skyColour(simd_normalize(SIMD3(0.7, 0.03, 0.7))) * outdoorExposure).toned
    for k in out.keys where out[k]!.kind == "sky" && k != "sky-dome" && !out[k]!.name.hasPrefix("houses") {
        var g = out[k]!
        let c = SIMD3(toLinear(g.rgba[0]), toLinear(g.rgba[1]), toLinear(g.rgba[2]))
        let base = c * (outdoorExposure / 0.75)
        if g.name == "ground" {
            let size = 1024
            var px = [UInt8](repeating: 255, count: size * size * 4)
            let span: Float = 700
            px.withUnsafeMutableBytes { raw in
                let b = raw.bindMemory(to: UInt8.self).baseAddress!
                DispatchQueue.concurrentPerform(iterations: size) { y in
                    for x in 0..<size {
                        let wx = (Float(x) / Float(size) - 0.5) * span, wz = (Float(y) / Float(size) - 0.5) * span
                        let fields = albedoNoise(wx * 0.012, wz * 0.012)
                        let fine = albedoNoise(wx * 0.11 + 9, wz * 0.11 + 4)
                        let t = 0.72 + 0.5 * fields + 0.22 * (fine - 0.5)
                        let d = simd_length(SIMD2(wx, wz)) / (span / 2)
                        let fade = max(0, min(1, (d - 0.25) / 0.7))
                        let col = (base * t).toned * (1 - fade) + haze * fade
                        let at = (y * size + x) * 4
                        b[at] = UInt8(toSRGB(col.x) * 255 + 0.5); b[at + 1] = UInt8(toSRGB(col.y) * 255 + 0.5); b[at + 2] = UInt8(toSRGB(col.z) * 255 + 0.5)
                    }
                }
            }
            let tex = textures.count
            textures.append((["name": "ground", "width": size, "height": size, "mips": true], pngData(&px, width: size, height: size)))
            g.texture = tex
            g.finish = Finish(name: "sky", pattern: .plain, unlit: true, roughness: 1, metallic: 0, specular: 0, culling: "none", density: 1)
            g.uvs = g.positions.map { SIMD2(($0.x) / span + 0.5, ($0.z) / span + 0.5) }
            // around the centre of the world's own footprint is close enough: nobody walks to the horizon
            out[k] = g
        } else {
            // A hill or a mountain: a landscape round the horizon. u: the way round, v: up it. Forest low down, rock and snow on what's high, the side facing the sun lit
            // and the other in shade, and the further one hazed into the sky, as distance does.
            let W = 1024, Hh = 128
            let top = g.positions.map(\.y).max() ?? 1, bottom = g.positions.map(\.y).min() ?? 0
            let cx = g.positions.map(\.x).reduce(0, +) / Float(max(g.positions.count, 1)), cz = g.positions.map(\.z).reduce(0, +) / Float(max(g.positions.count, 1))
            let radius = g.positions.map { simd_length(SIMD2($0.x - cx, $0.z - cz)) }.max() ?? 100
            let far: Float = max(0.22, min(0.7, (radius - 60) / 260 + (g.name.contains("far") ? 0.25 : 0)))
            let tall = top - bottom
            let sunFlat = simd_normalize(SIMD2(rig.sunDir.x, rig.sunDir.z))
            var px = [UInt8](repeating: 255, count: W * Hh * 4)
            px.withUnsafeMutableBytes { raw in
                let b = raw.bindMemory(to: UInt8.self).baseAddress!
                DispatchQueue.concurrentPerform(iterations: Hh) { y in
                    for x in 0..<W {
                        let u = Float(x) / Float(W), t = 1 - Float(y) / Float(Hh - 1)       // t: 0 at its foot, 1 at its top
                        let height = bottom + t * tall
                        let th = u * 2 * .pi
                        // a slope's facing: the ridge's own noise gives gullies and spurs, lit by the sun's side
                        let ridge = albedoNoise(u * 40, t * 6) - 0.5
                        let facing = SIMD2(sin(th + ridge * 1.2), cos(th + ridge * 1.2))
                        let light: Float = 0.62 + 0.5 * max(0, simd_dot(-facing, sunFlat)) + 0.25 * ridge
                        let detail = albedoNoise(u * 300, t * 40) * 0.25 + 0.88
                        let forest = SIMD3<Float>(0.13, 0.21, 0.10), meadow = base * 0.9, rock = SIMD3<Float>(0.3, 0.3, 0.29), snow = SIMD3<Float>(0.9, 0.92, 0.95)
                        // what grows where, in metres above the floor's ground: trees to ~300 m above here, rock, and snow above ~600
                        let alt = height + 6
                        var c = alt < 25 ? meadow * 0.8 + forest * 0.2 : forest
                        let rocky = max(0, min(1, (alt - 90 - 30 * ridge) / 60))
                        c = c * (1 - rocky) + rock * rocky
                        let snowy = max(0, min(1, (alt - 130 - 20 * ridge + albedoNoise(u * 120, t * 12) * 30) / 15))
                        c = c * (1 - snowy) + snow * snowy
                        c *= light * detail
                        let col = (c * (outdoorExposure / 0.75) * 1.6).toned * (1 - far) + haze * far
                        let at = (y * W + x) * 4
                        b[at] = UInt8(toSRGB(col.x) * 255 + 0.5); b[at + 1] = UInt8(toSRGB(col.y) * 255 + 0.5); b[at + 2] = UInt8(toSRGB(col.z) * 255 + 0.5)
                    }
                }
            }
            let tex = textures.count
            textures.append((["name": g.name, "width": W, "height": Hh, "mips": true], pngData(&px, width: W, height: Hh)))
            g.texture = tex
            g.finish = Finish(name: "sky", pattern: .plain, unlit: true, roughness: 1, metallic: 0, specular: 0, culling: "none", density: 1)
            g.uvs = g.positions.map { p in
                var u = atan2(p.x - cx, p.z - cz) / (2 * .pi)
                if u < 0 { u += 1 }
                return SIMD2(u, 1 - (p.y - bottom) / max(tall, 0.01) * 0.98 - 0.01)
            }
            out[k] = g
        }
    }
}

// ---- write
var header = source
var groupsJSON: [[String: Any]] = []
var blobs = Data()
var totalTris = 0, robotTris = 0
func append<T>(_ a: [T]) { a.withUnsafeBytes { blobs.append(contentsOf: $0) } }
for (_, g) in out.sorted(by: { $0.key < $1.key }) where !g.indices.isEmpty && !dropKinds.contains(g.kind) {
    var j: [String: Any] = ["name": g.name, "kind": g.kind, "rgba": g.rgba, "vertices": g.positions.count, "triangles": g.indices.count / 3]
    let lo = g.positions.reduce(SIMD3<Float>(repeating: .infinity)) { simd_min($0, $1) }, hi = g.positions.reduce(SIMD3<Float>(repeating: -.infinity)) { simd_max($0, $1) }
    j["lo"] = [lo.x, lo.y, lo.z]; j["hi"] = [hi.x, hi.y, hi.z]
    j["roughness"] = g.finish?.roughness ?? 0.9
    j["metallic"] = g.finish?.metallic ?? 0
    if let f = g.finish, let tex = g.texture {
        j["uv"] = true
        j["texture"] = tex
        j["unlit"] = f.unlit
        j["specular"] = f.specular
        j["culling"] = f.culling
        if let r = g.roughness { j["roughnessTexture"] = r }
    }
    groupsJSON.append(j)
    append(g.positions.flatMap { [$0.x, $0.y, $0.z] })
    append(g.normals.flatMap { [$0.x, $0.y, $0.z] })
    if g.texture != nil, g.finish != nil { append(g.uvs.flatMap { [$0.x, $0.y] }) }
    append(g.indices)
    totalTris += g.indices.count / 3
    if g.kind == "robot" { robotTris += g.indices.count / 3 }
}
header["version"] = 2
header["groups"] = groupsJSON
header["triangles"] = totalTris
header["robotTriangles"] = robotTris
header["baked"] = true
header["probe"] = probeTex
header["probes"] = roomProbes
header["probeExponent"] = 1.0
var meta = [[String: Any]]()
var texBlob = Data()
for t in textures {
    var m = t.meta
    m["bytes"] = t.data.count
    meta.append(m)
    texBlob.append(t.data)
}
header["textures"] = meta
var text = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
text.append(Data(repeating: 0x20, count: (4 - text.count % 4) % 4))
var file = Data("G1HS".utf8)
var version = UInt32(2).littleEndian, length = UInt32(text.count).littleEndian
withUnsafeBytes(of: &version) { file.append(contentsOf: $0) }
withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
file.append(text)
file.append(blobs)
file.append(texBlob)
try file.write(to: URL(fileURLWithPath: args[1]))
let vram = meta.reduce(0) { $0 + ($1["width"] as! Int) * ($1["height"] as! Int) * 4 * (($1["mips"] as! Bool) ? 4 : 3) / 3 }
print(String(format: "%@: %.1f MB, %d triangles (robot %d), %d draw calls, textures %.0f MB in memory", args[1], Double(file.count) / 1e6, totalTris, robotTris, groupsJSON.count, Double(vram) / 1e6))
log("done")
