import Foundation
import simd

/// What a group is made of, and how it's drawn. A world can say (`material` in the group); otherwise it's guessed from its kind, name and colour.
struct Finish: Hashable {
    enum Pattern: Hashable { case plain, planks, tiles, paint, grain, weave, rug, art, metro, brushed, stone, leaf }
    var name: String
    var pattern: Pattern
    var unlit: Bool
    var roughness: Float
    var metallic: Float
    var specular: Float
    var culling: String
    var density: Float          // metres per texel of colour in a lightmapped chart
}

let finishes: [String: Finish] = [
    "wood-floor": Finish(name: "wood-floor", pattern: .planks, unlit: false, roughness: 0.32, metallic: 0, specular: 0.5, culling: "back", density: 0.004),
    "tile": Finish(name: "tile", pattern: .tiles, unlit: false, roughness: 0.18, metallic: 0, specular: 0.6, culling: "back", density: 0.004),
    "paint": Finish(name: "paint", pattern: .paint, unlit: true, roughness: 0.9, metallic: 0, specular: 0, culling: "back", density: 0.012),
    "wood": Finish(name: "wood", pattern: .grain, unlit: false, roughness: 0.42, metallic: 0, specular: 0.4, culling: "none", density: 0.006),
    "fabric": Finish(name: "fabric", pattern: .weave, unlit: true, roughness: 0.95, metallic: 0, specular: 0, culling: "none", density: 0.008),
    "metro": Finish(name: "metro", pattern: .metro, unlit: false, roughness: 0.16, metallic: 0, specular: 0.65, culling: "back", density: 0.004),
    "rug": Finish(name: "rug", pattern: .rug, unlit: true, roughness: 0.95, metallic: 0, specular: 0, culling: "none", density: 0.006),
    "art": Finish(name: "art", pattern: .art, unlit: true, roughness: 0.6, metallic: 0, specular: 0, culling: "none", density: 0.004),
    "plastic": Finish(name: "plastic", pattern: .plain, unlit: false, roughness: 0.38, metallic: 0, specular: 0.5, culling: "none", density: 0.012),
    "ceramic": Finish(name: "ceramic", pattern: .plain, unlit: false, roughness: 0.14, metallic: 0, specular: 0.65, culling: "none", density: 0.012),
    "metal": Finish(name: "metal", pattern: .brushed, unlit: false, roughness: 0.32, metallic: 1, specular: 0.5, culling: "none", density: 0.007),
    // a TV's screen, an oven's door, black glass, lacquer: dark and shiny, the room in it
    "gloss": Finish(name: "gloss", pattern: .plain, unlit: false, roughness: 0.1, metallic: 0, specular: 0.9, culling: "none", density: 0.012),
    "stone": Finish(name: "stone", pattern: .stone, unlit: false, roughness: 0.3, metallic: 0, specular: 0.6, culling: "none", density: 0.004),
    "leaf": Finish(name: "leaf", pattern: .leaf, unlit: true, roughness: 0.7, metallic: 0, specular: 0, culling: "none", density: 0.01),
]

func guessFinish(kind: String, name: String, material: String?, rgba: [Float], metallic: Float) -> Finish {
    if let m = material, let f = finishes[m == "floor" ? "wood-floor" : m] { return f }
    switch kind {
    case "floor": return finishes["wood-floor"]!
    case "tile": return finishes["tile"]!
    case "wall", "ceiling": return finishes["paint"]!
    default: break
    }
    if metallic > 0.5 { return finishes["metal"]! }
    let n = name.lowercased()
    for (word, f) in [("wood", "wood"), ("oak", "wood"), ("frame", "wood"), ("walnut", "wood"), ("duvet", "fabric"), ("mattress", "fabric"), ("cushion", "fabric"), ("linen", "fabric"), ("rug", "fabric"), ("curtain", "fabric"), ("fabric", "fabric"), ("sheet", "fabric"), ("towel", "fabric"), ("sofa", "fabric"), ("pillow", "fabric"), ("art", "art"), ("steel", "metal"), ("chrome", "metal"), ("metal", "metal"), ("black_glass", "gloss"), ("screen", "gloss"), ("tv", "gloss"), ("gloss", "ceramic"), ("ceramic", "ceramic"), ("porcelain", "ceramic"), ("worktop", "stone"), ("counter", "stone"), ("sill", "stone"), ("plant", "leaf"), ("leaf", "leaf")] where n.contains(word) {
        return finishes[f]!
    }
    let r = rgba[0], g = rgba[1], b = rgba[2]
    let hi = max(r, g, b), lo = min(r, g, b)
    let sat = hi > 0.01 ? (hi - lo) / hi : 0
    if r > g, g > b, sat > 0.25, sat < 0.85, hi < 0.8 { return finishes["wood"]! }       // a brown
    if hi < 0.09, sat < 0.3 { return finishes["gloss"]! }                                 // near black: screens, oven doors, black appliances
    if sat < 0.1, hi > 0.8 { return finishes["ceramic"]! }                                // white goods
    return finishes["plastic"]!
}

// sRGB
@inline(__always) func toLinear(_ c: Float) -> Float { c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
@inline(__always) func toSRGB(_ c: Float) -> Float { let v = max(0, min(1, c)); return v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1 / 2.4) - 0.055 }

// Value noise, for what wears and grain look like. Nothing here is a photograph.
@inline(__always) private func hash(_ x: Int32, _ y: Int32, _ s: Int32 = 0) -> Float {
    var h = UInt32(bitPattern: x &* 374761393 &+ y &* 668265263 &+ s &* 1274126177)
    h = (h ^ (h >> 13)) &* 1274126177
    return Float((h ^ (h >> 16)) & 0xFFFFFF) / Float(0xFFFFFF)
}
private func noise(_ x: Float, _ y: Float, _ s: Int32 = 0) -> Float {
    let ix = Int32(floor(x)), iy = Int32(floor(y))
    let fx = x - floor(x), fy = y - floor(y)
    let u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy)
    let a = hash(ix, iy, s), b = hash(ix + 1, iy, s), c = hash(ix, iy + 1, s), d = hash(ix + 1, iy + 1, s)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v
}
private func fbm(_ x: Float, _ y: Float, _ s: Int32 = 0, octaves: Int = 4) -> Float {
    var sum: Float = 0, amp: Float = 0.5, f: Float = 1
    for k in 0..<octaves {
        sum += amp * noise(x * f, y * f, s &+ Int32(k))
        amp *= 0.5
        f *= 2.03
    }
    return sum
}

/// A tileable detail map: colour relative to its neighbourhood, mean 1. Made from generated photos (text prompts, nothing real) by ~/.cache/g1house/textures/make_detail.py; never in git.
/// Without them the bake still runs, on its procedural patterns alone.
struct DetailMap {
    let w: Int, h: Int
    let data: [Float]

    init?(url: URL) {
        guard let raw = try? Data(contentsOf: url), raw.count >= 8 else { return nil }
        let w = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: UInt32.self) }), h = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) })
        guard raw.count == 8 + w * h * 12 else { return nil }
        self.w = w; self.h = h
        data = raw.withUnsafeBytes { p in (0..<(w * h * 3)).map { p.loadUnaligned(fromByteOffset: 8 + 4 * $0, as: Float.self) } }
    }

    /// (u, v) in tiles, wrapping; bilinear
    func at(_ u: Float, _ v: Float) -> SIMD3<Float> {
        let x = (u - floor(u)) * Float(w) - 0.5, y = (v - floor(v)) * Float(h) - 0.5
        let x0 = Int(floor(x)), y0 = Int(floor(y)), fx = x - floor(x), fy = y - floor(y)
        func px(_ i: Int, _ j: Int) -> SIMD3<Float> {
            let ii = ((i % w) + w) % w, jj = ((j % h) + h) % h, k = 3 * (jj * w + ii)
            return SIMD3(data[k], data[k + 1], data[k + 2])
        }
        return (px(x0, y0) * (1 - fx) + px(x0 + 1, y0) * fx) * (1 - fy) + (px(x0, y0 + 1) * (1 - fx) + px(x0 + 1, y0 + 1) * fx) * fy
    }
}
nonisolated(unsafe) var detailMaps: [String: DetailMap] = [:]
func loadDetailMaps(_ dir: URL) -> [String] {
    for name in ["plaster", "fabric", "steel", "stone", "grain", "forest", "rock"] {
        if let m = DetailMap(url: dir.appendingPathComponent("\(name).bin")) { detailMaps[name] = m }
    }
    return detailMaps.keys.sorted()
}
/// 1 + strength * (detail - 1), or 1 without the map
@inline(__always) func detail(_ name: String, _ u: Float, _ v: Float, _ strength: Float = 1) -> SIMD3<Float> {
    guard let m = detailMaps[name] else { return SIMD3(repeating: 1) }
    return 1 + (m.at(u, v) - 1) * strength
}

func albedoNoise(_ x: Float, _ y: Float) -> Float { fbm(x, y, 51, octaves: 5) * 1.35 - 0.1 }

/// How rough a surface is at a point, relative to its finish's own value: worn, waxed or dusty patches, and the photo's own texture. 1 = as the finish says.
func roughnessBreakup(_ f: Finish, p: SIMD3<Float>, u: Float, v: Float) -> Float {
    let patch = fbm(u * 1.3 + p.y * 0.7, v * 1.3, 101)
    switch f.pattern {
    case .planks:
        // wear along walking lines is smoother, near walls duller; and the grain's pores rougher
        let g = detail("grain", p.x / 0.6, p.z / 0.14 * 0.3, 1).x
        return max(0.4, min(1.9, (0.75 + 0.5 * patch) * (1 + 0.8 * (1 - g))))
    case .stone: return max(0.5, min(1.8, (0.8 + 0.4 * patch) * (2 - detail("stone", u / 0.55, v / 0.55, 1).x)))
    case .brushed: return max(0.6, min(1.5, 0.85 + 0.3 * patch))
    case .grain: return max(0.5, min(1.6, (0.85 + 0.3 * patch) * (1 + 0.6 * (1 - detail("grain", u / 0.45, v / 0.11, 1).x))))
    case .tiles, .metro: return max(0.6, min(1.5, 0.85 + 0.3 * patch))
    default: return 1
    }
}

/// The colour of a surface at a point on it, linear. (u, v): metres along its long and short sides. p: the world position, so patterns line up across pieces.
func albedo(_ f: Finish, base: SIMD3<Float>, p: SIMD3<Float>, u: Float, v: Float, density: Float) -> SIMD3<Float> {
    switch f.pattern {
    case .plain:
        return base
    case .paint:
        // a roller's patchiness over metres, plaster's fine texture from the photo
        let t = 1 + 0.018 * (fbm(u * 3, v * 3, 3) - 0.5)
        return base * t * (detailMaps["plaster"] == nil ? SIMD3(repeating: 1 + 0.008 * (noise(u * 120, v * 120, 5) - 0.5)) : detail("plaster", u / 0.5, v / 0.5, 0.4))
    case .weave:
        let t = 1 + 0.05 * (fbm(u * 6, v * 6, 8) - 0.5)
        return detailMaps["fabric"] == nil ? base * (t + 0.07 * (noise(u * 90, v * 90, 7) - 0.5)) : base * t * detail("fabric", u / 0.06, v / 0.06, 0.22)
    case .grain:
        // along the long side: the photo's fine grain, over a slower figure
        let g = fbm(u * 2.2, v * 34, 11, octaves: 5)
        let t = detailMaps["grain"] == nil ? 0.78 + 0.46 * g + 0.10 * (noise(u * 7, v * 160, 12) - 0.5) : 0.86 + 0.28 * g
        let c = SIMD3(base.x * t, base.y * pow(t, 1.08), base.z * pow(t, 1.2))
        return c * detail("grain", u / 0.45, v / 0.11, 1.1)
    case .planks:  // (u, v unused: boards follow the world's x so they line up across rooms)
        // boards along x, 14 cm wide, 1.4 to 2.4 m long, each its own piece of tree
        let width: Float = 0.14
        let row = Int32(floor(p.z / width))
        let offset = hash(row, 11) * 2.4
        let lengthSeed = hash(row, 12)
        let length = 1.4 + lengthSeed
        let along = (p.x + offset) / length
        let board = Int32(floor(along))
        let tone = hash(board, row, 21)
        let tone2 = hash(board, row, 22)
        let z = p.z - Float(row) * width, x = (along - floor(along)) * length
        let warm = 0.82 + 0.34 * tone
        let px = p.x + Float(board) * 13.7 + tone2 * 50, pz = p.z + Float(row) * 3.1
        let g = fbm(px * 1.6, pz * 26, 31, octaves: 5)
        let figure = fbm(px * 0.55 + g * 1.2, pz * 9, 32, octaves: 3)
        var t: Float
        var grainColour = SIMD3<Float>(repeating: 1)
        if detailMaps["grain"] != nil {
            // each board its own piece of the photo's grain, along it
            t = warm * (0.8 + 0.24 * g + 0.2 * (figure - 0.5))
            grainColour = detail("grain", px / 0.6 + tone2 * 7, z / width * 0.3 + tone * 5, 1.25)
        } else {
            t = warm * (0.66 + 0.42 * g + 0.34 * (figure - 0.5) + 0.08 * (noise(px * 9, pz * 210, 33) - 0.5))
        }
        // the gap between boards, a soft dark line about 1.5 mm wide
        let edge = min(min(z, width - z), min(x, length - x))
        let gap = max(0, min(1, edge / max(density * 0.8, 0.0012)))
        t *= 0.58 + 0.42 * gap
        return SIMD3(base.x * t, base.y * pow(t, 1.12), base.z * pow(t, 1.3)) * (grainColour * gap + SIMD3(repeating: 1 - gap))
    case .tiles:
        let size: Float = 0.3
        let ix = Int32(floor(p.x / size)), iz = Int32(floor(p.z / size))
        let tx = p.x - Float(ix) * size, tz = p.z - Float(iz) * size
        let edge = min(min(tx, size - tx), min(tz, size - tz))
        // grout, its edges soft enough not to break up between texels
        let grout = max(0, min(1, (edge - 0.0015) / max(density, 0.002)))
        if grout <= 0 { return SIMD3(0.28, 0.27, 0.25) }
        let tone = 0.96 + 0.05 * hash(ix, iz, 41)
        let cloud = 1 + 0.03 * (fbm(p.x * 5, p.z * 5, 42) - 0.5)
        return (base * tone * cloud) * grout + SIMD3<Float>(0.28, 0.27, 0.25) * (1 - grout)
    case .brushed:
        // brushed along the long side: fine streaks, a slightly uneven sheen
        let streak = noise(u * 2.5, v * 520, 91) * 0.6 + noise(u * 9, v * 1400, 92) * 0.4
        let sheen = 1 + 0.05 * (fbm(u * 4, v * 4, 93) - 0.5)
        return detailMaps["steel"] == nil ? base * (0.86 + 0.24 * streak) * sheen : base * sheen * detail("steel", u / 0.3, v / 0.3, 1.2)
    case .stone:
        // a composite worktop: fine speckle on a soft cloud
        let cloud = fbm(u * 3, v * 3, 96)
        var c = base * (0.93 + 0.12 * cloud)
        if detailMaps["stone"] != nil { return c * detail("stone", u / 0.55, v / 0.55, 1.0) }
        let speck = noise(u * 260, v * 260, 95)
        if speck > 0.82 { c *= 0.78 } else if speck < 0.1 { c *= 1.12 }
        return c
    case .leaf:
        return base * (0.75 + 0.5 * noise(u * 30, v * 30, 97))
    case .metro:
        // brick-bond wall tile, 20 x 10 cm, on the wall's own axes
        let w: Float = 0.2, h: Float = 0.1
        let row = Int32(floor(v / h))
        let shift = row % 2 == 0 ? 0 : w / 2
        let col = Int32(floor((u + shift) / w))
        let tu = (u + shift) - Float(col) * w, tv = v - Float(row) * h
        let edge = min(min(tu, w - tu), min(tv, h - tv))
        let grout = max(0, min(1, (edge - 0.001) / max(density, 0.002)))
        let tone = 0.95 + 0.07 * hash(col, row, 81)
        return (base * tone) * grout + SIMD3<Float>(0.42, 0.41, 0.39) * (1 - grout)
    case .rug:
        // a border, a field, a little wool in it
        let long = u, short = v
        let wool = 0.9 + 0.2 * noise(long * 180, short * 180, 61) + 0.07 * (fbm(long * 9, short * 9, 62) - 0.5)
        // distance in from the rug's edge isn't known here (u and v start at its corner): rows of bands from the corner do it
        let band = sin(short * 30) > 0.93 || sin(long * 30) > 0.97
        let c = band ? SIMD3<Float>(base.x * 0.78, base.y * 0.76, base.z * 0.8) : base
        return c * wool
    case .art:
        // Colour fields and an arc, different for every picture by where it hangs. Nothing copied.
        let seed = Int32(p.x * 3 + p.z * 5)
        let palette: [SIMD3<Float>] = [SIMD3(0.73, 0.27, 0.13), SIMD3(0.10, 0.20, 0.32), SIMD3(0.83, 0.66, 0.30), SIMD3(0.34, 0.42, 0.33), SIMD3(0.86, 0.82, 0.74), SIMD3(0.20, 0.13, 0.11)]
        func pick(_ k: Int32) -> SIMD3<Float> { palette[Int(hash(k, seed, 71) * Float(palette.count)) % palette.count] }
        let split = 0.35 + 0.3 * hash(seed, 1, 72)
        var c = u < split ? pick(1) : (v < 0.3 + 0.3 * hash(seed, 2, 73) ? pick(2) : pick(3))
        let dx = u - (0.2 + 0.5 * hash(seed, 3, 74)), dy = v - (0.15 + 0.3 * hash(seed, 4, 75))
        let r = (dx * dx + dy * dy).squareRoot()
        if abs(r - 0.18) < 0.05 { c = pick(4) }
        return c * (0.92 + 0.14 * noise(u * 90, v * 90, 76))
    }
}
