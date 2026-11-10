import Foundation
import simd

/// house.g1h, as export_house.py writes it. The tests run this same parser on the real output on the Mac.
struct HouseHeader: Decodable {
    struct Group: Decodable {
        var name: String
        var kind: String
        /// Which body of the physics model it hangs on, for what moves.
        var body: Int?
        /// Version 2: its vertices carry a texture coordinate too, into this texture. Its light is baked in.
        var uv: Bool?
        var texture: Int?
        var unlit: Bool?
        var specular: Float?
        var culling: String?
        /// Version 2: roughness that varies, in the colour texture's layout (half its size), for the finishes whose reflections show.
        var roughnessTexture: Int?
        var rgba: [Float]
        var roughness: Float
        var metallic: Float
        var vertices: Int
        var triangles: Int
        var lo: [Float]
        var hi: [Float]
    }
    struct Room: Decodable { var name: String; var x0, x1, y0, y1: Float }
    struct Place: Decodable, Identifiable, Hashable { var id: String; var title: String; var x, y, yaw: Float }
    /// z: the lamp's height, under a sloping ceiling. Else it's at wallHeight.
    struct Lamp: Decodable { var room: String; var x, y: Float; var z: Float? }

    var version: Int
    var groups: [Group]
    var triangles: Int
    var robotTriangles: Int
    var wallHeight: Float
    var rooms: [Room]
    var places: [Place]
    var lamps: [Lamp]
    var walls: [[Float]]
    var blockers: [[Float]]
    var raised: [[Float]]
    var footprint: [Float]
    var start: String
    /// Version 2: PNGs after the geometry, in this order.
    struct Texture: Decodable { var name: String; var width: Int; var height: Int; var mips: Bool; var bytes: Int }
    var textures: [Texture]?
    var baked: Bool?
    var probe: Int?
    /// log2 of how bright the probe is taken: set so a white thing lit only by it looks like a white wall in the same room.
    var probeExponent: Float?
    /// Version 2: a probe per room, so what moves is lit by the room it's in. Plan coordinates.
    struct Probe: Decodable { var texture: Int; var x: Float; var y: Float }
    var probes: [Probe]?

    var plan: Plan {
        Plan(footprint: Rect(footprint), walls: walls.map(Rect.init), blockers: blockers.map(Rect.init),
             raised: raised.map { Plan.Raised(rect: Rect($0), height: $0[4]) },
             rooms: rooms.map { ($0.name, Rect(x0: $0.x0, x1: $0.x1, y0: $0.y0, y1: $0.y1)) })
    }
}

struct HouseMesh {
    var group: HouseHeader.Group
    var positions: [SIMD3<Float>]
    var normals: [SIMD3<Float>]
    var uvs: [SIMD2<Float>]? = nil
    var indices: [UInt32]
}

struct HouseAsset {
    enum Failure: Error, CustomStringConvertible {
        case notAHouse, wrongVersion(Int), truncated, wrongSize, badGeometry(String)
        var description: String {
            switch self {
            case .notAHouse: return "not a house.g1h file"
            case .wrongVersion(let v): return "file version \(v): this app reads \(HouseAsset.version)"
            case .truncated: return "file ends early"
            case .wrongSize: return "file is longer than its header says"
            case .badGeometry(let g): return "bad geometry in \(g)"
            }
        }
    }

    static let version = 2      // reads 1 and 2
    var header: HouseHeader
    var meshes: [HouseMesh]
    /// PNG bytes, as the header lists them.
    var textures: [Data] = []

    static func load(_ url: URL) throws -> HouseAsset {
        try HouseAsset(data: Data(contentsOf: url, options: .mappedIfSafe))
    }

    init(data: Data) throws {
        guard data.count >= 12, data.prefix(4) == Data("G1HS".utf8) else { throw Failure.notAHouse }
        func u32(_ at: Int) -> Int {
            data.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: UInt32.self))) }
        }
        let version = u32(4)
        guard version == 1 || version == 2 else { throw Failure.wrongVersion(version) }
        let headerBytes = u32(8)
        guard 12 + headerBytes <= data.count else { throw Failure.truncated }
        header = try JSONDecoder().decode(HouseHeader.self, from: data.subdata(in: data.startIndex + 12..<data.startIndex + 12 + headerBytes))
        var at = 12 + headerBytes
        meshes = []
        meshes.reserveCapacity(header.groups.count)
        for g in header.groups {
            let bytes = g.vertices * (g.uv == true ? 32 : 24) + g.triangles * 12
            guard g.vertices >= 0, g.triangles >= 0, at + bytes <= data.count else { throw Failure.truncated }
            meshes.append(try data.withUnsafeBytes { raw -> HouseMesh in
                try Self.mesh(g, raw: raw, at: at)
            })
            at += bytes
        }
        for t in header.textures ?? [] {
            guard t.bytes >= 0, at + t.bytes <= data.count else { throw Failure.truncated }
            textures.append(data.subdata(in: data.startIndex + at..<data.startIndex + at + t.bytes))
            at += t.bytes
        }
        guard at == data.count else { throw Failure.wrongSize }
    }

    private static func mesh(_ g: HouseHeader.Group, raw: UnsafeRawBufferPointer, at start: Int) throws -> HouseMesh {
        var positions = [SIMD3<Float>](repeating: .zero, count: g.vertices)
        var normals = positions
        var indices = [UInt32](repeating: 0, count: g.triangles * 3)
        var ok = true
        func vec(_ base: Int, _ i: Int) -> SIMD3<Float> {
            let o = base + i * 12
            return SIMD3(raw.loadUnaligned(fromByteOffset: o, as: Float.self),
                         raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                         raw.loadUnaligned(fromByteOffset: o + 8, as: Float.self))
        }
        let normalsAt = start + g.vertices * 12
        for i in 0..<g.vertices {
            let p = vec(start, i), n = vec(normalsAt, i)
            positions[i] = p
            normals[i] = n
            if !(p.x.isFinite && p.y.isFinite && p.z.isFinite && n.x.isFinite && n.y.isFinite && n.z.isFinite) { ok = false }
        }
        var uvs: [SIMD2<Float>]?
        var indicesAt = normalsAt + g.vertices * 12
        if g.uv == true {
            var u = [SIMD2<Float>](repeating: .zero, count: g.vertices)
            for i in 0..<g.vertices {
                let o = indicesAt + i * 8
                let t = SIMD2(raw.loadUnaligned(fromByteOffset: o, as: Float.self), raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self))
                u[i] = t
                if !(t.x.isFinite && t.y.isFinite) { ok = false }
            }
            uvs = u
            indicesAt += g.vertices * 8
        }
        for i in 0..<indices.count {
            let v = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: indicesAt + i * 4, as: UInt32.self))
            indices[i] = v
            if Int(v) >= g.vertices { ok = false }
        }
        guard ok else { throw Failure.badGeometry(g.name) }
        return HouseMesh(group: g, positions: positions, normals: normals, uvs: uvs, indices: indices)
    }
}
