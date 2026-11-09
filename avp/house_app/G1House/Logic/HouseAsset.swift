import Foundation
import simd

/// house.g1h, as export_house.py writes it. The tests run this same parser on the real output on the Mac.
struct HouseHeader: Decodable {
    struct Group: Decodable {
        var name: String
        var kind: String
        /// Which body of the physics model it hangs on, for what moves.
        var body: Int?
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
    struct Lamp: Decodable { var room: String; var x, y: Float }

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

    static let version = 1
    var header: HouseHeader
    var meshes: [HouseMesh]

    static func load(_ url: URL) throws -> HouseAsset {
        try HouseAsset(data: Data(contentsOf: url, options: .mappedIfSafe))
    }

    init(data: Data) throws {
        guard data.count >= 12, data.prefix(4) == Data("G1HS".utf8) else { throw Failure.notAHouse }
        func u32(_ at: Int) -> Int {
            data.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: UInt32.self))) }
        }
        let version = u32(4)
        guard version == Self.version else { throw Failure.wrongVersion(version) }
        let headerBytes = u32(8)
        guard 12 + headerBytes <= data.count else { throw Failure.truncated }
        header = try JSONDecoder().decode(HouseHeader.self, from: data.subdata(in: data.startIndex + 12..<data.startIndex + 12 + headerBytes))
        var at = 12 + headerBytes
        meshes = []
        meshes.reserveCapacity(header.groups.count)
        for g in header.groups {
            let bytes = g.vertices * 24 + g.triangles * 12
            guard g.vertices >= 0, g.triangles >= 0, at + bytes <= data.count else { throw Failure.truncated }
            meshes.append(try data.withUnsafeBytes { raw -> HouseMesh in
                try Self.mesh(g, raw: raw, at: at)
            })
            at += bytes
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
        let indicesAt = normalsAt + g.vertices * 12
        for i in 0..<indices.count {
            let v = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: indicesAt + i * 4, as: UInt32.self))
            indices[i] = v
            if Int(v) >= g.vertices { ok = false }
        }
        guard ok else { throw Failure.badGeometry(g.name) }
        return HouseMesh(group: g, positions: positions, normals: normals, indices: indices)
    }
}
