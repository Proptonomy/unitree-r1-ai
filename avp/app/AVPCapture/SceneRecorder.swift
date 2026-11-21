import Foundation
import simd
#if os(visionOS)
import ARKit
#endif

/// Canonical semantic IDs shared between AVPCapture (Swift) and avp/splats/avp_scene_to_world.py (Python).
enum SceneSemantic: UInt8, CaseIterable {
    case none = 0
    case wall = 1
    case floor = 2
    case ceiling = 3
    case table = 4
    case seat = 5
    case window = 6
    case door = 7
    case stairs = 8
    case bed = 9
    case cabinet = 10
    case appliance = 11
    case tv = 12
    case plant = 13

    var name: String {
        switch self {
        case .none: return "none"
        case .wall: return "wall"
        case .floor: return "floor"
        case .ceiling: return "ceiling"
        case .table: return "table"
        case .seat: return "seat"
        case .window: return "window"
        case .door: return "door"
        case .stairs: return "stairs"
        case .bed: return "bed"
        case .cabinet: return "cabinet"
        case .appliance: return "appliance"
        case .tv: return "tv"
        case .plant: return "plant"
        }
    }

    var rgb: (UInt8, UInt8, UInt8) {
        switch self {
        case .none: return (180, 180, 185)
        case .wall: return (226, 222, 214)
        case .floor: return (186, 156, 120)
        case .ceiling: return (240, 240, 244)
        case .table: return (145, 168, 190)
        case .seat: return (166, 132, 108)
        case .window: return (145, 205, 235)
        case .door: return (112, 168, 152)
        case .stairs: return (220, 165, 95)
        case .bed: return (120, 152, 214)
        case .cabinet: return (158, 142, 124)
        case .appliance: return (164, 174, 182)
        case .tv: return (70, 78, 92)
        case .plant: return (96, 168, 104)
        }
    }
}

struct SceneChunk: Sendable {
    var id: UUID
    var positions: [SIMD3<Float>]      // ARKit world frame (x right, y up, -z forward)
    var normals: [SIMD3<Float>]        // unit normals in ARKit world frame
    var triangles: [(UInt32, UInt32, UInt32)]
    var faceClasses: [UInt8]           // SceneSemantic.rawValue per triangle
}

struct SceneStats: Sendable {
    var anchors = 0
    var vertices = 0
    var faces = 0
    var floorY: Float?
    var classes: [String] = []
}

/// Accumulates ARKit's live 3D room mesh in the exact world coordinate frame of the tracked hands and head,
/// and exports `scene.ply` + `scene.json` into a take or standalone room-scan folder.
final class SceneStore: @unchecked Sendable {
    private let lock = NSLock()
    private var chunks: [UUID: SceneChunk] = [:]
    private var isSynthetic = false

    func reset() {
        lock.withLock {
            chunks.removeAll()
            isSynthetic = false
        }
    }

    func upsert(_ chunk: SceneChunk, synthetic: Bool = false) {
        guard !chunk.positions.isEmpty, !chunk.triangles.isEmpty else { return }
        lock.withLock {
            chunks[chunk.id] = chunk
            if synthetic { isSynthetic = true }
        }
    }

    func remove(_ id: UUID) {
        lock.withLock { _ = chunks.removeValue(forKey: id) }
    }

    func stats() -> SceneStats {
        let snap = lock.withLock { Array(chunks.values) }
        guard !snap.isEmpty else { return SceneStats() }
        var verts = 0, tris = 0
        var seenMask: UInt32 = 0
        var floorSamples = [Float]()
        for c in snap {
            verts += c.positions.count
            tris += c.triangles.count
            for (fi, clsRaw) in c.faceClasses.enumerated() where fi < c.triangles.count {
                if clsRaw != 0 { seenMask |= (1 << UInt32(min(clsRaw, 30))) }
                if clsRaw == SceneSemantic.floor.rawValue {
                    let t = c.triangles[fi]
                    if Int(t.0) < c.positions.count {
                        floorSamples.append(c.positions[Int(t.0)].y)
                    }
                }
            }
        }
        let names = SceneSemantic.allCases.compactMap { sem -> String? in
            sem != .none && (seenMask & (1 << UInt32(sem.rawValue))) != 0 ? sem.name : nil
        }
        let floorY: Float? = if !floorSamples.isEmpty {
            floorSamples.sorted()[floorSamples.count / 2]
        } else {
            nil
        }
        return SceneStats(anchors: snap.count, vertices: verts, faces: tris, floorY: floorY, classes: names)
    }

    /// Writes `scene.ply` (binary little-endian 1.0) and `scene.json` into `directory`.
    /// Returns the JSON summary dictionary, or nil when no mesh triangles have been seen.
    @discardableResult
    func write(to directory: URL) throws -> [String: Any]? {
        let (snap, synthetic) = lock.withLock { (Array(chunks.values).sorted { $0.id.uuidString < $1.id.uuidString }, isSynthetic) }
        let totalVerts = snap.reduce(0) { $0 + $1.positions.count }
        let totalFaces = snap.reduce(0) { $0 + $1.triangles.count }
        guard totalVerts > 0, totalFaces > 0 else { return nil }

        var allPositions = [SIMD3<Float>]()
        var allNormals = [SIMD3<Float>]()
        var vertSemantic = [UInt8](repeating: 0, count: totalVerts)
        var allFaces = [(UInt32, UInt32, UInt32, UInt8)]()
        allPositions.reserveCapacity(totalVerts)
        allNormals.reserveCapacity(totalVerts)
        allFaces.reserveCapacity(totalFaces)

        var classCounts = [String: Int]()
        var floorYs = [Float]()
        var allYs = [Float]()
        allYs.reserveCapacity(min(totalVerts, 50_000))
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        var baseVertex: UInt32 = 0
        for chunk in snap {
            let nV = chunk.positions.count
            for i in 0..<nV {
                let p = chunk.positions[i]
                let n = i < chunk.normals.count ? chunk.normals[i] : SIMD3<Float>(0, 1, 0)
                allPositions.append(p)
                allNormals.append(n)
                lo = simd_min(lo, p)
                hi = simd_max(hi, p)
                if allYs.count < 50_000 { allYs.append(p.y) }
            }
            for (fi, tri) in chunk.triangles.enumerated() {
                guard Int(tri.0) < nV, Int(tri.1) < nV, Int(tri.2) < nV else { continue }
                let clsRaw = fi < chunk.faceClasses.count ? chunk.faceClasses[fi] : 0
                let sem = SceneSemantic(rawValue: clsRaw) ?? .none
                classCounts[sem.name, default: 0] += 1
                let i0 = baseVertex + tri.0, i1 = baseVertex + tri.1, i2 = baseVertex + tri.2
                allFaces.append((i0, i1, i2, sem.rawValue))
                if vertSemantic[Int(i0)] == 0 || sem == .bed || sem == .table || sem == .floor { vertSemantic[Int(i0)] = sem.rawValue }
                if vertSemantic[Int(i1)] == 0 || sem == .bed || sem == .table || sem == .floor { vertSemantic[Int(i1)] = sem.rawValue }
                if vertSemantic[Int(i2)] == 0 || sem == .bed || sem == .table || sem == .floor { vertSemantic[Int(i2)] = sem.rawValue }
                if sem == .floor {
                    floorYs.append(chunk.positions[Int(tri.0)].y)
                    floorYs.append(chunk.positions[Int(tri.1)].y)
                    floorYs.append(chunk.positions[Int(tri.2)].y)
                }
            }
            baseVertex += UInt32(nV)
        }
        guard !allFaces.isEmpty else { return nil }

        let floorY: Float
        let floorSource: String
        if !floorYs.isEmpty {
            let sorted = floorYs.sorted()
            floorY = sorted[sorted.count / 2]
            floorSource = "arkit_floor_classification"
        } else {
            let sorted = allYs.sorted()
            floorY = sorted[max(0, sorted.count / 20)]
            floorSource = "lowest_5pct_fallback"
        }

        let plyURL = directory.appending(path: "scene.ply")
        var header = "ply\nformat binary_little_endian 1.0\n"
        header += "comment avpcapture.scene.v1 frame=arkit_world_y_up\n"
        header += "element vertex \(allPositions.count)\n"
        header += "property float x\nproperty float y\nproperty float z\n"
        header += "property float nx\nproperty float ny\nproperty float nz\n"
        header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        header += "property uchar semantic_id\n"
        header += "element face \(allFaces.count)\n"
        header += "property list uchar int vertex_indices\n"
        header += "property uchar semantic_id\n"
        header += "end_header\n"

        var data = Data()
        data.reserveCapacity(header.utf8.count + allPositions.count * 28 + allFaces.count * 14)
        data.append(contentsOf: header.utf8)

        func putF32(_ v: Float) {
            var bits = v.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
        }
        func putI32(_ v: Int32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        for i in 0..<allPositions.count {
            let p = allPositions[i], n = allNormals[i]
            let sem = SceneSemantic(rawValue: vertSemantic[i]) ?? .none
            let (r, g, b) = sem.rgb
            putF32(p.x); putF32(p.y); putF32(p.z)
            putF32(n.x); putF32(n.y); putF32(n.z)
            data.append(r); data.append(g); data.append(b)
            data.append(sem.rawValue)
        }
        for (i0, i1, i2, clsRaw) in allFaces {
            data.append(3)
            putI32(Int32(bitPattern: i0))
            putI32(Int32(bitPattern: i1))
            putI32(Int32(bitPattern: i2))
            data.append(clsRaw)
        }
        try data.write(to: plyURL, options: .atomic)

        // ARKit (x right, y up, -z forward) -> MuJoCo (x right, y forward, z up, floor at z = 0):
        // x_mj = x_ar, y_mj = -z_ar, z_mj = y_ar - floor_y
        let tMujocoFromArkit: [[Double]] = [
            [1, 0,  0, 0],
            [0, 0, -1, 0],
            [0, 1,  0, Double(-floorY)],
            [0, 0,  0, 1],
        ]
        let meta: [String: Any] = [
            "schema": "avpcapture.scene.v1",
            "source": synthetic ? "synthetic" : "arkit",
            "coordinate_frame": "arkit_world_y_up",
            "ply_file": "scene.ply",
            "anchors": snap.count,
            "vertices": allPositions.count,
            "faces": allFaces.count,
            "floor_y": Double(floorY),
            "floor_source": floorSource,
            "bounds_arkit": [
                "min": [Double(lo.x), Double(lo.y), Double(lo.z)],
                "max": [Double(hi.x), Double(hi.y), Double(hi.z)],
            ],
            "class_faces": classCounts,
            "semantic_legend": Dictionary(uniqueKeysWithValues: SceneSemantic.allCases.map { ($0.name, Int($0.rawValue)) }),
            "T_mujoco_from_arkit": tMujocoFromArkit,
        ]
        let metaData = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        try metaData.write(to: directory.appending(path: "scene.json"), options: .atomic)
        return meta
    }

    /// Deterministic synthetic bedroom mesh (floor + bed + side table + back wall) for Simulator preview and automated Mac tests.
    func populateSyntheticRoom() {
        reset()
        func quadBox(id: UUID, center: SIMD3<Float>, half: SIMD3<Float>, sem: SceneSemantic) -> SceneChunk {
            let hx = half.x, hy = half.y, hz = half.z
            let faces: [(SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)] = [
                ([ 1, 0, 0], [0, 1, 0], [0, 0, 1]), ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
                ([ 0, 1, 0], [0, 0, 1], [1, 0, 0]), ([ 0,-1, 0], [1, 0, 0], [0, 0, 1]),
                ([ 0, 0, 1], [1, 0, 0], [0, 1, 0]), ([ 0, 0,-1], [0, 1, 0], [1, 0, 0]),
            ]
            var pos = [SIMD3<Float>](), nrm = [SIMD3<Float>](), tris = [(UInt32, UInt32, UInt32)]()
            for (n, u, v) in faces {
                let k = UInt32(pos.count)
                for (su, sv): (Float, Float) in [(-1,-1), (1,-1), (1,1), (-1,1)] {
                    pos.append(center + (n + su * u + sv * v) * half)
                    nrm.append(n)
                }
                tris.append((k, k + 1, k + 2))
                tris.append((k, k + 2, k + 3))
            }
            let _ = (hx, hy, hz)
            return SceneChunk(id: id, positions: pos, normals: nrm, triangles: tris,
                              faceClasses: [UInt8](repeating: sem.rawValue, count: tris.count))
        }
        upsert(quadBox(id: UUID(uuidString: "00000000-0000-0000-0000-000000000001")!,
                       center: [0, -0.02, -1.2], half: [2.2, 0.02, 2.2], sem: .floor), synthetic: true)
        upsert(quadBox(id: UUID(uuidString: "00000000-0000-0000-0000-000000000002")!,
                       center: [0, 0.28, -1.35], half: [0.80, 0.28, 1.00], sem: .bed), synthetic: true)
        upsert(quadBox(id: UUID(uuidString: "00000000-0000-0000-0000-000000000003")!,
                       center: [1.25, 0.38, -1.10], half: [0.30, 0.38, 0.30], sem: .table), synthetic: true)
        upsert(quadBox(id: UUID(uuidString: "00000000-0000-0000-0000-000000000004")!,
                       center: [0, 1.20, -2.60], half: [2.2, 1.20, 0.06], sem: .wall), synthetic: true)
    }

    #if os(visionOS)
    static func mapClassification(_ c: SurfaceClassification) -> SceneSemantic {
        switch c {
        case .wall: return .wall
        case .floor: return .floor
        case .ceiling: return .ceiling
        case .table: return .table
        case .seat: return .seat
        case .window: return .window
        case .door: return .door
        case .stairs: return .stairs
        case .bed: return .bed
        case .cabinet: return .cabinet
        case .homeAppliance: return .appliance
        case .tv: return .tv
        case .plant: return .plant
        default: return .none
        }
    }

    func apply(_ update: AnchorUpdate<MeshAnchor>) {
        let anchor = update.anchor
        if update.event == .removed {
            remove(anchor.id)
            return
        }
        let geom = anchor.geometry
        let vSrc = geom.vertices
        let nSrc = geom.normals
        let fSrc = geom.faces
        guard vSrc.count > 0, fSrc.count > 0, fSrc.primitive.indexCount == 3 else { return }

        let M = anchor.originFromAnchorTransform
        let R = simd_float3x3(columns: (
            SIMD3(M.columns.0.x, M.columns.0.y, M.columns.0.z),
            SIMD3(M.columns.1.x, M.columns.1.y, M.columns.1.z),
            SIMD3(M.columns.2.x, M.columns.2.y, M.columns.2.z)
        ))
        let t = SIMD3<Float>(M.columns.3.x, M.columns.3.y, M.columns.3.z)

        var positions = [SIMD3<Float>]()
        positions.reserveCapacity(vSrc.count)
        let vBase = vSrc.buffer.contents().advanced(by: vSrc.offset)
        for i in 0..<vSrc.count {
            let local = vBase.advanced(by: vSrc.stride * i).assumingMemoryBound(to: (Float, Float, Float).self).pointee
            positions.append(R * SIMD3(local.0, local.1, local.2) + t)
        }

        var normals = [SIMD3<Float>]()
        normals.reserveCapacity(vSrc.count)
        if nSrc.count == vSrc.count {
            let nBase = nSrc.buffer.contents().advanced(by: nSrc.offset)
            for i in 0..<nSrc.count {
                let local = nBase.advanced(by: nSrc.stride * i).assumingMemoryBound(to: (Float, Float, Float).self).pointee
                let wn = R * SIMD3(local.0, local.1, local.2)
                let len = simd_length(wn)
                normals.append(len > 1e-5 ? wn / len : SIMD3(0, 1, 0))
            }
        } else {
            normals = [SIMD3<Float>](repeating: SIMD3(0, 1, 0), count: vSrc.count)
        }

        var triangles = [(UInt32, UInt32, UInt32)]()
        triangles.reserveCapacity(fSrc.count)
        let fRaw = fSrc.buffer.contents()
        if fSrc.bytesPerIndex == 4 {
            let p = fRaw.assumingMemoryBound(to: UInt32.self)
            for f in 0..<fSrc.count {
                triangles.append((p[f * 3], p[f * 3 + 1], p[f * 3 + 2]))
            }
        } else if fSrc.bytesPerIndex == 2 {
            let p = fRaw.assumingMemoryBound(to: UInt16.self)
            for f in 0..<fSrc.count {
                triangles.append((UInt32(p[f * 3]), UInt32(p[f * 3 + 1]), UInt32(p[f * 3 + 2])))
            }
        } else {
            return
        }

        var classes = [UInt8](repeating: 0, count: fSrc.count)
        if let cls = geom.classifications, cls.count == fSrc.count {
            let cBase = cls.buffer.contents().advanced(by: cls.offset)
            for f in 0..<cls.count {
                let rawPtr = cBase.advanced(by: cls.stride * f)
                let rawInt: Int
                switch cls.stride {
                case 1: rawInt = Int(rawPtr.assumingMemoryBound(to: UInt8.self).pointee)
                case 2: rawInt = Int(rawPtr.assumingMemoryBound(to: UInt16.self).pointee)
                default: rawInt = Int(rawPtr.assumingMemoryBound(to: Int32.self).pointee)
                }
                if let sc = SurfaceClassification(rawValue: rawInt) {
                    classes[f] = Self.mapClassification(sc).rawValue
                }
            }
        }

        upsert(SceneChunk(id: anchor.id, positions: positions, normals: normals, triangles: triangles, faceClasses: classes))
    }
    #endif
}
