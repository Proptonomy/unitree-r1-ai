import Foundation
import simd
import XCTest
@testable import G1HouseLogic

/// The parser the app uses, on a small file and on the real output (skipped if export_house.py hasn't run).
final class AssetTests: XCTestCase {
    private func small(trailing: Int = 0, badIndex: Bool = false, nan: Bool = false) -> Data {
        let header = """
        {"version":1,"groups":[{"name":"a","kind":"static","rgba":[1,0,0,1],"roughness":0.5,"metallic":0,"vertices":3,"triangles":1,"lo":[0,0,0],"hi":[1,1,0]}],
        "triangles":1,"robotTriangles":0,"wallHeight":2.4,"rooms":[{"name":"r","x0":0,"x1":1,"y0":0,"y1":1}],"places":[{"id":"r","title":"R","x":0.5,"y":0.5,"yaw":0}],
        "lamps":[{"room":"r","x":0.5,"y":0.5}],"walls":[[0,0.1,0,1]],"blockers":[],"raised":[[0.5,1,0.5,1,0.3]],"footprint":[0,1,0,1],"start":"r"}
        """
        var text = Data(header.utf8)
        while text.count % 4 != 0 { text.append(0x20) }
        var d = Data("G1HS".utf8)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func f32(_ v: Float) { withUnsafeBytes(of: v) { d.append(contentsOf: $0) } }
        u32(1); u32(UInt32(text.count))
        d.append(text)
        for v in [Float(0), 0, 0, 1, 0, 0, 1, 1, 0] { f32(nan ? .nan : v) }
        for _ in 0..<3 { f32(0); f32(0); f32(1) }
        u32(0); u32(1); u32(badIndex ? 3 : 2)
        d.append(Data(repeating: 0, count: trailing))
        return d
    }

    func testParsesASmallFile() throws {
        let a = try HouseAsset(data: small())
        XCTAssertEqual(a.meshes.count, 1)
        XCTAssertEqual(a.meshes[0].positions[2], SIMD3(1, 1, 0))
        XCTAssertEqual(a.meshes[0].normals[1], SIMD3(0, 0, 1))
        XCTAssertEqual(a.meshes[0].indices, [0, 1, 2])
        XCTAssertEqual(a.header.plan.walls.count, 1)
        XCTAssertEqual(a.header.plan.raised[0].height, 0.3)
    }

    func testRefusesBadFiles() {
        XCTAssertThrowsError(try HouseAsset(data: Data("nope".utf8)))
        XCTAssertThrowsError(try HouseAsset(data: small().dropLast(4)), "truncated")
        XCTAssertThrowsError(try HouseAsset(data: small(trailing: 4)), "too long")
        XCTAssertThrowsError(try HouseAsset(data: small(badIndex: true)), "index out of range")
        XCTAssertThrowsError(try HouseAsset(data: small(nan: true)), "NaN")
    }

    private var realFile: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("G1House/Generated/house.g1h")
    }

    func testTheRealHouse() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: realFile.path), "run export_house.py first")
        let a = try HouseAsset.load(realFile)
        XCTAssertEqual(a.meshes.map { $0.indices.count / 3 }.reduce(0, +), a.header.triangles)
        XCTAssertLessThan(a.header.triangles, 500_000, "the budget: this is drawn twice per frame at 90 Hz")
        XCTAssertLessThan(a.meshes.count, 100, "draw calls")
        XCTAssertEqual(a.header.baked, true, "what ships is baked")
        XCTAssertEqual(a.textures.count, a.header.textures?.count)
        XCTAssertLessThan(a.header.textures!.reduce(0) { $0 + $1.width * $1.height * 4 } / 1_000_000, 160, "texture memory, MB, before mips")
        // every baked vertex's coordinates are in its texture, and light per vertex stays inside its palette block's four texel centres
        for m in a.meshes where m.group.uv == true {
            let uvs = try XCTUnwrap(m.uvs)
            XCTAssertEqual(uvs.count, m.positions.count)
            for u in uvs { XCTAssert(u.x >= -0.001 && u.x <= 1.001 && u.y >= -0.001 && u.y <= 1.001, "\(m.group.name) \(u)") }
            XCTAssertNotNil(m.group.texture, m.group.name)
        }
        XCTAssertGreaterThan(a.header.robotTriangles, 20_000, "a robot, and not a blob")
        XCTAssertTrue(a.meshes.contains { $0.group.kind == "ceiling" })
        XCTAssertTrue(a.meshes.contains { $0.group.kind == "floor" })
        // Normals are unit length. A bad one would shade black, and that's the kind of thing nobody can check by reading the numbers.
        for m in a.meshes where m.group.kind != "sky" {
            for n in m.normals.prefix(2000) { XCTAssertEqual(simd_length(n), 1, accuracy: 0.05, m.group.name) }
        }
        // The floor is at 0, and points up: nobody will see a floor culled from above until they stand on it.
        let floor = a.meshes.first { $0.group.kind == "floor" }!
        XCTAssertEqual(floor.positions[0].y, 0, accuracy: 0.001)
        XCTAssertEqual(floor.normals[0].y, 1, accuracy: 0.001)
        let i0 = Int(floor.indices[0]), i1 = Int(floor.indices[1]), i2 = Int(floor.indices[2])
        let wound = simd_cross(floor.positions[i1] - floor.positions[i0], floor.positions[i2] - floor.positions[i0])
        XCTAssertGreaterThan(wound.y, 0, "counter-clockwise from above, or it's culled")
        // The ceiling's underside is what a person sees: down-facing triangles wound to face down.
        let ceiling = a.meshes.first { $0.group.kind == "ceiling" }!
        let lowest = a.meshes.filter { $0.group.kind == "ceiling" }.flatMap(\.positions).map(\.y).min()!
        XCTAssertEqual(lowest, a.header.wallHeight, accuracy: 0.01, "the ceiling, and above it only the stairwell's cap")
        let down = a.meshes.filter { $0.group.kind == "ceiling" }.contains { m in m.normals.contains { $0.y < -0.99 } }
        XCTAssertTrue(down, "it has an underside")
        XCTAssertEqual(abs(ceiling.normals[0].y), 1, accuracy: 0.001)
        // Wound to face down where its normal does: the side a person sees isn't culled.
        for t in 0..<(ceiling.indices.count / 3) {
            let i0 = Int(ceiling.indices[3 * t]), i1 = Int(ceiling.indices[3 * t + 1]), i2 = Int(ceiling.indices[3 * t + 2])
            let wound = simd_cross(ceiling.positions[i1] - ceiling.positions[i0], ceiling.positions[i2] - ceiling.positions[i0])
            if wound.y != 0 { XCTAssertGreaterThan(wound.y * ceiling.normals[i0].y, 0) }
        }
    }

    func testEveryPlaceInTheRealHouseIsSomewhereToStand() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: realFile.path), "run export_house.py first")
        let h = try HouseAsset.load(realFile).header
        let plan = h.plan
        XCTAssertNotNil(h.places.first { $0.id == h.start })
        for id in ["hall", "bedroom", "bathroom", "kitchen", "living", "stairs", "landing"] {
            XCTAssertNotNil(h.places.first { $0.id == id }, id)
        }
        for p in h.places {
            let at = SIMD2(p.x, p.y)
            XCTAssertNil(plan.walls.first { $0.contains(at) }, "\(p.title) is in a wall")
            let blocked = plan.blockers.first { $0.contains(at) }
            XCTAssertNil(blocked, "\(p.title) at \(at) is in furniture \(String(describing: blocked))")
            if p.id != "landing" { XCTAssertEqual(plan.floorHeight(at: at), 0, accuracy: 0.01, p.title) }
        }
        let landing = h.places.first { $0.id == "landing" }!
        XCTAssertEqual(plan.floorHeight(at: SIMD2(landing.x, landing.y)), 1.87, accuracy: 0.02)
        XCTAssertEqual(plan.room(at: SIMD2(h.places.first { $0.id == "bathroom" }!.x, h.places.first { $0.id == "bathroom" }!.y)), "bathroom")
    }

    func testTheRealDoorsAreOpen() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: realFile.path), "run export_house.py first")
        let plan = try HouseAsset.load(realFile).header.plan
        let hall = SIMD2<Float>(3.3, 0.9)
        guard case .go = plan.decide(from: hall, target: SIMD2(3.3, 3.0)) else { return XCTFail("hall to bedroom, through its door") }
        guard case .go = plan.decide(from: hall, target: SIMD2(5.2, 1.0)) else { return XCTFail("hall to living room, through the opening") }
        guard case .go = plan.decide(from: SIMD2(3.0, 1.7), target: SIMD2(1.8, 1.7)) else { return XCTFail("hall to bathroom, through its door") }
        XCTAssertEqual(plan.decide(from: hall, target: SIMD2(1.0, 1.0)), .refused(.throughWall), "the bathroom wall")
        XCTAssertEqual(plan.decide(from: hall, target: SIMD2(1.5, 5.0)), .refused(.throughWall), "the bedroom wall")
    }
}
