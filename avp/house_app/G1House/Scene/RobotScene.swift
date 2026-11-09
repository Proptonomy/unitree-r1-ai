import CoreGraphics
import Foundation
import RealityKit
import simd
#if canImport(G1HouseLogic)
@testable import G1HouseLogic
#endif

/// The sheet as a surface that changes every frame. The rest of the house doesn't.
@MainActor
final class SheetView {
    let entity: ModelEntity
    private let mesh: LowLevelMesh
    private var surface: ClothSurface
    private let order: [Int]
    private var grid: [SIMD3<Float>]

    init(meta: RobotMeta.Sheet, material: RealityKit.Material) async throws {
        surface = ClothSurface(nx: meta.nx, ny: meta.ny)
        order = meta.order
        grid = [SIMD3<Float>](repeating: .zero, count: meta.nx * meta.ny)
        var d = LowLevelMesh.Descriptor()
        d.vertexAttributes = [.init(semantic: .position, format: .float3, offset: 0), .init(semantic: .normal, format: .float3, offset: 12)]
        d.vertexLayouts = [.init(bufferIndex: 0, bufferStride: 24)]
        d.vertexCapacity = surface.vertexCount
        d.indexCapacity = surface.indices.count
        d.indexType = .uint32
        mesh = try LowLevelMesh(descriptor: d)
        let indices = surface.indices
        mesh.withUnsafeMutableIndices { raw in
            let out = raw.bindMemory(to: UInt32.self)
            for i in indices.indices { out[i] = indices[i] }
        }
        // bounds for the whole house: it's carried around, and it mustn't be culled by last frame's box
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: indices.count, topology: .triangle, bounds: BoundingBox(min: [-2, -2, -1], max: [12, 10, 4]))])
        let resource = try await MeshResource(from: mesh)
        entity = ModelEntity(mesh: resource, materials: [material])
        entity.name = "sheet"
    }

    /// points: x y z of each flex vertex, as the simulation publishes.
    func update(points: [Float]) {
        guard points.count == 3 * order.count else { return }
        for (i, k) in order.enumerated() { grid[i] = SIMD3(points[3 * k], points[3 * k + 1], points[3 * k + 2]) }
        var s = surface
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            s.evaluate(grid: grid, into: raw.bindMemory(to: Float.self))
        }
        surface = s
    }
}

/// The live house: the building from house.g1h, and what moves from the simulation. `world` is MuJoCo's world, carried by the room's frame to where the person is.
@MainActor
final class RobotScene {
    let world = Entity()
    let built: HouseBuilder.Built
    let sheet: SheetView
    private var bodies: [Int: Entity] = [:]
    private var poses: [Float] = []
    private var points: [Float] = []
    private var seq: UInt64 = 0
    private(set) var drawCalls = 0
    private(set) var triangles = 0

    init(house: HouseAsset, moving: HouseAsset, meta: RobotMeta) async throws {
        built = try await HouseBuilder.build(house, keep: { $0.kind != "robot" && $0.kind != "prop" })
        // the house's axes (x east, y up, z = -north) in MuJoCo's (x east, y north, z up)
        built.root.orientation = simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0))
        world.addChild(built.root)
        let receiver = ImageBasedLightReceiverComponent(imageBasedLight: built.light)
        drawCalls = built.drawCalls
        triangles = house.meshes.filter { $0.group.kind != "robot" && $0.group.kind != "prop" }.map { $0.indices.count / 3 }.reduce(0, +)
        for m in moving.meshes {
            guard let b = m.group.body else { continue }
            var d = MeshDescriptor(name: m.group.name)
            d.positions = MeshBuffers.Positions(m.positions)
            d.normals = MeshBuffers.Normals(m.normals)
            d.primitives = .triangles(m.indices)
            var pbr = PhysicallyBasedMaterial()
            let c = m.group.rgba
            pbr.baseColor = .init(tint: PlatformColor(red: CGFloat(c[0]), green: CGFloat(c[1]), blue: CGFloat(c[2]), alpha: 1))
            pbr.roughness = .init(floatLiteral: m.group.roughness)
            pbr.metallic = .init(floatLiteral: m.group.metallic)
            let entity = ModelEntity(mesh: try await MeshResource(from: [d]), materials: [pbr])
            entity.components.set(receiver)
            let parent: Entity
            if let known = bodies[b] {
                parent = known
            } else {
                parent = Entity()
                parent.name = "body\(b)"
                bodies[b] = parent
                world.addChild(parent)
            }
            parent.addChild(entity)
            drawCalls += 1
            triangles += m.indices.count / 3
        }
        var cloth = PhysicallyBasedMaterial()
        cloth.baseColor = .init(tint: PlatformColor(red: 0.96, green: 0.96, blue: 0.98, alpha: 1))
        cloth.roughness = .init(floatLiteral: 0.9)
        cloth.metallic = .init(floatLiteral: 0)
        cloth.specular = .init(floatLiteral: Look.specular)
        cloth.faceCulling = .none
        sheet = try await SheetView(meta: meta.sheetGrid, material: cloth)
        sheet.entity.components.set(receiver)
        world.addChild(sheet.entity)
        drawCalls += 1
        world.isEnabled = false
    }

    /// floorY: the real floor's height, only in the view where the floors are the same. Inside, the frame already has the house where it belongs.
    func apply(frame: RoomFrame, floorY: Float) {
        let (rotation, position) = frame.toARKit
        let columns = (0..<3).map { c in SIMD3<Float>(Float(rotation[c][0]), Float(rotation[c][1]), Float(rotation[c][2])) }
        world.orientation = simd_quatf(float3x3(columns[0], columns[1], columns[2]))
        world.position = SIMD3(Float(position.x), Float(position.y) + floorY, Float(position.z))
    }

    /// Each display frame, on the main thread. Copies out and returns at once when nothing's new.
    func update(from loop: RobotLoop) {
        guard loop.copyState(poses: &poses, sheet: &points, since: &seq), !poses.isEmpty else { return }
        for (b, entity) in bodies {
            let i = 7 * b
            entity.position = SIMD3(poses[i], poses[i + 1], poses[i + 2])
            entity.orientation = simd_quatf(ix: poses[i + 4], iy: poses[i + 5], iz: poses[i + 6], r: poses[i + 3])
        }
        sheet.update(points: points)
    }
}
