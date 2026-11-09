import ARKit
import Foundation
import RealityKit

/// The real room's surfaces as invisible occluders, so a chair in front of the robot hides its legs instead of the robot being drawn over the chair.
@MainActor
final class RoomMesh {
    let root = Entity()
    private var entities: [UUID: ModelEntity] = [:]
    private let material = OcclusionMaterial()

    func apply(_ update: AnchorUpdate<MeshAnchor>) async {
        let anchor = update.anchor
        if update.event == .removed {
            entities.removeValue(forKey: anchor.id)?.removeFromParent()
            return
        }
        guard let resource = try? await Self.resource(anchor.geometry) else { return }
        let entity = entities[anchor.id] ?? {
            let e = ModelEntity()
            entities[anchor.id] = e
            root.addChild(e)
            return e
        }()
        entity.model = ModelComponent(mesh: resource, materials: [material])
        entity.transform = Transform(matrix: anchor.originFromAnchorTransform)
    }

    private static func resource(_ geometry: MeshAnchor.Geometry) async throws -> MeshResource {
        let vertices = geometry.vertices
        var points = [SIMD3<Float>]()
        points.reserveCapacity(vertices.count)
        let base = vertices.buffer.contents().advanced(by: vertices.offset)
        for i in 0..<vertices.count {
            let p = base.advanced(by: vertices.stride * i).assumingMemoryBound(to: (Float, Float, Float).self).pointee
            points.append(SIMD3(p.0, p.1, p.2))
        }
        let faces = geometry.faces
        let indexCount = faces.count * faces.primitive.indexCount
        var indices = [UInt32]()
        indices.reserveCapacity(indexCount)
        let raw = faces.buffer.contents()
        if faces.bytesPerIndex == 4 {
            let p = raw.assumingMemoryBound(to: UInt32.self)
            for i in 0..<indexCount { indices.append(p[i]) }
        } else {
            let p = raw.assumingMemoryBound(to: UInt16.self)
            for i in 0..<indexCount { indices.append(UInt32(p[i])) }
        }
        var descriptor = MeshDescriptor(name: "room")
        descriptor.positions = MeshBuffer(points)
        descriptor.primitives = .triangles(indices)
        return try await MeshResource(from: [descriptor])
    }
}
