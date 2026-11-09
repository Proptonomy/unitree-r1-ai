import Foundation
import RealityKit
import simd
#if canImport(UIKit)
import UIKit
private typealias PlatformColor = UIColor
#else
import AppKit
private typealias PlatformColor = NSColor
#endif

/// The G1 in the room: one entity per body with its visual meshes under it, moved from the poses the simulation publishes. The room's real light falls on it through
/// RealityKit's default image-based lighting. Same materials as the WebXR page: MuJoCo draws rgba as it stands, so read it as sRGB, or the robot's 0.2 black comes out mid-grey.
@MainActor
final class RobotView {
    private struct Manifest: Decodable {
        struct Mesh: Decodable { let offset: Int, vertices: Int, triangles: Int }
        struct Geom: Decodable { let body: Int, mesh: Int, pos: [Float], quat: [Float], rgba: [Float] }
        let meshes: [Mesh]
        let geoms: [Geom]
        let triangles: Int
    }

    /// MuJoCo's world, carried to where the robot should stand in the room.
    let root = Entity()
    private var bodies: [Int: Entity] = [:]
    private var poses: [Float] = []
    private var seq: UInt64 = 0
    private(set) var triangles = 0
    var hasPoses: Bool { !poses.isEmpty }

    func load(assets: URL) async throws {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: assets.appendingPathComponent("g1_render.json")))
        let blob = try Data(contentsOf: assets.appendingPathComponent("g1_render.bin"))
        var resources: [MeshResource?] = Array(repeating: nil, count: manifest.meshes.count)
        for (i, mesh) in manifest.meshes.enumerated() {
            let positionsAt = mesh.offset, normalsAt = positionsAt + 12 * mesh.vertices, facesAt = normalsAt + 12 * mesh.vertices
            let (positions, normals, faces): ([SIMD3<Float>], [SIMD3<Float>], [UInt32]) = blob.withUnsafeBytes { raw in
                var p = [SIMD3<Float>](), n = [SIMD3<Float>]()
                p.reserveCapacity(mesh.vertices); n.reserveCapacity(mesh.vertices)
                for k in 0..<mesh.vertices {
                    func f(_ at: Int) -> Float { raw.loadUnaligned(fromByteOffset: at, as: Float.self) }
                    p.append(SIMD3(f(positionsAt + 12 * k), f(positionsAt + 12 * k + 4), f(positionsAt + 12 * k + 8)))
                    n.append(SIMD3(f(normalsAt + 12 * k), f(normalsAt + 12 * k + 4), f(normalsAt + 12 * k + 8)))
                }
                let indices = (0..<(3 * mesh.triangles)).map { raw.loadUnaligned(fromByteOffset: facesAt + 4 * $0, as: UInt32.self) }
                return (p, n, indices)
            }
            var descriptor = MeshDescriptor(name: "m\(i)")
            descriptor.positions = MeshBuffer(positions)
            descriptor.normals = MeshBuffer(normals)
            descriptor.primitives = .triangles(faces)
            resources[i] = try await MeshResource(from: [descriptor])
        }
        for geom in manifest.geoms {
            guard let resource = resources[geom.mesh] else { continue }
            var material = PhysicallyBasedMaterial()
            material.baseColor = .init(tint: PlatformColor(red: CGFloat(geom.rgba[0]), green: CGFloat(geom.rgba[1]), blue: CGFloat(geom.rgba[2]), alpha: 1))
            material.roughness = .init(floatLiteral: 0.42)
            material.metallic = .init(floatLiteral: 0.25)
            let entity = ModelEntity(mesh: resource, materials: [material])
            entity.position = SIMD3(geom.pos[0], geom.pos[1], geom.pos[2])
            entity.orientation = simd_quatf(ix: geom.quat[1], iy: geom.quat[2], iz: geom.quat[3], r: geom.quat[0])
            entity.components.set(GroundingShadowComponent(castsShadow: true))
            let body: Entity
            if let known = bodies[geom.body] {
                body = known
            } else {
                body = Entity()
                bodies[geom.body] = body
                root.addChild(body)
            }
            body.addChild(entity)
        }
        triangles = manifest.triangles
        root.isEnabled = false
    }

    /// Carries MuJoCo's world to where the simulation put it. floorY: the real floor's height, where ARKit has found it.
    func apply(frame: RoomFrame, floorY: Float = 0) {
        let (rotation, position) = frame.toARKit
        let columns = (0..<3).map { c in SIMD3<Float>(Float(rotation[c][0]), Float(rotation[c][1]), Float(rotation[c][2])) }
        root.orientation = simd_quatf(float3x3(columns[0], columns[1], columns[2]))
        root.position = SIMD3(Float(position.x), Float(position.y) + floorY, Float(position.z))
        root.isEnabled = true
    }

    /// Each display frame, on the main thread. Copies out and returns at once.
    func update(from loop: SimLoop) {
        guard loop.copyPoses(into: &poses, since: &seq) else { return }
        moveBodies()
    }

    func moveBodies() {
        for (b, entity) in bodies {
            let i = 7 * b
            entity.position = SIMD3(poses[i], poses[i + 1], poses[i + 2])
            entity.orientation = simd_quatf(ix: poses[i + 4], iy: poses[i + 5], iz: poses[i + 6], r: poses[i + 3])
        }
    }

    /// For the render check on the Mac.
    func show(poses given: [Float]) {
        poses = given
        moveBodies()
    }
}
