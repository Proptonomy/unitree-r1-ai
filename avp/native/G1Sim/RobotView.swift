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
    private let heading = Mapper()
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

    /// As g1_live.RobotPicture: its feet `ahead` metres in front of where the person is, facing the way they face, so its left is their left.
    /// Standing on the real floor: ARKit's y = 0 is the floor under the person when the space opened, as the model's z = 0 is.
    func place(head: [Double], pelvisBody: Int, ahead: Double = 1.1) {
        guard poses.count > 7 * pelvisBody + 2 else { return }
        let base = V3(Double(poses[7 * pelvisBody]), Double(poses[7 * pelvisBody + 1]), 0)
        let (_, yaw) = heading.shoulderCenter(head)     // its own Mapper: the simulation thread is using the one in the mirror
        let R = rotz(yaw)
        var feet = AR2R * V3(head[0], head[1], head[2]) + R * V3(ahead, 0, 0)
        feet.z = 0
        let origin = feet - R * V3(base.x, base.y, 0)
        let toARKit = AR2R.transpose * R
        let columns = (0..<3).map { c in SIMD3<Float>(Float(toARKit[c][0]), Float(toARKit[c][1]), Float(toARKit[c][2])) }
        root.orientation = simd_quatf(float3x3(columns[0], columns[1], columns[2]))
        let at = AR2R.transpose * origin
        root.position = SIMD3(Float(at.x), Float(at.y), Float(at.z))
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
