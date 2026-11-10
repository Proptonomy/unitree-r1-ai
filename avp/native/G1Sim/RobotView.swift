import Foundation
import RealityKit
import simd
#if canImport(UIKit)
import UIKit
#else
import AppKit
#endif

/// The robot and what moves, in the room: one entity per body with its visual meshes under it, moved from the poses the simulation publishes. Under `root`, which is MuJoCo's world carried to where it stands in the room,
/// and which also holds the world's visual. Same materials as the WebXR page: MuJoCo draws rgba as it stands, so read it as sRGB, or the robot's 0.2 black comes out mid-grey.
@MainActor
final class RobotView {
    private struct Manifest: Decodable {
        struct Mesh: Decodable { let offset: Int, vertices: Int, triangles: Int }
        struct Geom: Decodable { let body: Int, mesh: Int, pos: [Float], quat: [Float], rgba: [Float] }
        let meshes: [Mesh]
        let geoms: [Geom]
        let triangles: Int
        let bodies: [String]
    }

    /// MuJoCo's world, carried to where the simulation put it.
    let root = Entity()
    private var bodies: [Int: Entity] = [:]
    private(set) var poses: [Float] = []
    private var taskMarks: [Entity] = []
    private var taskDots: [(entity: Entity, body: Int)] = []
    private var previous: [Float] = []
    private var seq: UInt64 = 0
    private var shadowFollowers: [(entity: Entity, body: Int, size: Float, lift: Float)] = []
    private var shadowLayer = 0
    private var shadowTexture: TextureResource?
    private(set) var triangles = 0
    /// Bodies that moved since the world was loaded and their props: for checks.
    var hasPoses: Bool { !poses.isEmpty }
    /// The world's light, for the robot to be lit the same: ImageBasedLightReceiverComponent.
    var lightReceiver: ImageBasedLightReceiverComponent?
    /// A baked world's light per room (HouseBuilder's probes): each body is lit by the room it's in, looked up every 15 frames. Nil: one light for all.
    var probeNear: ((SIMD3<Float>) -> Entity)?
    private var lit: [Int: [Entity]] = [:]
    private var robotEntities: [Entity] = []
    private var robotShadows: [Entity] = []
    private var worldLight = true
    private var bodyProbe: [Int: ObjectIdentifier] = [:]
    private var litFrames = 0
    /// Bodies given a new room's light so far: each costs RealityKit a component on every entity of the body.
    private(set) var relightCount = 0
    /// The body whose room lights the whole robot: its pelvis.
    var anchorBody: Int?
    private var robotBodies = Set<Int>()

    /// A robot's meshes, by what its render.json says. bodyIndex: the same robot's bodies in this world's model, which has others in it.
    func load(robot folder: URL, bodyIndex: (String) -> Int?, shiny: Bool = true) async throws {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: folder.appendingPathComponent("render.json")))
        let blob = try Data(contentsOf: folder.appendingPathComponent("render.bin"), options: .mappedIfSafe)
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
            guard let resource = resources[geom.mesh], let b = bodyIndex(manifest.bodies[geom.body]) else { continue }
            let entity = ModelEntity(mesh: resource, materials: [Self.robotMaterial(geom.rgba)])
            entity.position = SIMD3(geom.pos[0], geom.pos[1], geom.pos[2])
            entity.orientation = simd_quatf(ix: geom.quat[1], iy: geom.quat[2], iz: geom.quat[3], r: geom.quat[0])
            if let lightReceiver { entity.components.set(lightReceiver) }
            body(b).addChild(entity)
            lit[b, default: []].append(entity)
            robotEntities.append(entity)
            robotBodies.insert(b)
        }
        triangles += manifest.triangles
        root.isEnabled = false
    }

    private func body(_ b: Int) -> Entity {
        if let known = bodies[b] { return known }
        let e = Entity()
        bodies[b] = e
        root.addChild(e)
        return e
    }

    /// Painted metal for the light parts, soft rubbery black for the dark, both catching the room: a robot that's flat grey is a robot nobody believes.
    static func robotMaterial(_ rgba: [Float]) -> PhysicallyBasedMaterial {
        var m = PhysicallyBasedMaterial()
        let tone = (rgba[0] + rgba[1] + rgba[2]) / 3
        // a model's near-black reads as a silhouette with nothing to see in it: graphite, with light to catch
        let lift: Float = tone < 0.15 ? 0.3 - tone : 0
        m.baseColor = .init(tint: PlatformColor(red: CGFloat(rgba[0] + lift), green: CGFloat(rgba[1] + lift), blue: CGFloat(rgba[2] + lift * 1.1), alpha: 1))
        if tone < 0.35 {
            m.roughness = .init(floatLiteral: 0.42)
            m.metallic = .init(floatLiteral: 0.2)
            m.specular = .init(floatLiteral: 0.6)
        } else {
            // painted shells, not metal: metallic took the room's bright probe and washed the arms out to white (house-walk saw it grey them, in another light)
            m.roughness = .init(floatLiteral: 0.5)
            m.metallic = .init(floatLiteral: 0)
            m.clearcoat = .init(floatLiteral: 0.4)
            m.clearcoatRoughness = .init(floatLiteral: 0.25)
        }
        m.faceCulling = .none        // CAD parts come as open shells: a culled panel seen from behind is a hole
        return m
    }

    /// Things that move and aren't the robot: their own look from a props.g1h, one group per body, in the body's frame. See addCollider for a world that hasn't one.
    func addProps(_ asset: HouseAsset, bodyIndex: (String) -> Int?) async throws {
        for m in asset.meshes where m.group.kind == "prop" {
            let name = String(m.group.name.split(separator: ":").first ?? "")
            guard let b = bodyIndex(name) else { continue }
            var descriptor = MeshDescriptor(name: m.group.name)
            descriptor.positions = MeshBuffers.Positions(m.positions)
            descriptor.normals = MeshBuffers.Normals(m.normals)
            descriptor.primitives = .triangles(m.indices)
            let resource = try await MeshResource(from: [descriptor])
            var material = PhysicallyBasedMaterial()
            material.baseColor = .init(tint: PlatformColor(red: CGFloat(m.group.rgba[0]), green: CGFloat(m.group.rgba[1]), blue: CGFloat(m.group.rgba[2]), alpha: 1))
            material.roughness = .init(floatLiteral: max(m.group.roughness, 0.5))
            material.metallic = .init(floatLiteral: m.group.metallic)
            let e = ModelEntity(mesh: resource, materials: [material])
            if let lightReceiver { e.components.set(lightReceiver) }
            body(b).addChild(e)
            lit[b, default: []].append(e)
        }
    }

    /// What a movable collides as, drawn: for a world with no prop meshes. Plain, and exactly where the physics thinks it is.
    func addCollider(body b: Int, type: Int, size: SIMD3<Float>, pos: SIMD3<Float>, quat: simd_quatf, rgba: [Float]) {
        let mesh: MeshResource
        switch type {
        case Int(mjGEOM_SPHERE.rawValue): mesh = .generateSphere(radius: size.x)
        case Int(mjGEOM_CYLINDER.rawValue): mesh = .generateCylinder(height: size.y * 2, radius: size.x)
        case Int(mjGEOM_BOX.rawValue): mesh = .generateBox(size: size * 2, cornerRadius: min(size.x, min(size.y, size.z)) * 0.3)
        default: return
        }
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: PlatformColor(red: CGFloat(rgba[0]), green: CGFloat(rgba[1]), blue: CGFloat(rgba[2]), alpha: 1))
        material.roughness = .init(floatLiteral: 0.65)
        let e = ModelEntity(mesh: mesh, materials: [material])
        e.position = pos
        // RealityKit's cylinder stands along y, MuJoCo's along z
        e.orientation = type == Int(mjGEOM_CYLINDER.rawValue) ? quat * simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0)) : quat
        if let lightReceiver { e.components.set(lightReceiver) }
        body(b).addChild(e)
    }

    /// A soft dark patch on the floor under a body: what says a thing stands on the floor, and the one piece of grounding that works over a virtual floor and a real one alike.
    func addContactShadow(body b: Int, size: Float, opacity: Float = 0.55, robot: Bool = false) async {
        if shadowTexture == nil { shadowTexture = try? await TextureResource(image: Self.softDisc(), options: .init(semantic: .color)) }
        guard let shadowTexture else { return }
        var m = UnlitMaterial()
        m.color = .init(tint: .black)
        m.blending = .transparent(opacity: .init(scale: opacity, texture: .init(shadowTexture)))
        m.writesDepth = false       // or its see-through corners cut a square out of the shadow under it, depending on what's drawn first
        let e = ModelEntity(mesh: .generatePlane(width: 1, depth: 1), materials: [m])
        e.scale = SIMD3(size, 1, size)
        shadowLayer += 1
        root.addChild(e)
        if robot { robotShadows.append(e) }
        shadowFollowers.append((e, b, size, 0.002 + 0.001 * Float(shadowLayer)))     // each at its own height, or they flicker through each other
    }

    /// A soft disc, grey for how dark, in an opaque image: with alpha in it the premultiplied colour comes back as 1 wherever it isn't 0, and the shadow has a hard edge.
    private static func softDisc(size: Int = 128) -> CGImage {
        var px = [UInt8](repeating: 255, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let dx = (Float(x) + 0.5) / Float(size) * 2 - 1, dy = (Float(y) + 0.5) / Float(size) * 2 - 1
                let r = min(1, (dx * dx + dy * dy).squareRoot())
                let t = 1 - r
                let v = UInt8(max(0, min(255, 255 * t * t * (3 - 2 * t))))
                for c in 0..<3 { px[(y * size + x) * 4 + c] = v }
            }
        }
        let ctx = CGContext(data: &px, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        return ctx.makeImage()!
    }

    /// A task's marks in the world: a frame round each place something goes or has to be cleared from, and a dot over each thing it needs. Nil regions and no bodies: none.
    func showTask(regions: [(center: SIMD3<Float>, half: SIMD3<Float>)], bodies: [Int]) {
        for e in taskMarks { e.removeFromParent() }
        taskMarks.removeAll()
        taskDots.removeAll()
        let colour = PlatformColor(red: 0.95, green: 0.55, blue: 0.25, alpha: 1)
        func bar(_ size: SIMD3<Float>, at p: SIMD3<Float>) {
            let e = ModelEntity(mesh: .generateBox(size: size), materials: [UnlitMaterial(color: colour)])
            e.position = p
            root.addChild(e)
            taskMarks.append(e)
        }
        for r in regions {
            let z = r.center.z + r.half.z + 0.012, t: Float = 0.012
            bar(SIMD3(2 * r.half.x + t, t, t), at: SIMD3(r.center.x, r.center.y - r.half.y, z))
            bar(SIMD3(2 * r.half.x + t, t, t), at: SIMD3(r.center.x, r.center.y + r.half.y, z))
            bar(SIMD3(t, 2 * r.half.y + t, t), at: SIMD3(r.center.x - r.half.x, r.center.y, z))
            bar(SIMD3(t, 2 * r.half.y + t, t), at: SIMD3(r.center.x + r.half.x, r.center.y, z))
        }
        for b in bodies {
            let e = ModelEntity(mesh: .generateSphere(radius: 0.022), materials: [UnlitMaterial(color: colour)])
            root.addChild(e)
            taskMarks.append(e)
            taskDots.append((e, b))
        }
        if !poses.isEmpty { moveBodies() }
    }

    /// The dots go while something's held: the eyes are on the hand by then.
    func showTaskDots(_ on: Bool) {
        for d in taskDots where d.entity.isEnabled != on { d.entity.isEnabled = on }
    }

    /// Carries MuJoCo's world to where the simulation put it. floorY: the real floor's height, where ARKit has found it, when its floor is the world's.
    func apply(frame: RoomFrame, floorY: Float = 0) {
        let (rotation, position) = frame.toARKit
        let columns = (0..<3).map { c in SIMD3<Float>(Float(rotation[c][0]), Float(rotation[c][1]), Float(rotation[c][2])) }
        root.orientation = simd_quatf(float3x3(columns[0], columns[1], columns[2]))
        root.position = SIMD3(Float(position.x), Float(position.y) + floorY, Float(position.z))
        root.isEnabled = true
    }

    /// Each display frame, on the main thread. Copies out and returns at once.
    func update(from loop: SimLoop) {
        guard loop.copyPoses(into: &poses, previous: &previous, since: &seq) else {
            guard loop.interpolated else { return }
            moveBodies(alpha: loop.renderAlpha())
            return
        }
        moveBodies(alpha: loop.interpolated ? loop.renderAlpha() : 1)
    }

    func moveBodies(alpha: Float = 1) {
        let blend = alpha < 1 && previous.count == poses.count
        func at(_ i: Int) -> (SIMD3<Float>, simd_quatf) {
            if blend {
                let p0 = SIMD3(previous[i], previous[i + 1], previous[i + 2]), p1 = SIMD3(poses[i], poses[i + 1], poses[i + 2])
                let q0 = SIMD4(previous[i + 4], previous[i + 5], previous[i + 6], previous[i + 3])
                var q1 = SIMD4(poses[i + 4], poses[i + 5], poses[i + 6], poses[i + 3])
                if simd_dot(q0, q1) < 0 { q1 = -q1 }
                return (p0 + (p1 - p0) * alpha, simd_quatf(vector: simd_normalize(q0 + (q1 - q0) * alpha)))
            }
            return (SIMD3(poses[i], poses[i + 1], poses[i + 2]), simd_quatf(ix: poses[i + 4], iy: poses[i + 5], iz: poses[i + 6], r: poses[i + 3]))
        }
        for (b, entity) in bodies {
            let (p, q) = at(7 * b)
            entity.position = p
            entity.orientation = q
        }
        for d in taskDots {
            let (p, _) = at(7 * d.body)
            d.entity.position = SIMD3(p.x, p.y, p.z + 0.16)
        }
        relight()
        for s in shadowFollowers {
            let (p, _) = at(7 * s.body)
            s.entity.position = SIMD3(p.x, p.y, s.lift)
            // lying flat on MuJoCo's floor, z up: a plane's normal is y. Fainter as it lifts off.
            s.entity.orientation = simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0))
            s.entity.scale = SIMD3(repeating: s.size) * (1 + min(p.z, 1) * 0.35)
        }
    }

    /// Each body lit by its room's probe, as G1 House's RobotScene does it. MuJoCo's x, y, z are the house's x, -z, y.
    private func relight() {
        defer { litFrames += 1 }
        guard litFrames % 15 == 0, worldLight, let probeNear else { return }
        // The robot takes one room's light, by its pelvis, all of it at once: a body per room had it in two lights at every doorway, and on the Mac
        // that doubled what a frame cost for as long as it walked (g1sim-check frames). The things it handles each take their own.
        func at(_ b: Int) -> SIMD3<Float> { SIMD3(poses[7 * b], poses[7 * b + 2], -poses[7 * b + 1]) }
        let robotProbe = anchorBody.flatMap { poses.count > 7 * $0 + 2 ? probeNear(at($0)) : nil }
        for (b, entities) in lit where poses.count > 7 * b + 2 {
            let probe = robotBodies.contains(b) ? (robotProbe ?? probeNear(at(b))) : probeNear(at(b))
            let id = ObjectIdentifier(probe)
            guard bodyProbe[b] != id else { continue }
            bodyProbe[b] = id
            relightCount += 1
            let receiver = ImageBasedLightReceiverComponent(imageBasedLight: probe)
            for e in entities { e.components.set(receiver) }
        }
    }

    /// The world's light (its probes or its one light) or, with the house off, none of ours: lit as the real room's things are.
    func useWorldLight(_ on: Bool) {
        guard on != worldLight else { return }
        worldLight = on
        bodyProbe = [:]
        for entities in lit.values {
            for e in entities {
                if on, let lightReceiver { e.components.set(lightReceiver) } else { e.components.remove(ImageBasedLightReceiverComponent.self) }
            }
        }
        litFrames = 0
    }

    /// The robot's meshes and its own shadows, not the things it handles.
    func showRobot(_ on: Bool) {
        for e in robotEntities + robotShadows where e.isEnabled != on { e.isEnabled = on }
    }

    /// For the render check on the Mac.
    func show(poses given: [Float]) {
        poses = given
        moveBodies()
    }
}
