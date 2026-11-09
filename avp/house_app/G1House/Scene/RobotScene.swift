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
    /// What each body's parts are lit by: the probe of the room it's in, swapped as it moves (`relight`).
    private var bodyModels: [Int: [ModelEntity]] = [:]
    private var bodyProbe: [Int: ObjectIdentifier] = [:]
    private var frameCount = 0
    /// Soft dark discs under what moves: a bake can't shadow it, and without them it floats. (entity, body, size, how dark)
    private var shadows: [(entity: Entity, body: Int, size: Float, opacity: Float, lift: Float)] = []
    private var restHeight: [Int: Float] = [:]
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
            if m.group.kind == "robot" {
                // The G1's shells are painted plastic and its joints dark anodised metal: metallic all over, in a room's light, made its white parts grey.
                let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                pbr.roughness = .init(floatLiteral: lum < 0.2 ? 0.38 : 0.5)
                pbr.metallic = .init(floatLiteral: lum < 0.2 ? 0.35 : 0)
                pbr.specular = .init(floatLiteral: 0.5)
            } else {
                pbr.roughness = .init(floatLiteral: m.group.roughness)
                pbr.metallic = .init(floatLiteral: m.group.metallic)
            }
            let entity = ModelEntity(mesh: try await MeshResource(from: [d]), materials: [pbr])
            entity.components.set(receiver)
            bodyModels[b, default: []].append(entity)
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
        // which body is which, by the names export_house.py gives the groups ("pelvis:0")
        func body(_ prefix: String) -> Int? { moving.meshes.first { $0.group.name.hasPrefix(prefix + ":") }?.group.body }
        try await addShadows([(body("pelvis"), 0.9, 0.5), (body("left_ankle_roll_link"), 0.3, 0.6), (body("right_ankle_roll_link"), 0.3, 0.6)]
                             + Set(moving.meshes.filter { $0.group.kind == "prop" && !$0.group.name.hasPrefix("crumb") }.compactMap(\.group.body)).map { (Optional($0), Float(0.45), Float(0.45)) })
    }

    /// Pelvis: a wide soft pool. Feet: small and darker. Props: their own. Each is four black discs, nested and faded with OpacityComponent: a soft edge in four steps. A material's
    /// transparency would be one draw call, but drew nothing at all in the Mac's offscreen RealityKit, the only place this can be looked at tonight.
    private func addShadows(_ list: [(Int?, Float, Float)]) async throws {
        var m = UnlitMaterial(color: .black)
        m.faceCulling = .back
        let disc = MeshResource.generateCylinder(height: 0.0005, radius: 0.5)
        let rings: [Float] = [1.0, 0.78, 0.58, 0.4, 0.24]
        for case let (body?, size, opacity) in list {
            let e = ModelEntity()
            for (k, r) in rings.enumerated() {
                let d = ModelEntity(mesh: disc, materials: [m])
                d.scale = SIMD3(r, 1, r)
                d.position.y = 0.0006 * Float(k)
                // each step's share, so the centre comes to `opacity`
                d.components.set(OpacityComponent(opacity: 1 - pow(1 - opacity, 1 / Float(rings.count))))
                e.addChild(d)
                drawCalls += 1
            }
            e.orientation = simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0))     // the disc's axis from +y to MuJoCo's +z
            e.scale = SIMD3(size, 1, size)
            world.addChild(e)
            shadows.append((e, body, size, opacity, 0.016 + 0.003 * Float(shadows.count)))     // over a 12 mm rug, and each at its own height or they flicker through each other
        }
    }

    /// A soft disc, grey for how dark, in an opaque image: Robot World's. Used as the opacity texture.
    static func softDisc(size: Int = 128) -> CGImage {
        var px = [UInt8](repeating: 255, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let dx = (Float(x) + 0.5) / Float(size) * 2 - 1, dy = (Float(y) + 0.5) / Float(size) * 2 - 1
                let t = 1 - min(1, (dx * dx + dy * dy).squareRoot())
                let v = UInt8(max(0, min(255, 255 * t * t * (3 - 2 * t))))
                for c in 0..<3 { px[(y * size + x) * 4 + c] = v }
            }
        }
        let ctx = CGContext(data: &px, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        return ctx.makeImage()!
    }

    /// Under each body, on the floor, fading as it lifts off; and each body lit by its room. Every frame for the shadows, every 15th for the light.
    private func placeShadowsAndLight() {
        for s in shadows where poses.count > 7 * s.body + 2 {
            let x = poses[7 * s.body], y = poses[7 * s.body + 1], z = poses[7 * s.body + 2]
            let rest = restHeight[s.body] ?? z
            if restHeight[s.body] == nil { restHeight[s.body] = z }
            let lift = max(0, z - rest)
            s.entity.position = SIMD3(x, y, s.lift)
            let fade = max(0, 1 - lift / 0.6)
            s.entity.scale = SIMD3(s.size * (1 + lift * 0.8), 1, s.size * (1 + lift * 0.8))
            s.entity.isEnabled = fade > 0.02
            for (k, d) in s.entity.children.enumerated() {
                let step = 1 - pow(1 - s.opacity * fade, 1 / Float(s.entity.children.count))
                _ = k
                d.components.set(OpacityComponent(opacity: step))
            }
        }
        frameCount += 1
        guard frameCount % 15 == 0, !built.probes.isEmpty else { return }
        for (b, models) in bodyModels where poses.count > 7 * b + 2 {
            let at = SIMD3(poses[7 * b], poses[7 * b + 2], -poses[7 * b + 1])     // MuJoCo to the house's axes
            let probe = built.probe(near: at)
            let id = ObjectIdentifier(probe)
            guard bodyProbe[b] != id else { continue }
            bodyProbe[b] = id
            let receiver = ImageBasedLightReceiverComponent(imageBasedLight: probe)
            for e in models { e.components.set(receiver) }
        }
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
        placeShadowsAndLight()
    }
}
