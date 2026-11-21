// The robot's view as a surface in the room. One LowLevelMesh and one LowLevelTexture, rewritten in place per frame.
// The floor frame: x right, y up, -z forward from the robot's feet, metres. Life-size puts the robot's feet at yours, so
// its floor lies on your floor; tabletop shrinks it to a fifth on a table in front of you.
import Metal
import RealityKit
import simd
import UIKit

enum ViewMode: String, CaseIterable, Identifiable {
    case life = "Life-size"
    case table = "Tabletop"
    var id: String { rawValue }
}

@MainActor
final class DepthRenderer {
    let root = Entity()
    let surface = ModelEntity()
    let probeRing = ModelEntity()
    let robotMarker: ModelEntity
    private let mesh: LowLevelMesh
    private let texture: LowLevelTexture
    private let queue: MTLCommandQueue
    private let staging: MTLBuffer
    private let W: Int, H: Int
    private var ringRadius: Float = -1

    init(width: Int, height: Int, gw: Int, gh: Int) throws {
        W = width; H = height
        let desc = LowLevelMesh.Descriptor(
            vertexCapacity: gw * gh,
            vertexAttributes: [.init(semantic: .position, format: .float3, offset: 0), .init(semantic: .uv0, format: .float2, offset: 16)],
            vertexLayouts: [.init(bufferIndex: 0, bufferStride: MemoryLayout<Vertex>.stride)],
            indexCapacity: (gw - 1) * (gh - 1) * 6, indexType: .uint32)
        mesh = try LowLevelMesh(descriptor: desc)
        texture = try LowLevelTexture(descriptor: .init(pixelFormat: .rgba8Unorm_srgb, width: width, height: height, textureUsage: [.shaderRead]))
        let dev = MTLCreateSystemDefaultDevice()!
        queue = dev.makeCommandQueue()!
        staging = dev.makeBuffer(length: width * height * 4, options: .storageModeShared)!
        var mat = UnlitMaterial()
        mat.color = .init(texture: .init(try TextureResource(from: texture)))
        mat.faceCulling = .none
        surface.model = ModelComponent(mesh: try MeshResource(from: mesh), materials: [mat])
        root.addChild(surface)

        // distance rings on the floor every metre, the front 150 degrees, and the walking path's edges (±35 cm)
        var faint = UnlitMaterial(color: UIColor(white: 1, alpha: 0.28))
        faint.blending = .transparent(opacity: 0.28)
        for r in 1...6 {
            if let m = Self.arc(radius: Float(r), width: 0.012) { root.addChild(ModelEntity(mesh: m, materials: [faint])) }
        }
        var path = UnlitMaterial(color: UIColor(red: 1, green: 0.55, blue: 0.1, alpha: 0.5))
        path.blending = .transparent(opacity: 0.5)
        for x in [-0.35, 0.35] as [Float] {
            let e = ModelEntity(mesh: .generateBox(width: 0.012, height: 0.002, depth: 3.85), materials: [path])
            e.position = [x, 0.004, -(0.15 + 3.85 / 2)]
            root.addChild(e)
        }
        var cyan = UnlitMaterial(color: UIColor(red: 0, green: 0.9, blue: 1, alpha: 0.9))
        cyan.blending = .transparent(opacity: 0.9)
        probeRing.model = ModelComponent(mesh: .generateBox(size: 0.001), materials: [cyan])
        root.addChild(probeRing)
        // where the robot stands, in tabletop view: its footprint (an R1 is about 0.45 m across) and a pointer the way it
        // faces, flat on the floor so it doesn't hide the view you look at over its shoulder
        var grey = UnlitMaterial(color: UIColor(white: 0.9, alpha: 0.7))
        grey.blending = .transparent(opacity: 0.7)
        robotMarker = ModelEntity(mesh: .generateCylinder(height: 0.02, radius: 0.22), materials: [grey])
        robotMarker.position = [0, 0.01, 0]
        let pointer = ModelEntity(mesh: .generateBox(width: 0.06, height: 0.02, depth: 0.3), materials: [grey])
        pointer.position = [0, 0, -0.33]
        robotMarker.addChild(pointer)
        root.addChild(robotMarker)
        setView(.life)
    }

    func setView(_ v: ViewMode) {
        switch v {
        case .life:
            root.transform = Transform(scale: .one, rotation: simd_quatf(), translation: .zero)
            robotMarker.isEnabled = false
        case .table:
            root.transform = Transform(scale: SIMD3(repeating: 0.2), rotation: simd_quatf(), translation: [0, 0.8, -0.35])
            robotMarker.isEnabled = true
        }
    }

    func setProbe(_ r: Float) {
        guard abs(r - ringRadius) > 0.005 else { return }
        ringRadius = r
        if let m = Self.arc(radius: r, width: max(0.02, 0.01 * r), y: 0.006) { probeRing.model?.mesh = m }
    }

    func apply(_ f: MeshFrame) {
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { dst in
            f.vertices.withUnsafeBytes { src in dst.baseAddress!.copyMemory(from: src.baseAddress!, byteCount: min(src.count, dst.count)) }
        }
        mesh.withUnsafeMutableIndices { dst in
            f.indices.withUnsafeBytes { src in
                if src.count > 0 { dst.baseAddress!.copyMemory(from: src.baseAddress!, byteCount: min(src.count, dst.count)) }
            }
        }
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: f.indices.count, topology: .triangle, bounds: BoundingBox(min: f.bmin, max: f.bmax))])
        f.rgba.withUnsafeBytes { staging.contents().copyMemory(from: $0.baseAddress!, byteCount: min($0.count, staging.length)) }
        guard let cb = queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return }
        let t = texture.replace(using: cb)
        blit.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: W * 4, sourceBytesPerImage: W * H * 4,
                  sourceSize: MTLSize(width: W, height: H, depth: 1), to: t, destinationSlice: 0, destinationLevel: 0,
                  destinationOrigin: MTLOrigin())
        blit.endEncoding()
        cb.commit()
    }

    /// A flat ring segment on the floor (front ±75 degrees) as a triangle strip.
    static func arc(radius r: Float, width w: Float, y: Float = 0.003) -> MeshResource? {
        let n = 96, a0 = -75 * Float.pi / 180, a1 = 75 * Float.pi / 180
        var pos: [SIMD3<Float>] = [], idx: [UInt32] = []
        for k in 0...n {
            let a = a0 + (a1 - a0) * Float(k) / Float(n)
            let dir = SIMD3<Float>(sin(a), 0, -cos(a))
            pos.append(dir * (r - w / 2) + [0, y, 0]); pos.append(dir * (r + w / 2) + [0, y, 0])
            if k < n {
                let i = UInt32(2 * k)
                idx += [i, i + 1, i + 2, i + 1, i + 3, i + 2]
            }
        }
        var d = MeshDescriptor(name: "arc")
        d.positions = MeshBuffers.Positions(pos)
        d.primitives = .triangles(idx + idx.reversed())  // both faces
        return try? MeshResource.generate(from: [d])
    }
}
