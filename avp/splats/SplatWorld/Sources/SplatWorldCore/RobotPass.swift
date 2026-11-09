import Foundation
import Metal
import simd

/// The robot's meshes in the same Metal pass as the splats, because a CompositorLayer and a RealityView can't share an immersive space.
/// Reads a robot's `render.bin` and `render.json` (avp/native/G1Assets/robots/<id>/), as avp/native's RobotView does, and the same poses (7 floats per body: x y z, qw qx qy qz, in
/// MuJoCo's world). `bodyIndex` maps the manifest's body names to this world's model, which has other bodies in it.
/// Runs after the splat pass and loads its colour and depth, so the room can stand in front of the robot and the robot in front of the room.
/// A splat's depth is soft: a thin veil of fog in front of the robot would hide all of it. So the robot's depth test is taken `depthBias` metres nearer the eye than the robot is: a real wall
/// further in front still hides it; a veil within that distance doesn't.
public final class RobotPass {
    public static let depthBias: Float = 0.35

    private struct Manifest: Decodable {
        struct Mesh: Decodable { let offset: Int, vertices: Int, triangles: Int }
        struct Geom: Decodable { let body: Int, mesh: Int, pos: [Float], quat: [Float], rgba: [Float] }
        let meshes: [Mesh]
        let geoms: [Geom]
        let bodies: [String]
    }

    private struct DrawMesh { let vertexOffset: Int, indexOffset: Int, indexCount: Int }
    private struct Item { let body: Int, mesh: Int, local: simd_float4x4, rgba: SIMD4<Float> }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;
    struct V { packed_float3 p; packed_float3 n; };
    struct Views { float4x4 viewProjection[2]; float4 eye[2]; float bias; };
    struct Instance { float4x4 model; float4 rgba; };
    struct Out { float4 position [[position]]; float3 normal; float4 rgba; };
    vertex Out robotVertex(uint vid [[vertex_id]], ushort view [[amplification_id]],
                           const device V *verts [[buffer(0)]], constant Views &views [[buffer(1)]], constant Instance &inst [[buffer(2)]]) {
        Out o;
        float4 world = inst.model * float4(float3(verts[vid].p), 1);
        float4 clip = views.viewProjection[view] * world;
        float3 toEye = views.eye[view].xyz - world.xyz;
        float d = length(toEye);
        float3 nearer = world.xyz + toEye / max(d, 1e-4) * min(views.bias, 0.8 * d);
        float4 biased = views.viewProjection[view] * float4(nearer, 1);
        o.position = float4(clip.xy, biased.z / biased.w * clip.w, clip.w);
        o.normal = normalize((inst.model * float4(float3(verts[vid].n), 0)).xyz);
        o.rgba = inst.rgba;
        return o;
    }
    fragment float4 robotFragment(Out in [[stage_in]]) {
        // MuJoCo draws rgba as it stands: read it as sRGB, as RobotView does, and light it with soft room light from above and a warm key.
        float3 base = pow(in.rgba.rgb, 2.2);
        float3 n = normalize(in.normal);
        float hemi = 0.5 + 0.5 * n.z;
        float3 ambient = mix(float3(0.22, 0.19, 0.16), float3(0.75, 0.74, 0.72), hemi);
        float key = max(dot(n, normalize(float3(0.3, -0.4, 0.85))), 0.0);
        return float4(base * (ambient + float3(0.55, 0.5, 0.45) * key), 1);
    }
    """

    private let pipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let vertices: MTLBuffer
    private let indices: MTLBuffer
    private var meshes: [DrawMesh] = []
    private var items: [Item] = []
    public private(set) var triangles = 0
    /// Names in the manifest that this world's model doesn't have: their meshes aren't drawn.
    public private(set) var unmappedBodies: [String] = []

    /// robot: the folder with render.bin and render.json. bodyIndex: a body's index in this world's poses, by name.
    public init(device: MTLDevice, robot: URL, bodyIndex: (String) -> Int?, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, viewCount: Int) throws {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: robot.appendingPathComponent("render.json")))
        let blob = try Data(contentsOf: robot.appendingPathComponent("render.bin"))
        var vertexData = Data(), indexData = Data()
        for mesh in manifest.meshes {
            meshes.append(DrawMesh(vertexOffset: vertexData.count, indexOffset: indexData.count, indexCount: 3 * mesh.triangles))
            triangles += mesh.triangles
            let normalsAt = mesh.offset + 12 * mesh.vertices, facesAt = normalsAt + 12 * mesh.vertices
            for k in 0..<mesh.vertices {
                vertexData.append(blob.subdata(in: (mesh.offset + 12 * k)..<(mesh.offset + 12 * k + 12)))
                vertexData.append(blob.subdata(in: (normalsAt + 12 * k)..<(normalsAt + 12 * k + 12)))
            }
            indexData.append(blob.subdata(in: facesAt..<(facesAt + 12 * mesh.triangles)))
        }
        for g in manifest.geoms {
            guard let b = bodyIndex(manifest.bodies[g.body]) else {
                unmappedBodies.append(manifest.bodies[g.body])
                continue
            }
            let q = simd_quatf(ix: g.quat[1], iy: g.quat[2], iz: g.quat[3], r: g.quat[0])
            var local = simd_float4x4(q)
            local.columns.3 = SIMD4(g.pos[0], g.pos[1], g.pos[2], 1)
            items.append(Item(body: b, mesh: g.mesh, local: local, rgba: SIMD4(g.rgba[0], g.rgba[1], g.rgba[2], g.rgba[3])))
        }
        vertices = vertexData.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        indices = indexData.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }

        let library = try device.makeLibrary(source: Self.source, options: nil)
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = library.makeFunction(name: "robotVertex")
        d.fragmentFunction = library.makeFunction(name: "robotFragment")
        d.colorAttachments[0].pixelFormat = colorFormat
        d.depthAttachmentPixelFormat = depthFormat
        d.maxVertexAmplificationCount = viewCount
        d.inputPrimitiveTopology = .triangle
        pipeline = try device.makeRenderPipelineState(descriptor: d)
        let ds = MTLDepthStencilDescriptor()
        ds.depthCompareFunction = .greater  // reversed z
        ds.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: ds)!
    }

    /// poses: 7 floats per body in MuJoCo's world. viewProjections: projection * view from MuJoCo's world, one per eye. eyes: each eye in MuJoCo's world.
    public func encode(poses: [Float], viewports: [MTLViewport], viewProjections: [simd_float4x4], eyes: [SIMD3<Float>], color: MTLTexture, depth: MTLTexture,
                       rateMap: MTLRasterizationRateMap?, arrayLength: Int, to commandBuffer: MTLCommandBuffer) {
        guard !poses.isEmpty else { return }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .load
        pass.depthAttachment.storeAction = .store
        pass.rasterizationRateMap = rateMap
        pass.renderTargetArrayLength = arrayLength
        guard let e = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        e.label = "Robot"
        e.setRenderPipelineState(pipeline)
        e.setDepthStencilState(depthState)
        e.setCullMode(.back)
        e.setFrontFacing(.counterClockwise)
        e.setViewports(viewports)
        if viewports.count > 1 {
            var mappings = (0..<viewports.count).map {
                MTLVertexAmplificationViewMapping(viewportArrayIndexOffset: UInt32($0), renderTargetArrayIndexOffset: UInt32($0))
            }
            e.setVertexAmplificationCount(viewports.count, viewMappings: &mappings)
        }
        let second = viewProjections.count > 1 ? 1 : 0
        var views = (viewProjections[0], viewProjections[second], SIMD4(eyes[0], 1), SIMD4(eyes[second], 1), Self.depthBias, SIMD3<Float>(repeating: 0))
        e.setVertexBytes(&views, length: MemoryLayout.size(ofValue: views), index: 1)
        e.setVertexBuffer(vertices, offset: 0, index: 0)
        for item in items {
            let i = 7 * item.body
            guard i + 6 < poses.count else { continue }
            var body = simd_float4x4(simd_quatf(ix: poses[i + 4], iy: poses[i + 5], iz: poses[i + 6], r: poses[i + 3]))
            body.columns.3 = SIMD4(poses[i], poses[i + 1], poses[i + 2], 1)
            var instance = (body * item.local, item.rgba)
            e.setVertexBytes(&instance, length: MemoryLayout.size(ofValue: instance), index: 2)
            let m = meshes[item.mesh]
            e.setVertexBufferOffset(m.vertexOffset, index: 0)
            e.drawIndexedPrimitives(type: .triangle, indexCount: m.indexCount, indexType: .uint32, indexBuffer: indices, indexBufferOffset: m.indexOffset)
        }
        e.endEncoding()
    }
}
