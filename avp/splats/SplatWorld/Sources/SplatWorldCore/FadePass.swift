import Foundation
import Metal

/// The world's opacity. A compositor layer has no OpacityComponent, and the renderer behind has no global alpha, so the finished frame is scaled afterwards, colour and alpha alike:
/// its colours are premultiplied, so that is exactly the world seen at that opacity over the real room.
final class FadePass {
    private static let source = """
    #include <metal_stdlib>
    using namespace metal;
    struct Out { float4 position [[position]]; };
    vertex Out fadeVertex(uint vid [[vertex_id]], ushort view [[amplification_id]]) {
        float2 uv = float2((vid << 1) & 2, vid & 2);
        Out o;
        o.position = float4(uv * 2 - 1, 0, 1);
        return o;
    }
    fragment float4 fadeFragment(constant float &opacity [[buffer(0)]]) { return float4(0, 0, 0, opacity); }
    """

    private let pipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let viewCount: Int

    init(device: MTLDevice, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, viewCount: Int) throws {
        self.viewCount = viewCount
        let library = try device.makeLibrary(source: Self.source, options: nil)
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = library.makeFunction(name: "fadeVertex")
        d.fragmentFunction = library.makeFunction(name: "fadeFragment")
        let c = d.colorAttachments[0]!
        c.pixelFormat = colorFormat
        c.isBlendingEnabled = true
        c.sourceRGBBlendFactor = .zero
        c.destinationRGBBlendFactor = .sourceAlpha
        c.sourceAlphaBlendFactor = .zero
        c.destinationAlphaBlendFactor = .sourceAlpha
        d.depthAttachmentPixelFormat = depthFormat
        d.maxVertexAmplificationCount = viewCount
        d.inputPrimitiveTopology = .triangle
        pipeline = try device.makeRenderPipelineState(descriptor: d)
        let ds = MTLDepthStencilDescriptor()
        ds.depthCompareFunction = .always
        ds.isDepthWriteEnabled = false
        depthState = device.makeDepthStencilState(descriptor: ds)!
    }

    func encode(opacity: Float, viewports: [MTLViewport], color: MTLTexture, depth: MTLTexture, rateMap: MTLRasterizationRateMap?, arrayLength: Int, to commandBuffer: MTLCommandBuffer) {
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
        e.label = "Fade"
        e.setRenderPipelineState(pipeline)
        e.setDepthStencilState(depthState)
        e.setCullMode(.none)
        e.setViewports(viewports)
        if viewports.count > 1 {
            var mappings = (0..<viewports.count).map {
                MTLVertexAmplificationViewMapping(viewportArrayIndexOffset: UInt32($0), renderTargetArrayIndexOffset: UInt32($0))
            }
            e.setVertexAmplificationCount(viewports.count, viewMappings: &mappings)
        }
        var o = max(0, min(1, opacity))
        e.setFragmentBytes(&o, length: MemoryLayout<Float>.size, index: 0)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
    }

    /// Exactly (0, 0, 0, 0), and depth at far: nothing of the world, the real room in full.
    static func clear(color: MTLTexture, depth: MTLTexture, rateMap: MTLRasterizationRateMap?, arrayLength: Int, to commandBuffer: MTLCommandBuffer) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 0  // reversed z: 0 is far
        pass.depthAttachment.storeAction = .store
        pass.rasterizationRateMap = rateMap
        pass.renderTargetArrayLength = arrayLength
        commandBuffer.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
    }
}

/// A value that goes stale: what a safety path sets each tick and the render thread reads. Stale or never set, it reads 0, so a hung or finished source shows the room, not the world.
public final class FreshOpacity: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Float = 0
    private var stamp: Double = -.infinity
    private let maxAge: Double
    private let clock: @Sendable () -> Double

    public init(maxAge: Double = 0.25, clock: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }) {
        self.maxAge = maxAge
        self.clock = clock
    }

    public func set(_ opacity: Float) {
        let now = clock()
        lock.lock()
        value = opacity
        stamp = now
        lock.unlock()
    }

    public func current() -> Float {
        let now = clock()
        lock.lock()
        defer { lock.unlock() }
        guard now - stamp <= maxAge, value.isFinite else { return 0 }
        return max(0, min(1, value))
    }
}
