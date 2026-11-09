import Foundation
import Metal
import MetalSplatter
import simd
import SplatIO

/// One frame's eye: what the headset's Compositor Services hands over, or the Mac check's stand-in.
public struct WorldEye {
    public var viewport: MTLViewport
    public var projection: simd_float4x4
    /// From MuJoCo's world to this eye.
    public var viewFromWorld: simd_float4x4
    public var screenSize: SIMD2<Int>

    public init(viewport: MTLViewport, projection: simd_float4x4, viewFromWorld: simd_float4x4, screenSize: SIMD2<Int>) {
        self.viewport = viewport
        self.projection = projection
        self.viewFromWorld = viewFromWorld
        self.screenSize = screenSize
    }
}

/// Draws a splat world with the robot in it, the same on the headset and the Mac. Splats are in MuJoCo's world, as FORMAT.md says.
public final class WorldRenderer: @unchecked Sendable {
    public let device: MTLDevice
    private let splats: SplatRenderer
    private var robot: RobotPass?
    /// Time of the last finished sort, seconds, and how many have finished.
    public private(set) var lastSortSeconds: TimeInterval = 0
    public private(set) var sortCount = 0

    public init(device: MTLDevice, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, viewCount: Int, framesInFlight: Int,
                highQualityDepth: Bool = true) throws {
        self.device = device
        splats = try SplatRenderer(device: device, colorFormat: colorFormat, depthFormat: depthFormat, sampleCount: 1, maxViewCount: viewCount,
                                   maxSimultaneousRenders: framesInFlight, highQualityDepth: highQualityDepth)
        splats.onSortComplete = { [weak self] seconds in
            self?.lastSortSeconds = seconds
            self?.sortCount += 1
        }
    }

    public var isReady: Bool { splats.isReadyToRender }
    public var splatCount: Int { splats.splatCount }

    /// .spz, .ply or .splat.
    public func loadSplat(_ url: URL) async throws {
        let points = try await AutodetectSceneReader(url).readAll()
        await splats.addChunk(try SplatChunk(device: device, from: points))
    }

    public func loadRobot(assets: URL, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, viewCount: Int) throws {
        robot = try RobotPass(device: device, assets: assets, colorFormat: colorFormat, depthFormat: depthFormat, viewCount: viewCount)
    }

    /// False when nothing was drawn (no sort ready yet): drop the frame rather than show it.
    @discardableResult
    public func render(eyes: [WorldEye], poses: [Float], color: MTLTexture, depth: MTLTexture, rateMap: MTLRasterizationRateMap?, arrayLength: Int,
                       sortTimeout: TimeInterval = 0.1, to commandBuffer: MTLCommandBuffer) throws -> Bool {
        let ports = eyes.map {
            SplatRenderer.ViewportDescriptor(viewport: $0.viewport, projectionMatrix: $0.projection, viewMatrix: $0.viewFromWorld, screenSize: $0.screenSize)
        }
        guard try splats.render(viewports: ports, colorTexture: color, colorStoreAction: .store, depthTexture: depth, rasterizationRateMap: rateMap,
                                renderTargetArrayLength: arrayLength, sortTimeout: sortTimeout, to: commandBuffer) else { return false }
        robot?.encode(poses: poses, viewports: eyes.map(\.viewport), viewProjections: eyes.map { $0.projection * $0.viewFromWorld }, color: color, depth: depth,
                      rateMap: rateMap, arrayLength: arrayLength, to: commandBuffer)
        return true
    }
}
