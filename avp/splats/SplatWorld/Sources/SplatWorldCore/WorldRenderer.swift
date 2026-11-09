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
    private var fade: FadePass
    /// Time of the last finished sort, seconds, and how many have finished.
    public private(set) var lastSortSeconds: TimeInterval = 0
    public private(set) var sortCount = 0
    /// Why the world wasn't drawn, the last time it wasn't for a reason other than opacity: nothing on the screen says it. Read from the render thread.
    public private(set) var lastError: String?
    /// Frames the splat pass refused without an error: no sort ready yet, or the renderer busy.
    public private(set) var framesRefused = 0

    public init(device: MTLDevice, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, viewCount: Int, framesInFlight: Int,
                highQualityDepth: Bool = true) throws {
        self.device = device
        splats = try SplatRenderer(device: device, colorFormat: colorFormat, depthFormat: depthFormat, sampleCount: 1, maxViewCount: viewCount,
                                   maxSimultaneousRenders: framesInFlight, highQualityDepth: highQualityDepth)
        fade = try FadePass(device: device, colorFormat: colorFormat, depthFormat: depthFormat, viewCount: viewCount)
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

    /// robot: the folder with render.bin and render.json. bodyIndex: a body's index in this world's poses, by name.
    public func loadRobot(folder: URL, bodyIndex: (String) -> Int?, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, viewCount: Int) throws {
        robot = try RobotPass(device: device, robot: folder, bodyIndex: bodyIndex, colorFormat: colorFormat, depthFormat: depthFormat, viewCount: viewCount)
    }

    /// How much of the world may show: the safety's say, from RoomGuard. Anything but a finite value above 0 draws nothing: the frame is cleared to exactly (0, 0, 0, 0), so the real room
    /// shows in full. Nothing drawn for any other reason (no sort ready, an error) does the same: the failure is the room, not a stale picture and not a blank that hides it.
    /// Returns whether the world was drawn.
    @discardableResult
    public func render(eyes: [WorldEye], poses: [Float], opacity: Float = 1, color: MTLTexture, depth: MTLTexture, rateMap: MTLRasterizationRateMap?, arrayLength: Int,
                       sortTimeout: TimeInterval = 0.1, to commandBuffer: MTLCommandBuffer) -> Bool {
        var drawn = false
        if opacity.isFinite, opacity > 0 {
            do {
                drawn = try draw(eyes: eyes, poses: poses, color: color, depth: depth, rateMap: rateMap, arrayLength: arrayLength, sortTimeout: sortTimeout, to: commandBuffer)
                if !drawn { framesRefused += 1 }
            } catch {
                lastError = String(describing: error)
            }
        }
        if drawn {
            if opacity < 1 {
                fade.encode(opacity: opacity, viewports: eyes.map(\.viewport), color: color, depth: depth, rateMap: rateMap, arrayLength: arrayLength, to: commandBuffer)
            }
        } else {
            FadePass.clear(color: color, depth: depth, rateMap: rateMap, arrayLength: arrayLength, to: commandBuffer)
        }
        return drawn
    }

    private func draw(eyes: [WorldEye], poses: [Float], color: MTLTexture, depth: MTLTexture, rateMap: MTLRasterizationRateMap?, arrayLength: Int,
                      sortTimeout: TimeInterval, to commandBuffer: MTLCommandBuffer) throws -> Bool {
        let ports = eyes.map {
            SplatRenderer.ViewportDescriptor(viewport: $0.viewport, projectionMatrix: $0.projection, viewMatrix: $0.viewFromWorld, screenSize: $0.screenSize)
        }
        guard try splats.render(viewports: ports, colorTexture: color, colorStoreAction: .store, depthTexture: depth, rasterizationRateMap: rateMap,
                                renderTargetArrayLength: arrayLength, sortTimeout: sortTimeout, to: commandBuffer) else { return false }
        robot?.encode(poses: poses, viewports: eyes.map(\.viewport), viewProjections: eyes.map { $0.projection * $0.viewFromWorld },
                      eyes: eyes.map { let c = $0.viewFromWorld.inverse.columns.3; return SIMD3(c.x, c.y, c.z) }, color: color, depth: depth,
                      rateMap: rateMap, arrayLength: arrayLength, to: commandBuffer)
        return true
    }
}
