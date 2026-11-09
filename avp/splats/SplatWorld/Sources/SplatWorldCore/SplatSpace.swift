#if os(visionOS)

import ARKit
import CompositorServices
import Metal
import simd
import SwiftUI

/// The immersive content of a splat world: a CompositorLayer, since RealityKit can't draw a sorted splat with its own shaders. In a host app's own ImmersiveSpace:
///
///     ImmersiveSpace(id: "splat") {
///         SplatSpace(splat: url, robot: SplatSpace.Robot(folder: folder, bodyIndex: names),
///                    placement: { currentHeadsetFromWorld() }, poses: { loop.latestPoses() }, opacity: { guardOpacity.current() }, report: { stats in ... }).content
///     }
///     .immersionStyle(selection: .constant(.mixed), in: .mixed)
///
/// All closures are called on the render thread, every frame, and must not block. Use FreshOpacity for opacity: a source that stops setting it reads 0.
/// At opacity 0 or below, or anything not finite, nothing of the world is drawn: the frame is exactly (0, 0, 0, 0) and the real room shows in full. The same goes for a splat still loading,
/// no sort ready, or an error. The renderer runs on the Mac; this file has only been compiled, not run on a headset.
public struct SplatSpace {
    public struct Stats: Sendable {
        public var framesDrawn = 0, framesRoomOnly = 0
        public var lastSortSeconds: TimeInterval = 0
        public var splats = 0
        public var failure: String?
        /// The splat and robot are loaded and the renderer is ready. False with no failure: still loading.
        public var loaded = false
        /// Frames with no head pose: a world can't be drawn without one.
        public var framesNoHead = 0
        public var lastOpacity: Float = 0

        public init() {}
    }

    public struct Robot: Sendable {
        /// The folder with render.bin and render.json.
        public var folder: URL
        /// Body name to its index in this world's poses.
        public var bodyIndex: [String: Int]

        public init(folder: URL, bodyIndex: [String: Int]) {
            self.folder = folder
            self.bodyIndex = bodyIndex
        }
    }

    let splat: URL
    let robot: Robot?
    let placement: @Sendable () -> simd_float4x4
    let poses: @Sendable () -> [Float]
    let opacity: @Sendable () -> Float
    let report: @Sendable (Stats) -> Void

    public init(splat: URL, robot: Robot?, placement: @escaping @Sendable () -> simd_float4x4, poses: @escaping @Sendable () -> [Float], opacity: @escaping @Sendable () -> Float,
                report: @escaping @Sendable (Stats) -> Void = { _ in }) {
        self.splat = splat
        self.robot = robot
        self.placement = placement
        self.poses = poses
        self.opacity = opacity
        self.report = report
    }

    public var content: some ImmersiveSpaceContent {
        CompositorLayer(configuration: SplatLayerConfiguration()) { layer in
            SplatLoop.start(layer: layer, space: self)
        }
    }

    /// Builds the space when its layer starts. SwiftUI may evaluate a scene's content before the app has decided what to show, and a space built then keeps what it held.
    public static func content(making make: @escaping @Sendable () -> SplatSpace) -> some ImmersiveSpaceContent {
        CompositorLayer(configuration: SplatLayerConfiguration()) { layer in
            SplatLoop.start(layer: layer, space: make())
        }
    }
}

struct SplatLayerConfiguration: CompositorLayerConfiguration {
    func makeConfiguration(capabilities: LayerRenderer.Capabilities, configuration: inout LayerRenderer.Configuration) {
        configuration.depthFormat = .depth32Float
        configuration.colorFormat = .bgra8Unorm_srgb
        configuration.isFoveationEnabled = capabilities.supportsFoveation
        let options: LayerRenderer.Capabilities.SupportedLayoutsOptions = capabilities.supportsFoveation ? [.foveationEnabled] : []
        configuration.layout = capabilities.supportedLayouts(options: options).contains(.layered) ? .layered : .dedicated
    }
}

final class SplatLoop: @unchecked Sendable {
    static let framesInFlight = 3

    private let layer: LayerRenderer
    private let space: SplatSpace
    private let queue: MTLCommandQueue
    private let session = ARKitSession()
    private let tracking = WorldTrackingProvider()
    private let inFlight = DispatchSemaphore(value: SplatLoop.framesInFlight)
    private let world = LoadedWorld()
    private var stats = SplatSpace.Stats()
    private var frameCount = 0

    private final class LoadedWorld: @unchecked Sendable {
        private let lock = NSLock()
        private var renderer: WorldRenderer?
        private var error: String?
        func set(_ r: WorldRenderer) { lock.lock(); renderer = r; lock.unlock() }
        func fail(_ e: String) { lock.lock(); error = e; lock.unlock() }
        var value: (WorldRenderer?, String?) { lock.lock(); defer { lock.unlock() }; return (renderer, error) }
    }

    private init(layer: LayerRenderer, space: SplatSpace) {
        self.layer = layer
        self.space = space
        self.queue = layer.device.makeCommandQueue()!
    }

    static func start(layer: LayerRenderer, space: SplatSpace) {
        let loop = SplatLoop(layer: layer, space: space)
        // The render loop runs at once, showing the room, while the world loads behind it: Compositor Services must get frames from the start.
        Task.detached { await loop.load() }
        let thread = Thread { loop.run() }
        thread.name = "splat render"
        thread.qualityOfService = .userInteractive
        thread.start()
    }

    private func load() async {
        // Not waited for: if this session never gets going beside the app's own, the world should still load, and framesNoHead says what's wrong.
        Task.detached { [session, tracking, world] in
            do {
                try await session.run([tracking])
            } catch {
                world.fail("the splat space's world tracking didn't start: \(error)")
            }
        }
        do {
            let configuration = layer.configuration
            let renderer = try WorldRenderer(device: layer.device, colorFormat: configuration.colorFormat, depthFormat: configuration.depthFormat,
                                             viewCount: layer.properties.viewCount, framesInFlight: Self.framesInFlight)
            try await renderer.loadSplat(space.splat)
            if let robot = space.robot {
                try renderer.loadRobot(folder: robot.folder, bodyIndex: { robot.bodyIndex[$0] }, colorFormat: configuration.colorFormat, depthFormat: configuration.depthFormat,
                                       viewCount: layer.properties.viewCount)
            }
            world.set(renderer)
        } catch {
            world.fail(String(describing: error))
        }
    }

    private func run() {
        while true {
            let keepGoing: Bool = autoreleasepool {
                switch layer.state {
                case .invalidated: return false
                case .paused:
                    layer.waitUntilRunning()
                    return true
                default:
                    frame()
                    return true
                }
            }
            if !keepGoing {
                // Let the frames in flight finish: a semaphore freed below its starting value traps, which would take the app down as the space closes.
                for _ in 0..<Self.framesInFlight { inFlight.wait() }
                for _ in 0..<Self.framesInFlight { inFlight.signal() }
                return
            }
        }
    }

    private func frame() {
        guard let frame = layer.queryNextFrame() else { return }
        frame.startUpdate()
        frame.endUpdate()
        guard let timing = frame.predictTiming() else { return }
        LayerRenderer.Clock().wait(until: timing.optimalInputTime)
        let drawables = frame.queryDrawables()
        guard let first = drawables.first else { return }

        inFlight.wait()
        frame.startSubmission()
        let seconds = LayerRenderer.Clock.Instant.epoch.duration(to: first.frameTiming.presentationTime).timeInterval
        let anchor = tracking.state == .running ? tracking.queryDeviceAnchor(atTimestamp: seconds) : nil
        let (renderer, failure) = world.value
        let bodies = space.poses()
        let opacity = space.opacity()
        let placement = space.placement()
        for (index, drawable) in drawables.enumerated() {
            let buffer = queue.makeCommandBuffer()!
            drawable.deviceAnchor = anchor
            if index == drawables.count - 1 {
                let semaphore = inFlight
                buffer.addCompletedHandler { _ in semaphore.signal() }
            }
            let arrayLength = layer.configuration.layout == .layered ? drawable.views.count : 1
            var drawn = false
            if let renderer, let head = anchor?.originFromAnchorTransform {
                let eyes = drawable.views.enumerated().map { i, view in
                    WorldEye(viewport: view.textureMap.viewport, projection: drawable.computeProjection(viewIndex: i),
                             viewFromWorld: (head * view.transform).inverse * placement,
                             screenSize: SIMD2(Int(view.textureMap.viewport.width), Int(view.textureMap.viewport.height)))
                }
                // No wait for a sort: a frame with last frame's order beats a late frame.
                drawn = renderer.render(eyes: eyes, poses: bodies, opacity: opacity, color: drawable.colorTextures[0], depth: drawable.depthTextures[0],
                                        rateMap: drawable.rasterizationRateMaps.first, arrayLength: arrayLength, sortTimeout: 0, to: buffer)
            } else {
                // No head pose, or nothing loaded: nothing of the world, the real room in full.
                FadePass.clear(color: drawable.colorTextures[0], depth: drawable.depthTextures[0], rateMap: drawable.rasterizationRateMaps.first, arrayLength: arrayLength, to: buffer)
            }
            if drawn { stats.framesDrawn += 1 } else { stats.framesRoomOnly += 1 }
            drawable.encodePresent(commandBuffer: buffer)
            buffer.commit()
        }
        frame.endSubmission()
        frameCount += 1
        if anchor == nil { stats.framesNoHead += 1 }
        // Often, and at once on a failure: nothing on the screen says why a world isn't there, so this is the only way to know.
        if frameCount % 90 == 0 || (failure != nil && stats.failure == nil) {
            stats.lastSortSeconds = renderer?.lastSortSeconds ?? 0
            stats.splats = renderer?.splatCount ?? 0
            stats.failure = failure
            stats.loaded = renderer != nil
            stats.lastOpacity = opacity
            space.report(stats)
        }
    }
}

private extension LayerRenderer.Clock.Instant.Duration {
    var timeInterval: TimeInterval { TimeInterval(components.seconds) + TimeInterval(components.attoseconds) / 1e18 }
}

#endif
