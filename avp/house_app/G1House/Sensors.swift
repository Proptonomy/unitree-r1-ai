import ARKit
import Foundation
import QuartzCore
import simd

/// The real room, read from ARKit, and the head. Written by ARKit's tasks, read each frame by SpaceController through `sample()`.
final class RoomSensors: @unchecked Sendable {
    struct Sample {
        var head: SIMD3<Float>?
        var forward: SIMD3<Float>?
        var tracked: Bool
        var running: Bool
        var denied: Bool
        var failed: Bool
        var failure: String?
        var grid: ObstacleGrid
        var floors: [FloorEstimate.Plane]
    }

    private let lock = NSLock()
    private var store = ObstacleStore()
    private var grid = ObstacleGrid()
    private var dirty = false
    private var floors: [UUID: FloorEstimate.Plane] = [:]
    private var denied = false
    private var failed = false
    private var failure: String?
    private var started = false
    /// For the log.
    private(set) var providerStates = ""
    private let world = WorldTrackingProvider()
    private let meshes = SceneReconstructionProvider()
    private let planes = PlaneDetectionProvider(alignments: [.horizontal, .vertical])

    private func sync<T>(_ body: () -> T) -> T {
        lock.lock(); defer { lock.unlock() }
        return body()
    }

    private func fail(_ why: String) {
        DiagLog.shared.say("sensors failed: \(why)")
        sync {
            failed = true
            failure = why
        }
    }

    /// For the frame loop. Everything not known comes back as not good: `SafetyController` then shows the room.
    func sample(now: Double) -> Sample {
        let (grid, floors, denied, failed, failure, started) = sync { (grid, Array(floors.values), denied, failed, failure, started) }
        // All three, not just the tracker: a provider that stopped can't warn of anything any more.
        providerStates = "world \(world.state) mesh \(meshes.state) planes \(planes.state)"
        let running = started && world.state == .running && meshes.state == .running && planes.state == .running
        var head: SIMD3<Float>?, forward: SIMD3<Float>?, tracked = false
        if world.state == .running, let device = world.queryDeviceAnchor(atTimestamp: now) {
            let m = device.originFromAnchorTransform
            head = SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z)
            forward = -SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z)
            tracked = device.isTracked && device.trackingState == .tracked
        }
        return Sample(head: head, forward: forward, tracked: tracked, running: running, denied: denied, failed: failed, failure: failure, grid: grid, floors: floors)
    }

    /// Until the space closes. Returns at once on permission denied or a failed start: the room stays in view, which is the point.
    func run() async {
        guard WorldTrackingProvider.isSupported, SceneReconstructionProvider.isSupported, PlaneDetectionProvider.isSupported else {
            fail("This device can't see its surroundings (a simulator?), so G1 House won't cover them.")
            return
        }
        let session = ARKitSession()
        let auth = await session.requestAuthorization(for: [.worldSensing])
        DiagLog.shared.say("worldSensing: \(String(describing: auth[.worldSensing]))")
        guard auth[.worldSensing] == .allowed else {
            sync { denied = true }
            return
        }
        do {
            try await session.run([world, meshes, planes])
        } catch {
            fail("ARKit failed to start: \(error)")
            return
        }
        sync { started = true }
        DiagLog.shared.say("ARKit session running")
        await withTaskCancellationHandler {
            await withTaskGroup(of: Void.self) { group in
                group.addTask { await self.meshLoop() }
                group.addTask { await self.planeLoop() }
                group.addTask { await self.eventLoop(session) }
                group.addTask { await self.publishLoop() }
            }
        } onCancel: {
            session.stop()
        }
    }

    private func eventLoop(_ session: ARKitSession) async {
        for await event in session.events {
            if Task.isCancelled { return }
            DiagLog.shared.say("ARKit event: \(event)")
            switch event {
            case .authorizationChanged(let type, let status):
                if type == .worldSensing && status != .allowed { sync { denied = true } }
            case .dataProviderStateChanged(_, let state, let error):
                if let error { fail("ARKit stopped: \(error)") } else if state == .stopped { fail("ARKit stopped.") }
            default:
                break
            }
        }
    }

    private func meshLoop() async {
        for await update in meshes.anchorUpdates {
            let a = update.anchor
            if update.event == .removed {
                sync { store.remove(a.id); dirty = true }
                continue
            }
            let hits = Rasterise.hits(vertices: Self.points(a.geometry.vertices), triangles: Self.indices(a.geometry.faces), transform: a.originFromAnchorTransform)
            sync { store.set(a.id, hits); dirty = true }
        }
    }

    private func planeLoop() async {
        for await update in planes.anchorUpdates {
            let a = update.anchor
            let key = a.id
            if update.event == .removed {
                sync { store.remove(key); floors[key] = nil; dirty = true }
                continue
            }
            let hits = Rasterise.hits(vertices: Self.points(a.geometry.meshVertices), triangles: Self.indices(a.geometry.meshFaces), transform: a.originFromAnchorTransform)
            let floor = a.classification == .floor
                ? FloorEstimate.Plane(y: a.originFromAnchorTransform.columns.3.y, area: a.geometry.extent.width * a.geometry.extent.height) : nil
            sync { store.set(key, hits); floors[key] = floor; dirty = true }
        }
    }

    /// A new grid at most 5 times a second: at the start ARKit sends anchors in a flood, and each grid is a megabyte. The frame loop keeps the last one until then.
    private func publishLoop() async {
        while !Task.isCancelled {
            let current: ObstacleStore? = sync {
                guard dirty else { return nil }
                dirty = false
                return store
            }
            if let current {
                let next = current.grid()
                sync { grid = next }
            }
            try? await Task.sleep(for: .milliseconds(200))
        }
    }

    private static func points(_ source: GeometrySource) -> [SIMD3<Float>] {
        let base = source.buffer.contents().advanced(by: source.offset)
        var out = [SIMD3<Float>](repeating: .zero, count: source.count)
        for i in 0..<source.count {
            let p = base.advanced(by: i * source.stride).assumingMemoryBound(to: Float.self)
            out[i] = SIMD3(p[0], p[1], p[2])
        }
        return out
    }

    private static func indices(_ element: GeometryElement) -> [UInt32] {
        let n = element.count * element.primitive.indexCount
        let base = element.buffer.contents()
        var out = [UInt32](repeating: 0, count: n)
        if element.bytesPerIndex == 2 {
            let p = base.assumingMemoryBound(to: UInt16.self)
            for i in 0..<n { out[i] = UInt32(p[i]) }
        } else {
            let p = base.assumingMemoryBound(to: UInt32.self)
            for i in 0..<n { out[i] = p[i] }
        }
        return out
    }
}
