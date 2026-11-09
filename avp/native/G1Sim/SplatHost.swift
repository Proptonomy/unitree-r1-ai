import Foundation
import simd
import SplatWorldCore

/// What a splat world's render thread reads each frame. The main thread writes it, from RoomSession's frame, and that's the only place the safety's answer comes from.
/// If that frame stops, FreshOpacity goes to 0 by itself and the room shows.
final class SplatHost: @unchecked Sendable {
    static let shared = SplatHost()

    let fresh = FreshOpacity()
    private let lock = NSLock()
    private var currentPoses: [Float] = []
    private var currentPlacement = matrix_identity_float4x4
    private var lastDrawn = 0.0
    private var splat: URL?
    private var robot: SplatSpace.Robot?

    func prepare(splat: URL, robot: SplatSpace.Robot) {
        lock.lock(); defer { lock.unlock() }
        self.splat = splat
        self.robot = robot
        lastDrawn = 0
        currentPoses = []
        fresh.set(0)
    }

    func set(poses: [Float], placement: simd_float4x4) {
        lock.lock(); defer { lock.unlock() }
        currentPoses = poses
        currentPlacement = placement
    }

    /// Seconds since the render thread last asked, nil if it hasn't yet: how the app knows the system closed the space, which a CompositorLayer doesn't report.
    func sinceDrawn(now: Double) -> Double? {
        lock.lock(); defer { lock.unlock() }
        return lastDrawn == 0 ? nil : now - lastDrawn
    }

    var space: SplatSpace {
        lock.lock(); defer { lock.unlock() }
        let fresh = self.fresh
        return SplatSpace(splat: splat ?? URL(fileURLWithPath: "/nonexistent"), robot: robot,
                          placement: { [self] in lock.lock(); defer { lock.unlock() }; return currentPlacement },
                          poses: { [self] in
                              let now = ProcessInfo.processInfo.systemUptime
                              lock.lock(); defer { lock.unlock() }
                              lastDrawn = now
                              return currentPoses
                          },
                          opacity: { fresh.current() })
    }
}
