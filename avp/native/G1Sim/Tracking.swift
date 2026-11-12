import ARKit
import Foundation
import QuartzCore
import simd

/// Head and hands from ARKit, for the simulation thread to read at its own pace, and what ARKit knows of the room. Same joints and order as AVP Capture's Tracker, which has run on this headset.
final class Tracking: @unchecked Sendable {
    static let joints: [HandSkeleton.JointName] = [
        .wrist,
        .thumbKnuckle, .thumbIntermediateBase, .thumbIntermediateTip, .thumbTip,
        .indexFingerMetacarpal, .indexFingerKnuckle, .indexFingerIntermediateBase, .indexFingerIntermediateTip, .indexFingerTip,
        .middleFingerMetacarpal, .middleFingerKnuckle, .middleFingerIntermediateBase, .middleFingerIntermediateTip, .middleFingerTip,
        .ringFingerMetacarpal, .ringFingerKnuckle, .ringFingerIntermediateBase, .ringFingerIntermediateTip, .ringFingerTip,
        .littleFingerMetacarpal, .littleFingerKnuckle, .littleFingerIntermediateBase, .littleFingerIntermediateTip, .littleFingerTip,
        .forearmWrist, .forearmArm,
    ]
    /// The real floor can't be further than this from where the space's origin says it is: anything else is a low table.
    static let floorLimit: Float = 0.3

    private let lock = NSLock()
    private var hands: [(pose: HandPose?, tracked: Bool, at: Double)] = [(nil, false, 0), (nil, false, 0)]
    private var lastHead: [Double]?
    private var world: WorldTrackingProvider?
    private var note_ = "Starting tracking…"
    private var floor_: Float?
    /// Each change in the room's mesh, on the main actor.
    var onMesh: (@MainActor (AnchorUpdate<MeshAnchor>) async -> Void)?

    var note: String {
        lock.lock(); defer { lock.unlock() }
        return note_
    }

    /// The height of the real floor, where ARKit has found one. nil until then, and the space's own y = 0 stands in.
    var floorY: Float? {
        lock.lock(); defer { lock.unlock() }
        return floor_
    }

    private func setNote(_ s: String) {
        lock.lock(); note_ = s; lock.unlock()
    }

    /// Runs until cancelled. A new session and providers each time, because a stopped provider can't run again.
    func run() async {
        lock.lock(); lastHead = nil; floor_ = nil; hands = [(nil, false, 0), (nil, false, 0)]; lock.unlock()
        guard HandTrackingProvider.isSupported, WorldTrackingProvider.isSupported else {
            setNote("No hand tracking here: this is a simulator")
            return
        }
        let session = ARKitSession()
        let handProvider = HandTrackingProvider()
        let worldProvider = WorldTrackingProvider()
        let auth = await session.requestAuthorization(for: [.handTracking, .worldSensing])
        if auth[.worldSensing] != .allowed {
            setNote("Surroundings permission denied: Settings > Privacy & Security. Without it the robot can't find you.")
            return
        }
        let handsAllowed = auth[.handTracking] == .allowed
        var providers: [any DataProvider] = [worldProvider]
        if handsAllowed { providers.append(handProvider) } else { setNote("Hand tracking permission denied: the arms won't follow") }
        // The room is extra: without it the robot still stands and walks, on the space's own floor and in front of everything.
        var mesh: SceneReconstructionProvider?
        if SceneReconstructionProvider.isSupported {
            let p = SceneReconstructionProvider()
            mesh = p
            providers.append(p)
        }
        var planes: PlaneDetectionProvider?
        if PlaneDetectionProvider.isSupported {
            let p = PlaneDetectionProvider(alignments: [.horizontal])
            planes = p
            providers.append(p)
        }
        do {
            try await session.run(providers)
        } catch {
            setNote("ARKit failed to start: \(error)")
            return
        }
        lock.lock(); world = worldProvider; lock.unlock()
        if handsAllowed { setNote("Tracking") }
        await withTaskCancellationHandler {
            await withTaskGroup(of: Void.self) { group in
                if handsAllowed { group.addTask { await self.handLoop(handProvider) } }
                if let mesh { group.addTask { await self.meshLoop(mesh) } }
                if let planes { group.addTask { await self.planeLoop(planes) } }
                group.addTask {
                    while !Task.isCancelled { try? await Task.sleep(for: .milliseconds(500)) }
                }
            }
        } onCancel: {
            session.stop()
        }
        lock.lock(); world = nil; lock.unlock()
    }

    private func meshLoop(_ provider: SceneReconstructionProvider) async {
        for await update in provider.anchorUpdates {
            if let onMesh { await onMesh(update) }
        }
    }

    private func planeLoop(_ provider: PlaneDetectionProvider) async {
        for await update in provider.anchorUpdates where update.anchor.classification == .floor && update.event != .removed {
            let y = update.anchor.originFromAnchorTransform.columns.3.y
            guard abs(y) < Self.floorLimit else { continue }
            lock.lock()
            // several pieces of floor: the one nearest the space's own floor is the one under the person
            if let known = floor_, abs(known) < abs(y), abs(known - y) > 0.05 {} else { floor_ = y }
            lock.unlock()
        }
    }

    private func handLoop(_ provider: HandTrackingProvider) async {
        for await update in provider.anchorUpdates {
            let anchor = update.anchor
            let side = anchor.chirality == .left ? 0 : 1
            var pose: HandPose?
            if let skeleton = anchor.handSkeleton {
                var joints = [Double](repeating: 0, count: J.count * 7)
                var mask: UInt32 = 0
                for (i, name) in Self.joints.enumerated() {
                    let joint = skeleton.joint(name)
                    if joint.isTracked { mask |= 1 << UInt32(i) }
                    let m = anchor.originFromAnchorTransform * joint.anchorFromJointTransform
                    let q = simd_quatf(m)
                    joints[7 * i] = Double(m.columns.3.x); joints[7 * i + 1] = Double(m.columns.3.y); joints[7 * i + 2] = Double(m.columns.3.z)
                    joints[7 * i + 3] = Double(q.imag.x); joints[7 * i + 4] = Double(q.imag.y); joints[7 * i + 5] = Double(q.imag.z); joints[7 * i + 6] = Double(q.real)
                }
                var p = HandPose(joints: joints)
                p.dropGuessedForearm(mask: mask)
                pose = p
            }
            let tracked = anchor.isTracked && pose != nil
            let now = CACurrentMediaTime()
            lock.lock()
            hands[side] = (pose, tracked, now)
            lock.unlock()
        }
    }

    /// As g1_live.Replay: a hand older than 0.2 s is not seen now, even if its last packet said tracked.
    func handsNow() -> [HandInput] {
        let now = CACurrentMediaTime()
        lock.lock(); defer { lock.unlock() }
        return hands.map { h in
            now - h.at < 0.2 ? HandInput(pose: h.pose, tracked: h.tracked) : HandInput(pose: nil, tracked: false)
        }
    }

    /// The head right now, or the last one known while tracking is lost.
    func headNow(requireTracked: Bool = false) -> [Double]? {
        lock.lock()
        let provider = world
        let held = lastHead
        lock.unlock()
        guard let provider, provider.state == .running, let device = provider.queryDeviceAnchor(atTimestamp: CACurrentMediaTime()), device.isTracked else { return requireTracked ? nil : held }
        let m = device.originFromAnchorTransform
        let q = simd_quatf(m)
        let head = [Double(m.columns.3.x), Double(m.columns.3.y), Double(m.columns.3.z), Double(q.imag.x), Double(q.imag.y), Double(q.imag.z), Double(q.real)]
        lock.lock(); lastHead = head; lock.unlock()
        return head
    }
}
