import ARKit
import Foundation
import QuartzCore
import simd

/// Head and hands from ARKit, for the simulation thread to read at its own pace. Same joints and order as AVP Capture's Tracker, which has run on this headset.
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

    private let lock = NSLock()
    private var hands: [(pose: HandPose?, tracked: Bool, at: Double)] = [(nil, false, 0), (nil, false, 0)]
    private var lastHead: [Double]?
    private var world: WorldTrackingProvider?
    private var note_ = "Starting tracking…"
    private(set) var handHz = 0.0

    var note: String {
        lock.lock(); defer { lock.unlock() }
        return note_
    }

    private func setNote(_ s: String) {
        lock.lock(); note_ = s; lock.unlock()
    }

    /// Runs until cancelled. A new session and providers each time, because a stopped provider can't run again.
    func run() async {
        lock.lock(); lastHead = nil; hands = [(nil, false, 0), (nil, false, 0)]; lock.unlock()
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
        var providers: [any DataProvider] = [worldProvider]
        if auth[.handTracking] == .allowed { providers.append(handProvider) } else { setNote("Hand tracking permission denied: the arms won't follow") }
        do {
            try await session.run(providers)
        } catch {
            setNote("ARKit failed to start: \(error)")
            return
        }
        lock.lock(); world = worldProvider; lock.unlock()
        if auth[.handTracking] == .allowed { setNote("Tracking") }
        await withTaskCancellationHandler {
            if auth[.handTracking] == .allowed {
                await handLoop(handProvider)
            } else {
                while !Task.isCancelled { try? await Task.sleep(for: .milliseconds(200)) }
            }
        } onCancel: {
            session.stop()
        }
        lock.lock(); world = nil; lock.unlock()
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
    func headNow() -> [Double]? {
        lock.lock()
        let provider = world
        let held = lastHead
        lock.unlock()
        guard let provider, provider.state == .running, let device = provider.queryDeviceAnchor(atTimestamp: CACurrentMediaTime()), device.isTracked else { return held }
        let m = device.originFromAnchorTransform
        let q = simd_quatf(m)
        let head = [Double(m.columns.3.x), Double(m.columns.3.y), Double(m.columns.3.z), Double(q.imag.x), Double(q.imag.y), Double(q.imag.z), Double(q.real)]
        lock.lock(); lastHead = head; lock.unlock()
        return head
    }
}
