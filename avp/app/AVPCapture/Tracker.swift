import ARKit
import Foundation
import ImageIO
import QuartzCore
import simd

/// Head and hands. Reads `anchorUpdates`, the tracked values as ARKit saw them, not the predicted `handAnchors(at:)`:
/// this is the dataset, and a prediction is not what the hand did.
final class Tracker: @unchecked Sendable {
    /// ARKit's order, the same as VisionProTeleop's, so its tools can read our joints. forearmArm gives the forearm's direction.
    static let joints: [HandSkeleton.JointName] = [
        .wrist,
        .thumbKnuckle, .thumbIntermediateBase, .thumbIntermediateTip, .thumbTip,
        .indexFingerMetacarpal, .indexFingerKnuckle, .indexFingerIntermediateBase, .indexFingerIntermediateTip, .indexFingerTip,
        .middleFingerMetacarpal, .middleFingerKnuckle, .middleFingerIntermediateBase, .middleFingerIntermediateTip, .middleFingerTip,
        .ringFingerMetacarpal, .ringFingerKnuckle, .ringFingerIntermediateBase, .ringFingerIntermediateTip, .ringFingerTip,
        .littleFingerMetacarpal, .littleFingerKnuckle, .littleFingerIntermediateBase, .littleFingerIntermediateTip, .littleFingerTip,
        .forearmWrist, .forearmArm,
    ]

    private var seq: UInt32 = 0
    private let seqLock = NSLock()

    /// Receives every packet, on ARKit's tasks.
    var emit: (@Sendable (Data) -> Void)?
    var counted: (@Sendable (Kind) -> Void)?
    var note: (@Sendable (String) -> Void)?
    /// What the capture space draws and the status reports.
    let live = LiveView()
    /// Reconstructed 3D room mesh in the exact ARKit world coordinate frame of the hands and head.
    let scene = SceneStore()

    static var handTrackingAvailable: Bool { HandTrackingProvider.isSupported }

    private func nextSeq() -> UInt32 {
        seqLock.lock(); defer { seqLock.unlock() }
        seq &+= 1
        return seq
    }

    /// marker_N.png in the bundle, 8 cm wide when printed (avp/app/make_markers.py).
    private static func referenceImages() -> [ReferenceImage] {
        (0..<4).compactMap { i -> ReferenceImage? in
            guard let url = Bundle.main.url(forResource: "marker_\(i)", withExtension: "png"),
                  let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
            var ref = ReferenceImage(cgimage: image, physicalSize: CGSize(width: 0.08, height: 0.08))
            ref.name = "\(i)"
            return ref
        }
    }

    /// One open capture space. New session and providers each time, because a stopped data provider can't run again. Returns when
    /// its task is cancelled (the space closed). Permission denied, or a failed start, returns at once: the next open tries again.
    func run() async {
        scene.reset()
        guard HandTrackingProvider.isSupported else {
            note?("No hand tracking here (simulator). Streaming SYNTHETIC hands, labelled as such in every packet.")
            scene.populateSyntheticRoom()
            await runSynthetic()
            return
        }
        let session = ARKitSession()
        let hands = HandTrackingProvider()
        let world = WorldTrackingProvider()
        let auth = await session.requestAuthorization(for: [.handTracking, .worldSensing])
        if auth[.handTracking] != .allowed {
            note?("Hand tracking permission denied. Settings → Privacy & Security → Hand Structure & Movements. Then close and open the capture space.")
            return
        }
        var providers: [any DataProvider] = [hands, world]
        var markers: ImageTrackingProvider?
        var sceneProvider: SceneReconstructionProvider?
        // Markers and 3D room mesh are extra: without surroundings permission the hands and head still record.
        if auth[.worldSensing] == .allowed {
            if ImageTrackingProvider.isSupported {
                let images = Self.referenceImages()
                if !images.isEmpty {
                    let p = ImageTrackingProvider(referenceImages: images)
                    markers = p
                    providers.append(p)
                }
            }
            if SceneReconstructionProvider.isSupported {
                let sp = SceneReconstructionProvider(modes: [.classification])
                sceneProvider = sp
                providers.append(sp)
            }
        }
        do {
            try await session.run(providers)
        } catch {
            note?("ARKit failed to start: \(error)")
            return
        }
        note?("Tracking")
        await withTaskCancellationHandler {
            await withTaskGroup(of: Void.self) { group in
                group.addTask { await self.handLoop(hands) }
                group.addTask { await self.headLoop(world) }
                group.addTask { await self.eventLoop(session) }
                if let markers { group.addTask { await self.markerLoop(markers) } }
                if let sceneProvider { group.addTask { await self.sceneLoop(sceneProvider) } }
            }
        } onCancel: {
            session.stop()      // ends the anchor and event sequences, so the loops above can return
        }
    }

    /// Permission taken away, a provider stopped or paused: say it where the person can see it.
    private func eventLoop(_ session: ARKitSession) async {
        for await event in session.events {
            if Task.isCancelled { return }
            switch event {
            case .authorizationChanged(let type, let status):
                note?("Permission \(type): \(status)")
            case .dataProviderStateChanged(_, let state, let error):
                if let error { note?("Tracking \(state): \(error)") } else if state != .running { note?("Tracking \(state)") }
            default: break
            }
        }
    }

    private func handLoop(_ hands: HandTrackingProvider) async {
        for await update in hands.anchorUpdates {
            let anchor = update.anchor
            var pose = [Float]()
            pose.reserveCapacity(jointCount * 7)
            var points = [SIMD3<Float>]()
            points.reserveCapacity(jointCount)
            var mask: UInt32 = 0
            if let skeleton = anchor.handSkeleton {
                for (i, name) in Self.joints.enumerated() {
                    let joint = skeleton.joint(name)
                    if joint.isTracked { mask |= 1 << UInt32(i) }
                    let m = anchor.originFromAnchorTransform * joint.anchorFromJointTransform
                    pose += pose7(m)
                    points.append(SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z))
                }
            } else {
                pose = [Float](repeating: 0, count: jointCount * 7)
            }
            var payload = Data()
            withUnsafeBytes(of: mask.littleEndian) { payload.append(contentsOf: $0) }
            payload.append(floatData(pose))
            let side: UInt8 = anchor.chirality == .left ? 0 : 1
            let tracked = anchor.isTracked && anchor.handSkeleton != nil
            emit?(encode(Header(kind: .hand, source: .arkit, side: side, tracked: tracked ? 1 : 0, seq: nextSeq(), t: update.timestamp), payload: payload))
            live.hand(side: Int(side), points: points, mask: mask, tracked: tracked, t: update.timestamp, now: CACurrentMediaTime())
            counted?(.hand)
        }
    }

    private func markerLoop(_ markers: ImageTrackingProvider) async {
        for await update in markers.anchorUpdates {
            let a = update.anchor
            guard let n = UInt8(a.referenceImage.name ?? "") else { continue }
            emit?(encode(Header(kind: .marker, source: .arkit, side: n, tracked: a.isTracked ? 1 : 0, seq: nextSeq(), t: update.timestamp),
                         payload: floatData(pose7(a.originFromAnchorTransform))))
        }
    }

    private func sceneLoop(_ provider: SceneReconstructionProvider) async {
        for await update in provider.anchorUpdates {
            if Task.isCancelled { return }
            scene.apply(update)
        }
    }

    private func headLoop(_ world: WorldTrackingProvider) async {
        while !Task.isCancelled {
            let t = CACurrentMediaTime()
            if world.state == .running, let device = world.queryDeviceAnchor(atTimestamp: t) {
                emit?(encode(Header(kind: .head, source: .arkit, tracked: device.isTracked ? 1 : 0, seq: nextSeq(), t: t),
                             payload: floatData(pose7(device.originFromAnchorTransform))))
                counted?(.head)
            }
            try? await Task.sleep(for: .milliseconds(11))
        }
    }

    /// For the simulator and tests of the path to the Mac. Never a person: `source` is synthetic in every packet. Hands
    /// drawing slow circles in front of a standing person, in ARKit's frame (y up, -z forward).
    private func runSynthetic() async {
        let start = CACurrentMediaTime()
        // wrist-relative joint offsets of an open hand, from the wrist along the hand (x) and across it (y)
        let fingers: [(Float, Float)] = [(0.03, 0.04), (0.055, 0.06), (0.07, 0.07), (0.09, 0.08)]
        while !Task.isCancelled {
            let t = CACurrentMediaTime()
            let a = Float(t - start)
            for side: UInt8 in [0, 1] {
                let s: Float = side == 0 ? -1 : 1
                let wrist = SIMD3<Float>(s * 0.25 + 0.08 * cos(a), 1.15 + 0.08 * sin(a), -0.4)
                var pose = [Float]()
                let q: [Float] = [0, 0, 0, 1]
                func add(_ p: SIMD3<Float>) { pose += [p.x, p.y, p.z] + q }
                add(wrist)
                for (i, f) in fingers.enumerated() {                                    // thumb
                    add(wrist + SIMD3(s * (0.03 + f.1 * 0.5), 0, -f.0 * 0.7 - Float(i) * 0.002))
                }
                for finger in 0..<4 {                                                   // index, middle, ring, little
                    let across = s * (0.03 - Float(finger) * 0.02)
                    add(wrist + SIMD3(across * 0.8, 0, -0.03))
                    for f in [0.09, 0.125, 0.15, 0.17] as [Float] {
                        add(wrist + SIMD3(across, 0, -f))
                    }
                }
                add(wrist)                                                              // forearmWrist
                add(wrist + SIMD3(s * 0.03, -0.06, 0.09))                               // forearmArm
                var payload = Data()
                withUnsafeBytes(of: UInt32((1 << jointCount) - 1).littleEndian) { payload.append(contentsOf: $0) }
                payload.append(floatData(pose))
                emit?(encode(Header(kind: .hand, source: .synthetic, side: side, tracked: 1, seq: nextSeq(), t: t), payload: payload))
                live.hand(side: Int(side), points: stride(from: 0, to: pose.count, by: 7).map { SIMD3(pose[$0], pose[$0 + 1], pose[$0 + 2]) },
                          mask: UInt32((1 << jointCount) - 1), tracked: true, t: t, now: t)
                counted?(.hand)
            }
            emit?(encode(Header(kind: .head, source: .synthetic, tracked: 1, seq: nextSeq(), t: t),
                         payload: floatData([0, 1.6, 0, 0, 0, 0, 1])))
            counted?(.head)
            try? await Task.sleep(for: .milliseconds(11))
        }
    }
}
