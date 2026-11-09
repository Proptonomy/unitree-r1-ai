import RealityKit
import SwiftUI

@main
struct AVPCaptureApp: App {
    @State private var model = AppModel()

    var body: some SwiftUI.Scene {
        WindowGroup {
            ContentView().environment(model)
        }
        .defaultSize(width: 560, height: 640)

        // Mixed, so the room stays visible: a person has to see the pillowcase. ARKit hand tracking only runs in an open space.
        ImmersiveSpace(id: "capture") {
            CaptureSpace().environment(model)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

/// What's drawn in the room: the joints as ARKit reports them (see at a glance what it has lost), the simulated robot, and a small
/// status panel that stays in view, because the window doesn't while your hands are busy. NOT YET RUN ON A HEADSET.
@MainActor
final class SpaceDrawing {
    let root = Entity()
    private var joints: [[ModelEntity]] = []
    private var robotDots: [ModelEntity] = []
    private var robotSticks: [ModelEntity] = []
    private let trackedLook = UnlitMaterial(color: .green)
    private let lostLook = UnlitMaterial(color: .red)
    private let robotLook = UnlitMaterial(color: UIColor(white: 0.85, alpha: 0.8))
    private let drivenLook = UnlitMaterial(color: .systemBlue)
    private let dot = MeshResource.generateSphere(radius: 0.006)
    private let robotDot = MeshResource.generateSphere(radius: 0.022)
    private let stick = MeshResource.generateCylinder(height: 1, radius: 0.012)

    init() {
        for _ in 0..<2 {
            var hand = [ModelEntity]()
            for _ in 0..<jointCount {
                let e = ModelEntity(mesh: dot, materials: [trackedLook])
                e.isEnabled = false
                root.addChild(e)
                hand.append(e)
            }
            joints.append(hand)
        }
    }

    func attachPanel(_ panel: Entity) {
        let head = AnchorEntity(.head)
        panel.position = [0.16, 0.13, -0.7]
        head.addChild(panel)
        root.addChild(head)
    }

    /// Runs while the space is open: 30 Hz is plenty for a picture, the data doesn't go through here.
    func run(_ model: AppModel) async {
        while !Task.isCancelled {
            update(model)
            try? await Task.sleep(for: .milliseconds(33))
        }
    }

    private func update(_ model: AppModel) {
        let now = CACurrentMediaTimeSeconds()
        for side in 0..<2 {
            let hand = model.live.handSnapshot(side: side)
            let fresh = model.showHands && now - hand.at < 0.25 && hand.points.count == jointCount
            for (i, e) in joints[side].enumerated() {
                e.isEnabled = fresh
                guard fresh else { continue }
                e.position = hand.points[i]
                let look = hand.tracked && hand.mask & (1 << UInt32(i)) != 0 ? trackedLook : lostLook
                e.model?.materials = [look]
            }
        }
        let (picture, at) = model.live.robotSnapshot()
        drawRobot(picture, visible: model.showRobot && now - at < 1.0)
    }

    private func drawRobot(_ picture: RobotPicture, visible: Bool) {
        let n = visible ? picture.points.count : 0
        while robotDots.count < n {
            let d = ModelEntity(mesh: robotDot, materials: [robotLook])
            let s = ModelEntity(mesh: stick, materials: [robotLook])
            root.addChild(d)
            root.addChild(s)
            robotDots.append(d)
            robotSticks.append(s)
        }
        let look = picture.active ? drivenLook : robotLook
        for i in robotDots.indices {
            let on = i < n
            robotDots[i].isEnabled = on
            robotSticks[i].isEnabled = false
            guard on else { continue }
            let p = picture.points[i]
            robotDots[i].position = p
            robotDots[i].model?.materials = [look]
            let parent = picture.parents[i]
            guard parent >= 0 else { continue }
            let (mid, rotation, length) = stickPose(from: picture.points[parent], to: p)
            guard length > 0.001 else { continue }
            robotSticks[i].isEnabled = true
            robotSticks[i].position = mid
            robotSticks[i].orientation = rotation
            robotSticks[i].scale = [1, length, 1]
            robotSticks[i].model?.materials = [look]
        }
    }
}

struct CaptureSpace: View {
    @Environment(AppModel.self) private var model
    @State private var drawing = SpaceDrawing()

    var body: some View {
        RealityView { content, attachments in
            content.add(drawing.root)
            if let panel = attachments.entity(for: "panel") { drawing.attachPanel(panel) }
        } attachments: {
            Attachment(id: "panel") { SpacePanel().environment(model) }
        }
        .upperLimbVisibility(.visible)
        .task { await drawing.run(model) }
        .onAppear { model.trackingStarted() }
        .onDisappear { model.trackingEnded() }
    }
}

/// Stays in view: is it recording, and is it seeing the hands.
struct SpacePanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            if model.recording, let since = model.recordingSince {
                HStack(spacing: 6) {
                    Circle().fill(.red).frame(width: 10, height: 10)
                    Text(since, style: .timer).monospacedDigit()
                }
                .bold()
            }
            Text("L \(percent(model.leftSeen)) · R \(percent(model.rightSeen))").monospacedDigit()
            if model.teleop { Text("DRIVING").foregroundStyle(.blue).bold() }
            if !model.macConnected { Text("No Mac").foregroundStyle(.orange) }
        }
        .font(.caption)
        .padding(8)
        .glassBackgroundEffect()
    }

    private func percent(_ v: Double) -> String { "\(Int((v * 100).rounded()))%" }
}

struct ContentView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 12) {
            Text("AVP Capture").font(.largeTitle.bold())
            HStack {
                Circle().fill(model.macConnected ? .green : .orange).frame(width: 12, height: 12)
                Text(model.macConnected ? "Mac: \(model.macName)" : "Looking for the Mac (avp/mac/receiver.py)…")
            }
            HStack {
                TextField("Mac address, empty = find by Bonjour", text: $m.host)
                    .textFieldStyle(.roundedBorder)
                Button("Use") { model.applyHost() }
            }
            Text("Hands \(Int(model.handHz)) Hz · head \(Int(model.headHz)) Hz").monospacedDigit()
            Text("Last 5 s: left seen \(Int(model.leftSeen * 100))%, hidden up to \(model.leftHidden, specifier: "%.1f") s · right \(Int(model.rightSeen * 100))%, \(model.rightHidden, specifier: "%.1f") s")
                .font(.footnote).monospacedDigit()
            Text(model.cameraSummary).font(.footnote).foregroundStyle(.secondary)
            Text(model.note).font(.footnote)
            Picker("Task", selection: $m.task) {
                ForEach(AppModel.tasks, id: \.self) { Text($0) }
            }
            .disabled(model.recording)
            HStack(spacing: 12) {
                Button(model.spaceOpen ? "Close capture space" : "Open capture space") {
                    Task {
                        if model.spaceOpen {
                            await dismissSpace()
                        } else {
                            _ = await openSpace(id: "capture")
                        }
                    }
                }
                Button(model.recording ? "Stop" : "Record") {
                    if model.recording { model.stopRecording() } else { model.startRecording() }
                }
                .tint(model.recording ? .red : .accentColor)
                .disabled(!model.spaceOpen && !model.recording)     // never trapped in a take: Stop always works
            }
            if model.recording {
                Text("Recording \(model.take)").foregroundStyle(.red).bold()
            } else if model.awaitingVerdict {
                HStack(spacing: 12) {
                    Text("That take?")
                    Button("Good") { model.verdict("good") }
                    Button("Bad") { model.verdict("bad") }
                }
            } else {
                Text("\(model.takesOnHeadset) takes on the headset").font(.footnote).foregroundStyle(.secondary)
            }
            Toggle("Show tracked joints", isOn: $m.showHands)
            Toggle("Show the robot from the Mac", isOn: $m.showRobot)
            Toggle("Drive the robot", isOn: Binding(get: { model.teleop }, set: { model.setTeleop($0) }))
                .disabled(!model.spaceOpen || !model.macConnected)
        }
        .padding(30)
    }
}
