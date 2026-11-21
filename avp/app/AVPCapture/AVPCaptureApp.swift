import RealityKit
import SwiftUI

@main
struct AVPCaptureApp: App {
    @State private var model = AppModel()

    var body: some SwiftUI.Scene {
        WindowGroup(id: "menu") {
            ContentView().environment(model)
        }
        .defaultSize(width: 620, height: 740)

        // Mixed, so the room stays visible: a person has to see the pillowcase and real surroundings.
        ImmersiveSpace(id: "capture") {
            CaptureSpace().environment(model)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

/// Draws ARKit's 27 hand joints + skeleton bones in the room, an optional 3D robot twin (`Kind.robot`),
/// and places the floating control & robot FPV panels in front of the wearer.
@MainActor
final class SpaceDrawing {
    let root = Entity()
    private var joints: [[ModelEntity]] = []
    private var bones: [[ModelEntity]] = []
    private var robotNodes: [ModelEntity] = []
    private var robotLinks: [ModelEntity] = []
    private let edges: [(Int, Int)] = [
        (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(8,9),
        (0,10),(10,11),(11,12),(12,13),(13,14),(0,15),(15,16),(16,17),(17,18),(18,19),
        (0,20),(20,21),(21,22),(22,23),(23,24),(5,10),(10,15),(15,20),(0,25),(25,26),
    ]
    private let trackedLook = UnlitMaterial(color: .green)
    private let lostLook = UnlitMaterial(color: .red)
    private let robotActiveLook = UnlitMaterial(color: .cyan)
    private let robotIdleLook = UnlitMaterial(color: .orange)
    private let dot = MeshResource.generateSphere(radius: 0.006)
    private let robotDot = MeshResource.generateSphere(radius: 0.014)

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
            let links = edges.map { _ in ModelEntity(mesh: .generateBox(size: [0.0035, 1, 0.0035]), materials: [trackedLook]) }
            for link in links { link.isEnabled = false; root.addChild(link) }
            bones.append(links)
        }
        for _ in 0..<96 {
            let n = ModelEntity(mesh: robotDot, materials: [robotIdleLook])
            n.isEnabled = false
            root.addChild(n)
            robotNodes.append(n)
            let l = ModelEntity(mesh: .generateCylinder(height: 1.0, radius: 0.008), materials: [robotIdleLook])
            l.isEnabled = false
            root.addChild(l)
            robotLinks.append(l)
        }
    }

    func attachPanels(control: Entity?, robotCam: Entity?) {
        let anchor = AnchorEntity(.head, trackingMode: .once)
        if let control {
            control.position = [0.52, -0.34, -0.68]
            control.orientation = simd_quatf(angle: -0.58, axis: [0, 1, 0]) * simd_quatf(angle: -0.32, axis: [1, 0, 0])
            anchor.addChild(control)
        }
        if let robotCam {
            robotCam.position = [-0.42, 0.06, -0.88]
            robotCam.orientation = simd_quatf(angle: 0.40, axis: [0, 1, 0])
            anchor.addChild(robotCam)
        }
        root.addChild(anchor)
    }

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
            for (i, edge) in edges.enumerated() {
                let e = bones[side][i]
                let mask = (UInt32(1) << UInt32(edge.0)) | (UInt32(1) << UInt32(edge.1))
                e.isEnabled = fresh && hand.tracked && hand.mask & mask == mask
                guard e.isEnabled else { continue }
                let a = hand.points[edge.0], b = hand.points[edge.1]
                let distance = simd_distance(a, b)
                guard distance.isFinite, distance > 0.0001 else { e.isEnabled = false; continue }
                e.position = (a + b) / 2
                e.scale = [1, distance, 1]
                e.orientation = simd_quatf(from: [0, 1, 0], to: simd_normalize(b - a))
            }
            for (i, e) in joints[side].enumerated() {
                e.isEnabled = fresh
                guard fresh else { continue }
                e.position = hand.points[i]
                let look = hand.tracked && hand.mask & (1 << UInt32(i)) != 0 ? trackedLook : lostLook
                e.model?.materials = [look]
            }
        }

        let (pic, picAt) = model.live.robotSnapshot()
        let showTwin = model.showSimTwin && now - picAt < 0.6 && !pic.points.isEmpty
        let mat = pic.active ? robotActiveLook : robotIdleLook
        let nCount = min(pic.points.count, robotNodes.count)
        for i in 0..<robotNodes.count {
            let node = robotNodes[i]
            let link = robotLinks[i]
            guard showTwin, i < nCount else {
                node.isEnabled = false
                link.isEnabled = false
                continue
            }
            node.isEnabled = true
            node.position = pic.points[i]
            node.model?.materials = [mat]
            let parent = pic.parents[i]
            if parent >= 0, parent < nCount {
                let pose = stickPose(from: pic.points[parent], to: pic.points[i])
                if pose.length > 0.001, pose.length.isFinite {
                    link.isEnabled = true
                    link.position = pose.mid
                    link.orientation = pose.rotation
                    link.scale = [1, pose.length, 1]
                    link.model?.materials = [mat]
                } else {
                    link.isEnabled = false
                }
            } else {
                link.isEnabled = false
            }
        }
    }
}

struct CaptureSpace: View {
    @Environment(\.dismissWindow) private var dismissWindow
    @Environment(\.openWindow) private var openWindow
    @Environment(AppModel.self) private var model
    @State private var drawing = SpaceDrawing()

    var body: some View {
        RealityView { content, attachments in
            content.add(drawing.root)
            drawing.attachPanels(control: attachments.entity(for: "panel"),
                                 robotCam: attachments.entity(for: "robotCam"))
        } attachments: {
            Attachment(id: "panel") { SpacePanel().environment(model) }
            Attachment(id: "robotCam") { RobotCameraAttachment().environment(model) }
        }
        .upperLimbVisibility(.visible)
        .task { await drawing.run(model) }
        .onAppear { dismissWindow(id: "menu"); model.trackingStarted() }
        .onDisappear { openWindow(id: "menu"); model.trackingEnded() }
    }
}

struct RobotCameraAttachment: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if model.showRobotCamera && (model.robotFeed.available || model.teleopArmed) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text(model.robotFeed.backend == "webrtc" ? "REAL R1" : (model.robotFeed.backend.isEmpty ? "ROBOT FPV" : "SIM ROBOT"))
                        .font(.caption2.bold())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(model.robotFeed.backend == "webrtc" ? Color.red.opacity(0.85) : Color.blue.opacity(0.8))
                        .clipShape(Capsule())
                    if !model.robotFeed.mode.isEmpty {
                        Text(model.robotFeed.mode).font(.caption.monospaced())
                    }
                    if let bat = model.robotFeed.battery {
                        Text("\(bat)%").font(.caption.monospacedDigit())
                    }
                    if let tilt = model.robotFeed.tiltDeg {
                        Text(String(format: "%.1f°", tilt)).font(.caption.monospacedDigit())
                    }
                    Spacer(minLength: 8)
                    Text(String(format: "%.0f fps", model.robotFeed.fps))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                if let uiImage = model.robotFeed.frame {
                    Image(uiImage: uiImage)
                        .resizable()
                        .scaledToFit()
                        .frame(width: 420, height: 236)
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                } else {
                    ZStack {
                        RoundedRectangle(cornerRadius: 10)
                            .fill(Color.black.opacity(0.45))
                            .frame(width: 420, height: 236)
                        Text(model.robotFeed.available ? "Connecting to robot camera…" : "Run avp/mac/r1_teleop.py --live for robot camera")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(10)
            .frame(width: 440)
            .glassBackgroundEffect()
        }
    }
}

/// Floating workspace HUD: scene/demo capture + full remote robot control + instant STOP.
struct SpacePanel: View {
    @Environment(\.dismissImmersiveSpace) private var dismissSpace
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                if model.recording, let since = model.recordingSince {
                    Circle().fill(.red).frame(width: 10, height: 10)
                    Text(since, style: .timer).monospacedDigit().bold()
                } else {
                    Circle().fill(model.macConnected ? .green : .orange).frame(width: 9, height: 9)
                    Text(model.macConnected ? "Mac linked" : "Standalone").font(.caption.bold())
                }
                Spacer(minLength: 6)
                Text("L \(percent(model.leftSeen)) · R \(percent(model.rightSeen))").monospacedDigit()
            }

            if model.sceneStats.faces > 0 {
                Text("Mesh: \(model.sceneStats.faces / 1000)k tris · \(model.sceneStats.classes.prefix(4).joined(separator: ", "))")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 6) {
                Button(model.recording ? "Stop Rec" : "Record") {
                    if model.recording { model.stopRecording() } else { model.startRecording() }
                }
                .tint(model.recording ? .red : .accentColor)
                Button("Save Scan") { model.saveRoomScan() }
                    .disabled(model.sceneStats.faces == 0)
                Button("Exit") { Task { await dismissSpace() } }
            }

            if model.awaitingVerdict {
                HStack(spacing: 6) {
                    Text("Take:").font(.caption2)
                    Button("Good") { model.verdict("good") }.tint(.green)
                    Button("Bad") { model.verdict("bad") }.tint(.orange)
                }
            }

            Divider()

            HStack(spacing: 8) {
                Button(model.teleopArmed ? "ARMED (Disarm)" : "Drive Robot") {
                    model.setTeleopArmed(!model.teleopArmed)
                }
                .tint(model.teleopArmed ? .green : .secondary)
                .disabled(!model.macConnected && !model.teleopArmed)

                Button("STOP") {
                    model.triggerEmergencyStop()
                }
                .tint(.red)
                .bold()
            }

            if model.teleopArmed {
                HStack(spacing: 4) {
                    Text("Walk:").font(.caption2)
                    ForEach([("off", "Hold"), ("pad", "Pad"), ("steps", "Steps")], id: \.0) { id, label in
                        Button(label) { model.setWalkMode(id) }
                            .tint(model.walkMode == id ? .blue : .secondary)
                    }
                }
                if model.walkMode == "pad" {
                    VStack(spacing: 4) {
                        HStack(spacing: 4) {
                            Button("↶") { model.pulseWalk(vx: 0.0, vy: 0.0, wz: 0.55) }
                            Button("↑") { model.pulseWalk(vx: 0.30, vy: 0.0, wz: 0.0) }
                            Button("↷") { model.pulseWalk(vx: 0.0, vy: 0.0, wz: -0.55) }
                        }
                        HStack(spacing: 4) {
                            Button("←") { model.pulseWalk(vx: 0.0, vy: 0.20, wz: 0.0) }
                            Button("■") { model.stopWalkPad() }.tint(.orange)
                            Button("→") { model.pulseWalk(vx: 0.0, vy: -0.20, wz: 0.0) }
                        }
                        HStack(spacing: 4) {
                            Button("↓") { model.pulseWalk(vx: -0.25, vy: 0.0, wz: 0.0) }
                        }
                    }
                } else if model.walkMode == "steps" {
                    Text("Step-follow active: step in room to walk, crouch stays still.")
                        .font(.caption2)
                        .foregroundStyle(.cyan)
                }
            }
        }
        .font(.caption)
        .padding(12)
        .frame(width: 310)
        .glassBackgroundEffect()
    }

    private func percent(_ v: Double) -> String { "\(Int((v * 100).rounded()))%" }
}

struct ContentView: View {
    @State private var changingSpace = false
    @State private var spaceError: String?
    @Environment(AppModel.self) private var model
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("AVP Capture & Teleop").font(.largeTitle.bold())
                    Spacer()
                    Button("STOP ROBOT") { model.triggerEmergencyStop() }
                        .tint(.red)
                        .bold()
                }
                #if targetEnvironment(simulator)
                Label("Simulator preview: hand and room samples are synthetic, never mixed into real datasets.", systemImage: "info.circle")
                    .font(.callout).foregroundStyle(.orange)
                #endif
                if let spaceError { Text(spaceError).foregroundStyle(.red) }
                HStack {
                    Circle().fill(model.macConnected ? .green : .orange).frame(width: 12, height: 12)
                    Text(model.macConnected ? "Mac: \(model.macName)" : "Looking for the Mac (avp/mac/receiver.py or r1_teleop.py --live)…")
                }
                HStack {
                    TextField("Mac address, empty = find by Bonjour", text: $m.host)
                        .textFieldStyle(.roundedBorder)
                    Button("Use") { model.applyHost() }
                }
                Text("Hands \(Int(model.handHz)) Hz · head \(Int(model.headHz)) Hz · room mesh \(model.sceneStats.faces) tris (\(model.sceneStats.anchors) anchors)")
                    .monospacedDigit()
                if !model.sceneStats.classes.isEmpty {
                    Text("Detected surfaces: \(model.sceneStats.classes.joined(separator: ", "))")
                        .font(.footnote).foregroundStyle(.cyan)
                }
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
                        guard !changingSpace else { return }
                        changingSpace = true
                        spaceError = nil
                        Task {
                            defer { changingSpace = false }
                            if model.spaceOpen {
                                await dismissSpace()
                            } else {
                                switch await openSpace(id: "capture") {
                                case .opened, .userCancelled: break
                                case .error: spaceError = "Capture could not open. Close another immersive app and try again."
                                @unknown default: spaceError = "Capture could not open. Please try again."
                                }
                            }
                        }
                    }
                    .disabled(changingSpace)
                    Button(model.recording ? "Stop recording" : "Record demo") {
                        if model.recording { model.stopRecording() } else { model.startRecording() }
                    }
                    .tint(model.recording ? .red : .accentColor)
                    .disabled(!model.spaceOpen && !model.recording)
                    Button("Save room scan") { model.saveRoomScan() }
                        .disabled(model.sceneStats.faces == 0)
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
                    Text("\(model.takesOnHeadset) takes / scans on the headset").font(.footnote).foregroundStyle(.secondary)
                }
                Divider()
                Toggle("Save 3D room mesh (scene.ply + floor/bed labels) with takes", isOn: $m.recordSceneMesh)
                Toggle("Show live robot camera panel in space", isOn: $m.showRobotCamera)
                Toggle("Show tracked hand skeleton", isOn: $m.showHands)
                Toggle("Show 3D simulated robot twin (g1_live.py --live)", isOn: $m.showSimTwin)
            }
            .padding(30)
        }
    }
}
