import QuartzCore
import RealityKit
import SwiftUI

/// The simulated G1 on the headset itself, no Mac and no network. Simulation only: nothing here talks to a robot.
@main
struct G1SimApp: App {
    @State private var model = AppModel()

    var body: some SwiftUI.Scene {
        WindowGroup {
            ContentView().environment(model)
        }
        .defaultSize(width: 520, height: 420)

        // Mixed: the person's real room is the scene, and there's no full immersion's fade after a metre and a half of walking.
        ImmersiveSpace(id: "room") {
            RoomSpace().environment(model)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

enum WalkChoice: String, CaseIterable, Identifiable {
    case follow = "Walk with me", stay = "Stay", send = "Tap to send"
    var id: String { rawValue }
    var mode: WalkMode {
        switch self {
        case .follow: return .follow
        case .stay: return .stay
        case .send: return .send
        }
    }
}

@MainActor @Observable
final class AppModel {
    var bench = "Timing the simulation…"
    var benchDone = false
    var spaceOpen = false
    var copyArms = true { didSet { send { [copyArms] in $0.copyArms = copyArms } } }
    var walk = WalkChoice.follow { didSet { send { [mode = walk.mode] in $0.mode = mode } } }
    var facing = false { didSet { send { [facing] in $0.facing = facing } } }
    var touch = true { didSet { send { [touch] in $0.touch = touch } } }
    var roomHidesIt = true
    var paused = false
    var panelOpen = true
    var showNumbers = false
    var status = ""
    var headline = ""
    var problem: String?
    var trackingNote = ""
    private var armsStopNoted = false

    let tracking = Tracking()
    private(set) var loop: SimLoop?
    private var timingLog: FileHandle?

    static var assets: URL? { Bundle.main.url(forResource: "G1Assets", withExtension: nil) }

    func send(_ change: (inout ControlState) -> Void) {
        loop?.controls.change(change)
    }

    func runBench() async {
        guard !benchDone else { return }
        guard let assets = Self.assets else {
            bench = "G1Assets is missing from the app"
            return
        }
        let result = await Task.detached(priority: .userInitiated) { () -> String in
            do {
                let report = try Bench.run(assets: assets)
                if let json = try? JSONEncoder().encode(report) {
                    try? json.write(to: Self.documents.appendingPathComponent("bench.json"))
                }
                return report.text
            } catch {
                return "Failed: \(error.localizedDescription)"
            }
        }.value
        bench = result
        benchDone = true
    }

    nonisolated private static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    /// The simulation for one open space. Its thread starts here; nothing heavy runs on the main thread.
    func makeLoop() throws -> SimLoop {
        guard let assets = Self.assets else { throw NSError(domain: "G1Sim", code: 1, userInfo: [NSLocalizedDescriptionKey: "G1Assets is missing"]) }
        let mirror = try Mirror(assets: assets)
        mirror.setFootFriction(1.2)
        let loop = SimLoop(mirror: mirror)
        let tracking = self.tracking
        loop.controls.change { [copyArms, mode = walk.mode, facing, touch] in
            $0.copyArms = copyArms; $0.mode = mode; $0.facing = facing; $0.touch = touch
        }
        loop.input = { TickInput(head: tracking.headNow(), hands: tracking.handsNow()) }
        loop.recordTo = Self.documents
        let url = Self.documents.appendingPathComponent("timing.jsonl")
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        let log = try? FileHandle(forWritingTo: url)
        _ = try? log?.seekToEnd()
        timingLog = log
        loop.onReport = { s in
            let row: [String: Any] = ["at": Date().timeIntervalSince1970, "sim_s": s.simTime, "realtime": s.realtime, "tick_ms": s.tickComputeMs, "tick_max_ms": s.tickComputeMaxMs,
                                      "prepare_ms": s.prepareMs, "substep_ms": s.substepMs, "late_ticks": s.lateTicks, "dropped_s": s.droppedSeconds, "stalls": s.stalls, "stalled_s": s.stalledSeconds, "arms_stopped": s.armsStopped, "falls": s.falls, "tilt_deg": s.tiltDeg,
                                      "seen": s.seen, "wrist_err_cm": s.wristErrorCm, "thermal": ProcessInfo.processInfo.thermalState.rawValue, "frame_hz": FrameRate.shared.hz,
                                      "walking": s.walking, "walk_speed": s.walkSpeed, "to_person_m": s.distanceToPerson, "push_n": s.pushN, "floor_y": tracking.floorY.map { Double($0) } ?? NSNull()]
            if let data = try? JSONSerialization.data(withJSONObject: row) {
                log?.write(data)
                log?.write(Data("\n".utf8))
            }
        }
        self.loop = loop
        paused = false
        return loop
    }

    func endLoop() {
        loop?.stop()
        loop = nil
        try? timingLog?.close()
        timingLog = nil
    }

    func refreshStatus() {
        trackingNote = tracking.note
        guard let loop else { status = ""; headline = ""; return }
        let s = loop.currentStats
        if s.armsStopped, copyArms, !armsStopNoted {     // the simulation switched it off: the toggle says so
            armsStopNoted = true
            copyArms = false
        }
        if !s.armsStopped { armsStopNoted = false }
        if paused {
            headline = "Paused"
        } else if s.fell {
            headline = s.armsStopped ? "It kept falling. Arm copying is off" : "It fell. Up again in a moment"
        } else if s.armsStopped && !copyArms {
            headline = "It kept falling, so I stopped copying your arms"
        } else if s.pushN > 1 {
            headline = "You're pushing it"
        } else if s.walking {
            headline = String(format: "Walking, %.1f m/s", s.walkSpeed)
        } else {
            headline = walk == .send ? "Standing. Look at the floor and pinch" : "Standing"
        }
        var text = String(format: "Real time %.2f · tick %.1f ms of 20 · %.0f fps", s.realtime, s.tickComputeMs, FrameRate.shared.hz)
        if s.lateTicks > 0 { text += " · late \(s.lateTicks)" }
        text += String(format: "\nL %@ %.1f cm · R %@ %.1f cm · tilt %.0f° · %.1f m away", s.seen[0] ? "seen" : "lost", s.wristErrorCm[0], s.seen[1] ? "seen" : "lost", s.wristErrorCm[1], s.tiltDeg, s.distanceToPerson)
        status = text
    }
}

/// Measured from the render callback, for the panel and the timing log.
final class FrameRate: @unchecked Sendable {
    static let shared = FrameRate()
    private let lock = NSLock()
    private var last = 0.0
    private var count = 0
    private var value = 0.0
    var hz: Double {
        lock.lock(); defer { lock.unlock() }
        return value
    }
    func frame() {
        let now = CACurrentMediaTime()
        lock.lock(); defer { lock.unlock() }
        count += 1
        if now - last >= 1 {
            value = Double(count) / (now - last)
            last = now
            count = 0
        }
    }
}

struct RoomSpace: View {
    @Environment(AppModel.self) private var model
    @State private var view = RobotView()
    @State private var frames = FrameHandler()
    @State private var room = RoomMesh()

    var body: some View {
        RealityView { content, attachments in
            content.add(view.root)
            content.add(room.root)
            content.add(frames.floor)
            content.add(frames.marker)
            let panelRoot = Entity()
            panelRoot.position = SIMD3(0.3, 1.1, -0.7)      // until the head is known; without surroundings permission it stays here
            content.add(panelRoot)
            if let panel = attachments.entity(for: "panel") { panelRoot.addChild(panel) }
            do {
                guard let assets = AppModel.assets else { throw NSError(domain: "G1Sim", code: 1, userInfo: [NSLocalizedDescriptionKey: "G1Assets is missing"]) }
                try await view.load(assets: assets)
                let loop = try model.makeLoop()
                loop.start()
                frames.start(view: view, loop: loop, tracking: model.tracking, follower: PanelFollower(panel: panelRoot))
                frames.subscription = content.subscribe(to: SceneEvents.Update.self) { [frames] _ in frames.frame() }
            } catch {
                model.problem = error.localizedDescription
            }
        } update: { _, _ in
            frames.floor.isEnabled = model.walk == .send
            room.root.isEnabled = model.roomHidesIt
        } attachments: {
            Attachment(id: "panel") { SpacePanel().environment(model) }
        }
        .gesture(
            SpatialTapGesture().targetedToAnyEntity().onEnded { tap in
                guard tap.entity === frames.floor else { return }
                let p = tap.convert(tap.location3D, from: .local, to: .scene)
                frames.showMarker(at: p)
                model.send { $0.sendTo = V3(Double(p.x), Double(p.y), Double(p.z)) }
            }
        )
        .upperLimbVisibility(.visible)
        .task {
            let room = self.room
            model.tracking.onMesh = { update in await room.apply(update) }
            await model.tracking.run()
        }
        .task {
            while !Task.isCancelled {
                model.refreshStatus()
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
        .onAppear { model.spaceOpen = true }
        .onDisappear {
            model.spaceOpen = false
            frames.stop()
            model.endLoop()
        }
    }
}

/// What runs on the main thread each display frame: copy the latest poses, place the robot when it needs placing, move the panel. Nothing that can stall.
@MainActor
final class FrameHandler {
    var subscription: EventSubscription?
    /// The real floor as something to look at and pinch, invisible, while Tap to send is on.
    let floor: Entity = {
        let e = Entity()
        e.components.set(CollisionComponent(shapes: [.generateBox(size: [40, 0.01, 40])]))
        e.components.set(InputTargetComponent(allowedInputTypes: .indirect))
        e.isEnabled = false
        return e
    }()
    /// A ring where it was sent.
    let marker: ModelEntity = {
        var material = UnlitMaterial(color: .init(red: 0.85, green: 0.47, blue: 0.29, alpha: 0.9))
        material.blending = .transparent(opacity: 0.9)
        let e = ModelEntity(mesh: .generateCylinder(height: 0.004, radius: 0.12), materials: [material])
        e.isEnabled = false
        return e
    }()
    private var markerUntil = 0.0
    private var view: RobotView?
    private var loop: SimLoop?
    private var tracking: Tracking?
    private var follower: PanelFollower?
    private var appliedVersion = -1
    private var appliedFloor: Float = 0

    func start(view: RobotView, loop: SimLoop, tracking: Tracking, follower: PanelFollower) {
        self.view = view
        self.loop = loop
        self.tracking = tracking
        self.follower = follower
        appliedVersion = -1
    }

    func stop() {
        subscription?.cancel()
        subscription = nil
        view = nil
        loop = nil
    }

    func showMarker(at p: SIMD3<Float>) {
        marker.position = SIMD3(p.x, p.y + 0.005, p.z)
        marker.isEnabled = true
        markerUntil = CACurrentMediaTime() + 5
    }

    func frame() {
        FrameRate.shared.frame()
        guard let view, let loop, let tracking else { return }
        view.update(from: loop)
        if marker.isEnabled, CACurrentMediaTime() > markerUntil { marker.isEnabled = false }
        let floorY = tracking.floorY ?? 0
        let (roomFrame, version) = loop.currentFrame
        if let roomFrame, version != appliedVersion || floorY != appliedFloor {
            appliedVersion = version
            appliedFloor = floorY
            view.apply(frame: roomFrame, floorY: floorY)
            floor.position = SIMD3(0, floorY, 0)
        }
        if let head = tracking.headNow() { follower?.update(head: head) }
    }
}

/// Keeps the panel in view while the person walks about. It floats in the room rather than hanging from the head, so it can be looked at and tapped.
@MainActor
final class PanelFollower {
    private let panel: Entity
    private var placed = false

    init(panel: Entity) { self.panel = panel }

    func update(head: [Double]) {
        let eye = SIMD3<Float>(Float(head[0]), Float(head[1]), Float(head[2]))
        let q = simd_quatf(ix: Float(head[3]), iy: Float(head[4]), iz: Float(head[5]), r: Float(head[6]))
        var forward = q.act(SIMD3<Float>(0, 0, -1))
        forward.y = 0
        let n = simd_length(forward)
        guard n > 0.01 else { return }
        forward /= n
        let right = simd_normalize(simd_cross(forward, SIMD3<Float>(0, 1, 0)))
        let want = eye + forward * 0.75 + right * 0.3 - SIMD3<Float>(0, 0.28, 0)
        if !placed {
            panel.position = want
            placed = true
        } else if simd_distance(want, panel.position) > 0.35 {       // only when it has fallen behind, or it swims with every turn of the head
            panel.position += (want - panel.position) * 0.03
        }
        panel.look(at: eye, from: panel.position, relativeTo: nil, forward: .positiveZ)
    }
}

struct SpacePanel: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text(model.headline.isEmpty ? "Starting…" : model.headline).font(.callout.weight(.semibold)).lineLimit(1)
                Spacer(minLength: 8)
                Button { withAnimation { m.panelOpen.toggle() } } label: {
                    Image(systemName: model.panelOpen ? "chevron.down" : "chevron.up")
                }
                .buttonBorderShape(.circle)
                .accessibilityLabel(model.panelOpen ? "Fold the panel" : "Open the panel")
            }
            if let problem = model.problem { Text(problem).font(.caption).foregroundStyle(.red) }
            if model.panelOpen {
                Picker("Walking", selection: $m.walk) {
                    ForEach(WalkChoice.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                Toggle("Copy my arms", isOn: $m.copyArms)
                Toggle("Face me, like a mirror", isOn: $m.facing)
                Toggle("I can push it", isOn: $m.touch)
                Toggle("The real room hides it", isOn: $m.roomHidesIt)
                HStack(spacing: 8) {
                    Button("Come here") { model.send { $0.comeHere = true } }
                        .disabled(model.walk == .follow)
                    Button("Wave") { model.send { $0.wave = true } }
                    Button("Shove") { model.send { $0.shove = true } }
                }
                HStack(spacing: 8) {
                    Button(model.paused ? "Resume" : "Pause") {
                        model.paused.toggle()
                        model.loop?.setPaused(model.paused)
                    }
                    Button("Reset") { model.loop?.requestReset() }
                    Button("Close", role: .destructive) { Task { await dismissSpace() } }
                }
                DisclosureGroup("Numbers", isExpanded: $m.showNumbers) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(model.status).monospacedDigit()
                        Text(model.trackingNote).foregroundStyle(.secondary)
                    }
                    .font(.caption)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .font(.caption)
            }
        }
        .font(.callout)
        .padding(18)
        .frame(width: 420, alignment: .leading)
        .glassBackgroundEffect()
    }
}

struct ContentView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("G1 Sim").font(.largeTitle.bold())
            Text("A simulated Unitree G1 in your room, running on this headset. No robot is involved.")
            Button(model.spaceOpen ? "Close the room" : "Stand it in the room") {
                Task {
                    if model.spaceOpen {
                        await dismissSpace()
                    } else if case .error = await openSpace(id: "room") {
                        model.problem = "The space didn't open. Is another app's space open?"
                    }
                }
            }
            .disabled(!model.benchDone)
            if let problem = model.problem { Text(problem).foregroundStyle(.red) }
            if model.spaceOpen {
                Text(model.status).font(.footnote).monospacedDigit()
                Text(model.trackingNote).font(.footnote).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            Text(model.bench).font(.caption).monospacedDigit().foregroundStyle(.secondary)
        }
        .padding(32)
        .task { await model.runBench() }
    }
}
