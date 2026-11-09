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
        .defaultSize(width: 620, height: 460)

        // Mixed: the person's real room is the scene, and there's no full immersion's fade after a metre and a half of walking.
        ImmersiveSpace(id: "room") {
            RoomSpace().environment(model)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

@MainActor @Observable
final class AppModel {
    var bench = "Timing the simulation…"
    var benchDone = false
    var spaceOpen = false
    var copyArms = false
    var paused = false
    var status = ""
    var problem: String?
    var trackingNote = ""

    let tracking = Tracking()
    private(set) var loop: SimLoop?
    private var timingLog: FileHandle?
    var frameHz = 0.0

    static var assets: URL? { Bundle.main.url(forResource: "G1Assets", withExtension: nil) }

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
        let loop = SimLoop(mirror: mirror)
        let tracking = self.tracking
        let arms = ArmsFlag.shared
        loop.input = {
            TickInput(head: arms.copying ? tracking.headNow() : nil, hands: arms.copying ? tracking.handsNow() : [], copyArms: arms.copying)
        }
        let url = Self.documents.appendingPathComponent("timing.jsonl")
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        let log = try? FileHandle(forWritingTo: url)
        _ = try? log?.seekToEnd()
        timingLog = log
        loop.onReport = { s in
            let row: [String: Any] = ["at": Date().timeIntervalSince1970, "sim_s": s.simTime, "realtime": s.realtime, "tick_ms": s.tickComputeMs, "tick_max_ms": s.tickComputeMaxMs,
                                      "prepare_ms": s.prepareMs, "substep_ms": s.substepMs, "late_ticks": s.lateTicks, "dropped_s": s.droppedSeconds, "falls": s.falls, "tilt_deg": s.tiltDeg,
                                      "seen": s.seen, "wrist_err_cm": s.wristErrorCm, "thermal": ProcessInfo.processInfo.thermalState.rawValue, "frame_hz": FrameRate.shared.hz]
            if let data = try? JSONSerialization.data(withJSONObject: row) {
                log?.write(data)
                log?.write(Data("\n".utf8))
            }
        }
        self.loop = loop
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
        guard let loop else { status = ""; return }
        let s = loop.currentStats
        var text = String(format: "Real time %.2f · tick %.2f ms (max %.1f) of 20 · %.0f fps", s.realtime, s.tickComputeMs, s.tickComputeMaxMs, FrameRate.shared.hz)
        if s.lateTicks > 0 { text += " · late \(s.lateTicks)" }
        if s.fell { text += " · FELL, up again in a moment" }
        if copyArms {
            text += String(format: "\nL %@ %.1f cm · R %@ %.1f cm · tilt %.0f°", s.seen[0] ? "seen" : "lost", s.wristErrorCm[0], s.seen[1] ? "seen" : "lost", s.wristErrorCm[1], s.tiltDeg)
        }
        status = text
    }
}

/// The switch the simulation thread reads each tick.
final class ArmsFlag: @unchecked Sendable {
    static let shared = ArmsFlag()
    private let lock = NSLock()
    private var value = false
    var copying: Bool {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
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

    var body: some View {
        RealityView { content, attachments in
            content.add(view.root)
            let panelRoot = Entity()
            content.add(panelRoot)
            panelRoot.position = SIMD3(0.3, 1.1, -0.7)      // until the head is known; without surroundings permission it stays here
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
        } attachments: {
            Attachment(id: "panel") { SpacePanel().environment(model) }
        }
        .upperLimbVisibility(.visible)
        .task { await model.tracking.run() }
        .task {
            while !Task.isCancelled {
                model.refreshStatus()
                try? await Task.sleep(for: .milliseconds(500))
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
    private var view: RobotView?
    private var loop: SimLoop?
    private var tracking: Tracking?
    private var follower: PanelFollower?
    private var placedResets = -1

    func start(view: RobotView, loop: SimLoop, tracking: Tracking, follower: PanelFollower) {
        self.view = view
        self.loop = loop
        self.tracking = tracking
        self.follower = follower
        placedResets = -1
    }

    func stop() {
        subscription?.cancel()
        subscription = nil
        view = nil
        loop = nil
    }

    func frame() {
        FrameRate.shared.frame()
        guard let view, let loop, let tracking else { return }
        view.update(from: loop)
        guard let head = tracking.headNow() else { return }
        if placedResets != loop.resets, view.hasPoses {
            placedResets = loop.resets
            view.place(head: head, pelvisBody: loop.mirror.robot.pelvis)
        }
        follower?.update(head: head)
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
        let want = eye + forward * 0.75 + right * 0.3 - SIMD3<Float>(0, 0.25, 0)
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
        VStack(alignment: .leading, spacing: 8) {
            Text(model.status.isEmpty ? "Starting…" : model.status).font(.caption).monospacedDigit()
            if let problem = model.problem { Text(problem).font(.caption).foregroundStyle(.red) }
            Text(model.trackingNote).font(.caption2).foregroundStyle(.secondary)
            HStack(spacing: 8) {
                Button(model.copyArms ? "Stop copying" : "Copy my arms") {
                    model.copyArms.toggle()
                    ArmsFlag.shared.copying = model.copyArms
                }
                Button(model.paused ? "Resume" : "Pause") {
                    model.paused.toggle()
                    model.loop?.setPaused(model.paused)
                }
                Button("Reset") { model.loop?.requestReset() }
                Button("Close") { Task { await dismissSpace() } }
            }
            .font(.caption)
        }
        .padding(14)
        .frame(width: 430, alignment: .leading)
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
            Text(model.bench).font(.footnote).monospacedDigit().foregroundStyle(.secondary)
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
        }
        .padding(32)
        .task { await model.runBench() }
    }
}
