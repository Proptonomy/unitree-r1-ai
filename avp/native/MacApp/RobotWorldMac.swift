import AppKit
import QuartzCore
import RealityKit
import SwiftUI

/// Robot World on a Mac: the headset app's worlds, robots, tasks, game, menu and panel, from the same Swift, in a window. The person is the keyboard and
/// mouse (MacPerson). No room safety and no crown: a Mac has no real room around the world. Simulation only: nothing here talks to a robot.
@main
struct RobotWorldMacApp: App {
    @State private var model = AppModel()
    @State private var door = RoomJump.shared

    init() { MacHome.ensure() }

    var body: some SwiftUI.Scene {
        Window("Robot World", id: "main") {
            RootView(door: door)
                .environment(model)
                .frame(minWidth: 900, minHeight: 620)
                .onAppear {
                    model.game.desktop = true       // the tutorial without Show My Room, in keyboard-and-mouse words
                    MacDriver.shared.start(model: model)
                }
        }
        .defaultSize(width: 1380, height: 860)
    }
}


/// One RealityView for the app's life, with the menu over it while no world is open: a second RealityView in the window never finished setting
/// up (its placeholder spinner stayed, the world black), so each world's session is attached to this one instead of getting its own.
struct RootView: View {
    @Environment(AppModel.self) private var model
    let door: RoomJump
    var body: some View {
        ZStack {
            HStack(spacing: 0) {
                WorldCanvas()
                if model.spaceOpen {
                    ScrollView {
                        SpacePanel().environment(model).padding(12)
                    }
                    .frame(width: 410)
                    .background(Color(nsColor: .windowBackgroundColor))
                }
            }
            if model.spaceOpen {
                SessionHost().id(door.generation)
            } else {
                MenuView()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color(nsColor: .windowBackgroundColor))
            }
        }
    }
}

/// What the panel and the menu ask of the open world, as the headset's RoomJump, plus opening and closing it (an immersive space there, this window here).
@MainActor @Observable
final class RoomJump {
    static let shared = RoomJump()
    @ObservationIgnored weak var session: MacSession?
    @ObservationIgnored weak var input: MacInput?
    /// A new one opens a new world screen, with a new simulation.
    private(set) var generation = 0

    func open(model: AppModel) {
        model.problem = nil
        generation += 1
        model.spaceOpen = true
    }
    func close(model: AppModel) { model.spaceOpen = false }
    func reopen(model: AppModel) { open(model: model) }
    func switchRobot(_ id: String, model: AppModel) { Task { await session?.switchRobot(to: id, model: model) } }
    func setHouse(_ on: Bool, model: AppModel) { session?.setHouse(on, model: model) }
    func recallPanel() {}      // the panel is always beside the world here
    func go(_ s: WorldInfo.Spawn, in world: WorldInfo) {
        session?.jump(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { world.floors[$0].z } ?? 0)
    }
}

/// The keys held and where the pointer is, for the display frame to turn into the person's movement.
@MainActor
final class MacInput {
    var keys = Set<UInt16>()
    var pointer: CGPoint?
    var size = CGSize(width: 1, height: 1)
    var pinch = false
    var lookDelta = CGSize.zero
    /// How far from the camera the hand was on a surface when the pinch began, so it carries at that depth.
    var surfaceDepth: Double?
    var surfaceOffset = V3.zero
    var monitors: [Any] = []

    static let w: UInt16 = 13, a: UInt16 = 0, s: UInt16 = 1, d: UInt16 = 2, c: UInt16 = 8, h: UInt16 = 4, x: UInt16 = 7, q: UInt16 = 12, e: UInt16 = 14
    static let left: UInt16 = 123, right: UInt16 = 124, down: UInt16 = 125, up: UInt16 = 126
    static let held: Set<UInt16> = [w, a, s, d, c, q, e, left, right, down, up]

    /// The pointer's ray in the camera's frame (x right, y up, -z ahead), for a vertical field of view of fovDeg.
    func ray(fovDeg: Float) -> V3? {
        guard let p = pointer, size.width > 1, size.height > 1 else { return nil }
        let t = tan(Double(fovDeg) * .pi / 360)
        let aspect = size.width / size.height
        let u = 2 * p.x / size.width - 1, v = 1 - 2 * p.y / size.height
        return V3(u * t * aspect, v * t, -1)
    }
}

/// The world's one RealityView, what's under the pointer, the keys, and each display frame's step: the open session's, if there is one.
@MainActor
final class MacCanvas {
    static let shared = MacCanvas()
    let container = Entity()
    let input = MacInput()
    private(set) var session: MacSession?
    private var lastStep = CACurrentMediaTime()
    private var monitorsInstalled = false

    func attach(_ s: MacSession) {
        session?.root.removeFromParent()
        session = s
        container.addChild(s.root)
        RoomJump.shared.session = s
        RoomJump.shared.input = input
        input.keys = []; input.pinch = false; input.pointer = nil; input.surfaceDepth = nil
    }

    func detach(_ s: MacSession) {
        guard session === s else { return }
        s.root.removeFromParent()
        session = nil
    }

    /// Each display frame: keys to steps and turns, the pointer to the hand, then the session's own frame.
    func step(model: AppModel) {
        let now = CACurrentMediaTime()
        let dt = min(now - lastStep, 0.1)
        lastStep = now
        guard let session else { return }
        let k = input.keys, p = session.person
        var forward = 0.0, right = 0.0, turn = 0.0, tilt = 0.0
        if k.contains(MacInput.w) { forward += 1 }
        if k.contains(MacInput.s) { forward -= 1 }
        if k.contains(MacInput.d) { right += 1 }
        if k.contains(MacInput.a) { right -= 1 }
        if k.contains(MacInput.left) || k.contains(MacInput.q) { turn += 1 }
        if k.contains(MacInput.right) || k.contains(MacInput.e) { turn -= 1 }
        if k.contains(MacInput.up) { tilt += 1 }
        if k.contains(MacInput.down) { tilt -= 1 }
        p.walk(forward: forward, right: right, dt: dt) { a, b in session.mayStep(from: a, to: b) }
        // holding something, the person turns no further ahead of the robot than it can follow, or the turn pulls the thing out of its grip
        let holding = model.stats.holding.contains { $0 != nil } || model.stats.grip.contains { $0 == "holding" || $0 == "slipping" }
        var yawStep = turn * 1.6 * dt - Double(input.lookDelta.width) * 0.004
        if holding && model.viewChoice == .inside { yawStep = session.turnAllowed(yawStep) }
        p.turn(yaw: yawStep, pitch: tilt * 1.0 * dt - Double(input.lookDelta.height) * 0.004)
        input.lookDelta = .zero
        p.crouch(k.contains(MacInput.c))
        if let ray = input.ray(fovDeg: session.camera.camera.fieldOfViewInDegrees) {
            // while pinching, the hand keeps its depth and its offset from the ray: it closes where it was, and carries what it holds rather than jumping
            // onto whatever is behind it (the palm-over spot isn't on the ray; dropping that offset moved the hand 5 to 8 cm as the pinch began)
            let dir = simd_normalize(p.orientation.act(simd_normalize(ray)))
            let surface = input.pinch ? nil : session.handOnSurface(ray: ray, model: model)
            if !input.pinch {
                input.surfaceDepth = surface?.along
                input.surfaceOffset = surface.map { $0.wrist - (p.cameraPosition + dir * $0.along) } ?? .zero
            }
            let carried = input.surfaceDepth.map { d in p.cameraPosition + dir * d + input.surfaceOffset }
            p.point(ray: ray, pinch: input.pinch, onSurface: surface?.wrist ?? carried)
        } else {
            p.publish()
        }
        session.frame(model: model)
    }

    /// A double click on the floor: go there, as pinching the floor does on the headset (or send the robot, in Tap to send).
    func goWherePointed(model: AppModel) {
        guard let session, let ray = input.ray(fovDeg: session.camera.camera.fieldOfViewInDegrees) else { return }
        session.tapped(ray: ray, model: model)
    }

    /// Once, for the app's life. Keys and the wheel only while a world is open; the menu's own keys stay the menu's.
    func installMonitors(model: AppModel) {
        guard !monitorsInstalled else { return }
        monitorsInstalled = true
        let input = self.input
        NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { e in
            MainActor.assumeIsolated {
                guard let session = MacCanvas.shared.session, model.spaceOpen else { return e }
                // keys belong to the world unless something in the panel is taking text
                if let r = e.window?.firstResponder, r is NSText { return e }
                if e.modifierFlags.contains(.command) { return e }
                let code = e.keyCode
                if e.type == .keyDown {
                    if MacInput.held.contains(code) { input.keys.insert(code); return nil }
                    if code == MacInput.h, !e.isARepeat { session.person.switchHand(); return nil }
                    if code == MacInput.x, !e.isARepeat { session.person.dropHands(); input.pointer = nil; return nil }
                } else {
                    if MacInput.held.contains(code) { input.keys.remove(code); return nil }
                    if code == MacInput.h || code == MacInput.x { return nil }
                }
                return e
            }
        }
        NSEvent.addLocalMonitorForEvents(matching: [.rightMouseDragged, .otherMouseDragged]) { e in
            MainActor.assumeIsolated {
                if model.spaceOpen { input.lookDelta.width += e.deltaX; input.lookDelta.height += e.deltaY }
            }
            return e
        }
        NSEvent.addLocalMonitorForEvents(matching: [.scrollWheel]) { e in
            MainActor.assumeIsolated {
                guard model.spaceOpen, let session = MacCanvas.shared.session, input.pointer != nil, let content = e.window?.contentView else { return e }
                // only over the world, not over the panel
                guard e.locationInWindow.x < content.bounds.width - 410 else { return e }
                let scale = e.hasPreciseScrollingDeltas ? 0.002 : 0.02
                session.person.scroll(Double(e.scrollingDeltaY) * scale, onSurface: input.surfaceDepth != nil)
                return nil
            }
        }
        // a window that loses focus mid-walk would otherwise walk on
        NotificationCenter.default.addObserver(forName: NSWindow.didResignKeyNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { input.keys = []; input.pinch = false }
        }
    }
}

/// The world's view: the RealityView, and over it the keys, the hand line and the loading card while a world is open.
struct WorldCanvas: View {
    @Environment(AppModel.self) private var model
    @State private var subscription: EventSubscription?
    @State private var showHelp = true

    var body: some View {
        let canvas = MacCanvas.shared, input = canvas.input
        ZStack(alignment: .topLeading) {
            RealityView { content in
                content.camera = .virtual
                content.add(canvas.container)
                subscription = content.subscribe(to: SceneEvents.Update.self) { _ in canvas.step(model: model) }
            }
            .background(Color.black)
            .onGeometryChange(for: CGSize.self) { $0.size } action: { input.size = $0 }
            .onContinuousHover(coordinateSpace: .local) { phase in
                switch phase {
                case .active(let p): input.pointer = p
                case .ended: break      // the hand stays where it was left
                }
            }
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { v in input.pointer = v.location; input.pinch = true }
                    .onEnded { v in input.pointer = v.location; input.pinch = false }
            )
            .simultaneousGesture(TapGesture(count: 2).onEnded { canvas.goWherePointed(model: model) })
            if model.spaceOpen {
                if showHelp { HelpCard(close: { showHelp = false }).padding(14) }
                else { Button("Keys") { showHelp = true }.padding(14) }
                VStack {
                    Spacer()
                    HandLine().padding(.bottom, 12)
                }
                .frame(maxWidth: .infinity)
                .allowsHitTesting(false)
                if model.loading {
                    VStack(spacing: 10) {
                        ProgressView()
                        Text("Building the world…").font(.title3.weight(.semibold))
                    }
                    .padding(24).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }
        .onAppear { canvas.installMonitors(model: model) }
    }
}

/// One open world: its session, from Go until the menu. A new Go makes a new one.
struct SessionHost: View {
    @Environment(AppModel.self) private var model
    @State private var session = MacSession()

    var body: some View {
        Color.clear
            .frame(width: 0, height: 0)
            .allowsHitTesting(false)
            .task {
                MacCanvas.shared.attach(session)
                do {
                    try await session.open(model: model)
                } catch {
                    model.problem = "This world didn't load: \(error.localizedDescription)"
                    model.loading = false
                }
            }
            .task {
                while !Task.isCancelled {
                    model.refreshStatus()
                    try? await Task.sleep(for: .milliseconds(250))
                }
            }
            .onDisappear {
                MacCanvas.shared.detach(session)
                session.close()
                model.endLoop()
            }
    }
}


/// The keys, on the world until closed.
struct HelpCard: View {
    let close: () -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text("You're the person here").font(.headline)
                Spacer()
                Button { close() } label: { Image(systemName: "xmark") }.buttonStyle(.borderless)
            }
            row("W A S D", "walk")
            row("Right-drag, or ← → ↑ ↓", "look around")
            row("Pointer", "your hand: the robot copies it")
            row("Click and hold", "pinch: pick something up")
            row("Scroll", "hand nearer or further")
            row("H", "use the other hand")
            row("C (hold)", "crouch, to reach low")
            row("X", "hands down")
            row("Double-click the floor", "go there")
        }
        .font(.callout)
        .padding(14)
        .frame(width: 330)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
    }
    private func row(_ key: String, _ what: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(key).font(.callout.weight(.semibold)).frame(width: 150, alignment: .leading)
            Text(what).foregroundStyle(.secondary)
        }
    }
}

/// Which hand the pointer is, how far out, pinching or not.
struct HandLine: View {
    @Environment(AppModel.self) private var model
    @State private var farSince: Double?

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.2)) { _ in
            if let session = MacCanvas.shared.session { line(session) }
        }
    }

    /// The robot's wrist more than 15 cm from where it's asked to be for over a second, the hand still: its arm can't get there.
    private func outOfReach(_ p: MacPerson) -> Bool {
        let s = model.stats, side = p.active
        let far = s.seen[side] && s.wristErrorCm[side] > 15
        let now = CACurrentMediaTime()
        if !far { if farSince != nil { DispatchQueue.main.async { farSince = nil } }; return false }
        if farSince == nil { DispatchQueue.main.async { farSince = now }; return false }
        return now - (farSince ?? now) > 1.0
    }

    private func line(_ session: MacSession) -> some View {
        Group {
            let p = session.person
            let hand = p.active == 1 ? "Right hand" : "Left hand"
            let now = CACurrentMediaTime()
            let side = p.active, st = model.stats
            let grip = st.grip.count > side ? st.grip[side] : "none"
            let held = st.holding.count > side ? st.holding[side].map { $0.replacingOccurrences(of: "_", with: " ") } : nil
            let where_ = session.pointing.map { "on the \($0)" } ?? String(format: "%.0f cm out", p.reach * 100)
            // what a pinch would do, from the simulation's own grip state (WorldHands.State)
            let what: String = switch grip {
            case "holding": "holding the \(held ?? "thing") · let go to put it down"
            case "slipping": "the \(held ?? "thing") is slipping: hold it closer and lower"
            case "lost": "it slipped out of the hand"
            case "grabbable": "\(where_) · " + (p.pinching ? "closing…" : "click and hold to pick it up")
            default: "\(where_) · " + (outOfReach(p) ? "out of its reach: step closer" : p.pinching ? "pinching" : "click and hold to pinch")
            }
            let text = now - session.blockedAt < 1.2 ? "Something's in the way" :
                p.wrist(p.active) == nil ? "Move the pointer over the world to raise your hand" : "\(hand) · \(what)"
            Text(text)
                .font(.callout.weight(.medium).monospacedDigit())
                .padding(.horizontal, 14).padding(.vertical, 7)
                .background(.regularMaterial, in: Capsule())
        }
    }
}
