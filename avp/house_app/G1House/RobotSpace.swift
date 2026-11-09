import QuartzCore
import RealityKit
import SwiftUI

@MainActor
@Observable
final class RobotModel {
    static let spaceID = "robot"
    var spaceOpen = false
    var view = RobotViewMode.inside
    var showRealHands = true
    var wantsRoom = false
    var watchRoom = false
    var armedWalk = false
    var status = "Starting…"
    var reason: RoomReason = .notStarted
    var note: String?
    var chores = ChoreState()
    var numbers = ""
    var problem: String?
    var places: [RobotPlace] = []
    var controller: RobotController?
}

struct RobotPlace: Identifiable, Hashable {
    var id: String
    var title: String
    var x, y, yaw: Double
}

/// One open space: each display frame, the simulation's latest onto the entities, and the same fade as the walkthrough over all of it.
@MainActor
final class RobotController {
    let sensors = RoomSensors(hands: true)
    let model: RobotModel
    private var scene: RobotScene?
    private(set) var loop: RobotLoop?
    private var panel: Entity?
    private var safety = SafetyController()
    private var fade = TeleportFade()
    private var pending: (() -> Void)?
    private var follow = LazyFollow()
    private var applied = -1
    private var appliedFloor: Float = 0
    private var everApplied = false
    private var separatedSince: Double?
    private var last = CACurrentMediaTime()
    private var lastPublish = 0.0
    private var lastLog = 0.0
    private var lastGrip = ""
    private var floorY: Float = 0
    private var floorKnown = false
    private var opacitySet: Float = -1
    private var loggedReport = 0
    private var waitingForArrival = true

    init(model: RobotModel) {
        self.model = model
        follow.drop = 0.3
        follow.distance = 0.6
    }

    func attach(scene: RobotScene, loop: RobotLoop, panel: Entity?) {
        self.scene = scene
        self.loop = loop
        self.panel = panel
        panel?.position = SIMD3(0, 1.2, -0.8)
        scene.world.components.set(OpacityComponent(opacity: 0))
        scene.built.targets.isEnabled = false
        loop.input = { [sensors] in RobotInput(head: sensors.headNow(), hands: sensors.handsNow()) }
        loop.onReport = { s in
            DiagLog.shared.say(String(format: "sim %.0f s: real time %.2f, tick %.1f ms (worst %.1f), late %d, falls %d, diverged %d, contacts %d, tilt %.0f, to person %.2f, separation %.2f, wrist err %.1f %.1f cm, seen %d %d, holding %@ %@, chores %d/4 sheet %.2f crumbs %d",
                                     s.simTime, s.realtime, s.tickMs, s.tickMaxMs, s.lateTicks, s.falls, s.diverged, s.contacts, s.tiltDeg, s.toPerson, s.separation, s.wristErrorCm[0], s.wristErrorCm[1],
                                     s.seen[0] ? 1 : 0, s.seen[1] ? 1 : 0, s.holding[0] ?? "-", s.holding[1] ?? "-", s.chores.doneCount, s.chores.sheetOff, s.chores.crumbsOff))
        }
        loop.start()
        DiagLog.shared.say("robot: \(scene.drawCalls) draw calls, \(scene.triangles) triangles")
    }

    func stop() {
        loop?.stop()
        loop = nil
        scene = nil
    }

    /// Each display frame.
    func frame() {
        let now = CACurrentMediaTime()
        let dt = Float(min(now - last, 0.1))
        last = now
        guard let scene, let loop else { return }
        scene.update(from: loop)
        let sample = sensors.sample(now: now)
        // Before it's placed: the best guess. After: the same floor, however low the head goes.
        floorY = floorKnown ? FloorEstimate.refined(current: floorY, planes: sample.floors) : FloorEstimate.floorY(planes: sample.floors, head: sample.head?.y)
        floorKnown = floorKnown || sample.head != nil
        let grid = sample.grid
        let low = BodyBand.low(floorY: floorY), high = BodyBand.high(head: sample.head?.y ?? floorY + 1.8)
        let input = SafetyInput(now: now, sensorsRunning: sample.running, permissionDenied: sample.denied, sensorsFailed: sample.failed, userWantsRoom: model.wantsRoom, watchRoom: model.watchRoom,
                                tracked: sample.tracked, head: sample.head, headForward: sample.forward, poseTime: now,
                                clearance: { grid.clearance(at: $0, low: low, high: high) }, knownGround: { grid.knownFraction(at: $0, below: high) }, scannedArea: grid.seenArea)
        let out = safety.step(input)

        let (roomFrame, version) = loop.currentFrame
        if let roomFrame, version != applied || (model.view == .behind && floorY != appliedFloor) {
            applied = version
            appliedFloor = floorY
            scene.apply(frame: roomFrame, floorY: model.view == .behind ? floorY : 0)
            everApplied = true
        }
        let f = fade.step(now: now)
        if f.moveNow {
            pending?()
            pending = nil
        }
        let opacity = out.opacity * f.multiplier
        let off = opacity <= 0.001 || !everApplied
        if scene.world.isEnabled == off { scene.world.isEnabled = !off }
        if !off, abs(opacity - opacitySet) > 0.002 || (opacity >= 1 && opacitySet < 1) {
            scene.world.components.set(OpacityComponent(opacity: opacity))
            opacitySet = opacity
        }
        scene.built.targets.isEnabled = model.armedWalk && !off && opacity > 0.25

        if let head = sample.head, let forward = sample.forward {
            let p = follow.step(head: head, forward: forward, dt: dt)
            panel?.position = p
            let to = head - p
            panel?.orientation = simd_quatf(angle: atan2(to.x, to.z), axis: SIMD3(0, 1, 0)) * simd_quatf(angle: -atan2(to.y, simd_length(SIMD2(to.x, to.z))), axis: SIMD3(1, 0, 0))
        }

        guard now - lastPublish > 0.2 else { return }
        lastPublish = now
        let s = loop.currentStats
        model.reason = out.reason
        model.chores = s.chores
        // The person's real walk took them away from it, through a wall it won't go through: the house comes back round the robot, with them in it.
        if s.separation > 0.9, !s.goingAlone, !s.arrived, !fade.active {
            if let since = separatedSince, now - since > 1.2 {
                model.note = "It can't go where you went: you're back with it."
                bringBack(loop)
                separatedSince = nil
            } else if separatedSince == nil {
                separatedSince = now
            }
        } else {
            separatedSince = nil
        }
        if s.arrived, !fade.active {
            model.note = "It's there. You're back in it."
            bringBack(loop)
        }
        if s.routeRefused { model.note = "It can't find a way there." }
        model.status = statusText(out, s)
        model.numbers = String(format: "real time %.2f · tick %.1f ms · %d contacts · tilt %.0f° · wrist %.0f %.0f cm · falls %d", s.realtime, s.tickMs, s.contacts, s.tiltDeg, s.wristErrorCm[0], s.wristErrorCm[1], s.falls)
        if now - lastLog > 1 {
            lastLog = now
            DiagLog.shared.say("robot: opacity \(out.opacity) \(out.reason) | \(model.status) | head \(sample.head?.y ?? -1) floor \(floorY) | \(sensors.providerStates)")
        }
        if loop.sim.hands.lastGrip != lastGrip {
            lastGrip = loop.sim.hands.lastGrip
            DiagLog.shared.say(lastGrip)
        }
    }

    private func statusText(_ out: SafetyOutput, _ s: RobotStats) -> String {
        if out.reason != .none, out.target < 1 { return out.reason.text }
        if s.fell { return "It fell. Up again in a moment." }
        if s.goingAlone { return String(format: "Walking there by itself, %.1f m/s", s.walkSpeed) }
        if s.simTime < 0.1 { return "Starting the simulation…" }
        let hands = s.holding.compactMap { $0 == "nothing" ? nil : $0 }
        if !hands.isEmpty { return "Holding the \(hands.joined(separator: " and the "))" }
        if !s.seen[0] && !s.seen[1] { return "Hold your hands where you can see them." }
        return s.walking ? String(format: "Walking, %.1f m/s", s.walkSpeed) : "Pinch something near your hand to hold it."
    }

    private func bringBack(_ loop: RobotLoop) {
        pending = { [weak loop] in loop?.change { $0.reanchor = true } }
        fade.begin(now: CACurrentMediaTime())
    }

    func jump(to place: RobotPlace) {
        guard let loop else { return }
        model.note = nil
        pending = { [weak loop] in loop?.change { $0.jump = (place.x, place.y, place.yaw) } }
        fade.begin(now: CACurrentMediaTime())
    }

    func setView(_ v: RobotViewMode) {
        guard let loop else { return }
        pending = { [weak loop] in loop?.change { $0.view = v } }
        fade.begin(now: CACurrentMediaTime())
    }

    func reset() {
        guard let loop else { return }
        pending = { [weak loop] in loop?.change { $0.reset = true } }
        fade.begin(now: CACurrentMediaTime())
    }

    /// The floor, pinched while Walk there is armed. A pinch does everything else here: it's how you hold things, so it only means go when you've said so.
    func pinchedFloor(at world: SIMD3<Float>) {
        guard let loop, let f = loop.currentFrame.frame else { return }
        let p = f.fromARKit(V3(Double(world.x), Double(world.y), Double(world.z)))
        loop.change { $0.walkTo = SIMD2(p.x, p.y) }
        model.armedWalk = false
        model.note = "It's going. You'll be brought to it."
    }
}

struct RobotSpace: View {
    @Environment(HouseModel.self) private var house
    @Environment(RobotModel.self) private var model
    @State private var subscription: EventSubscription?

    var body: some View {
        RealityView { content, attachments in
            let controller = RobotController(model: model)
            model.controller = controller
            let panel = attachments.entity(for: "panel")
            if let panel { content.add(panel) }
            do {
                guard let asset = house.asset, let dir = Bundle.main.resourceURL else { throw NSError(domain: "G1House", code: 1, userInfo: [NSLocalizedDescriptionKey: "the house isn't loaded"]) }
                let moving = try await Task.detached(priority: .userInitiated) { try HouseAsset.load(dir.appendingPathComponent("robot_render.g1h")) }.value
                let sim = try await Task.detached(priority: .userInitiated) { try HouseRobot(assets: dir) }.value
                let scene = try await RobotScene(house: asset, moving: moving, meta: sim.meta)
                content.add(scene.world)
                model.places = robotPlaces(house: asset.header, meta: sim.meta)
                controller.attach(scene: scene, loop: RobotLoop(sim: sim), panel: panel)
                subscription = content.subscribe(to: SceneEvents.Update.self) { [controller] _ in controller.frame() }
            } catch {
                DiagLog.shared.say("robot failed: \(error)")
                model.problem = error.localizedDescription
            }
        } attachments: {
            Attachment(id: "panel") { RobotPanel().environment(model) }
        }
        .upperLimbVisibility(model.showRealHands ? .visible : .hidden)
        .gesture(SpatialTapGesture().targetedToAnyEntity().onEnded { value in
            guard model.armedWalk, value.entity.name == "floor" else { return }
            model.controller?.pinchedFloor(at: value.convert(value.location3D, from: .local, to: .scene))
        })
        .task {
            while model.controller == nil && !Task.isCancelled { try? await Task.sleep(for: .milliseconds(50)) }
            await model.controller?.sensors.run()
        }
        .onAppear {
            DiagLog.shared.say("robot space appeared")
            model.spaceOpen = true
        }
        .onDisappear {
            DiagLog.shared.say("robot space disappeared")
            subscription?.cancel()
            model.controller?.stop()
            model.controller = nil
            model.spaceOpen = false
            model.wantsRoom = false
            model.note = nil
            model.problem = nil
            model.armedWalk = false
        }
    }
}

func robotPlaces(house: HouseHeader, meta: RobotMeta) -> [RobotPlace] {
    var out = [RobotPlace]()
    func station(_ id: String, _ title: String) {
        if let s = meta.stations[id] { out.append(RobotPlace(id: id, title: title, x: s.x, y: s.y - 0.2, yaw: s.yaw)) }
    }
    station("bedroom", "Bed: the sheet, the pillow")
    station("kitchen", "Kitchen: the sponge")
    station("stairs", "Stairs: the laundry")
    for p in house.places where ["hall", "living", "bathroom"].contains(p.id) {
        out.append(RobotPlace(id: p.id, title: p.title, x: Double(p.x), y: Double(p.y), yaw: Double(p.yaw)))
    }
    return out
}

struct ChoreList: View {
    @Environment(RobotModel.self) private var model

    private func row(_ done: Bool, _ text: String) -> some View {
        Label(text, systemImage: done ? "checkmark.circle.fill" : "circle")
            .foregroundStyle(done ? .green : .primary)
    }

    var body: some View {
        let c = model.chores
        VStack(alignment: .leading, spacing: 4) {
            row(c.sheetDone, "Pull the sheet off the bed (\(Int(c.sheetOff * 100))%)")
            row(c.pillowInBasket, "Put the pillow in the basket")
            row(c.crumbsDone, "Wipe the crumbs off the counter (\(c.crumbsOff) of \(c.crumbsTotal))")
            row(c.laundryOnStairs, "Put the laundry on the stairs")
        }
        .font(.callout)
    }
}

/// Near where the person looks: the room, the rooms and the chores.
struct RobotPanel: View {
    @Environment(RobotModel.self) private var model
    @Environment(\.dismissImmersiveSpace) private var dismissSpace
    @State private var showRooms = false
    @State private var showNumbers = false

    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 10) {
            Button { model.wantsRoom.toggle() } label: {
                Label(model.wantsRoom ? "Back to the house" : "Show my room", systemImage: model.wantsRoom ? "house.fill" : "eye.fill").font(.title3.bold()).frame(maxWidth: .infinity, minHeight: 48)
            }
            .tint(model.wantsRoom ? .blue : .red)
            Text(model.status).font(.callout.weight(.semibold)).fixedSize(horizontal: false, vertical: true)
            if let note = model.note { Text(note).font(.callout).foregroundStyle(.orange) }
            if let problem = model.problem { Text(problem).font(.callout).foregroundStyle(.red) }
            ChoreList()
            HStack {
                Button(showRooms ? "Hide rooms" : "Rooms") { showRooms.toggle() }
                Button(model.armedWalk ? "Pinch the floor…" : "Walk there") { model.armedWalk.toggle() }.tint(model.armedWalk ? .orange : nil)
                Spacer()
                Button("Leave") { Task { await dismissSpace() } }
            }
            if showRooms {
                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 6) {
                    ForEach(model.places) { place in
                        Button(place.title) { model.controller?.jump(to: place) }.lineLimit(1).minimumScaleFactor(0.6)
                    }
                }
            }
            DisclosureGroup("More", isExpanded: $showNumbers) {
                VStack(alignment: .leading, spacing: 8) {
                    Picker("View", selection: Binding(get: { model.view }, set: { v in model.view = v; model.controller?.setView(v) })) {
                        Text("In the robot").tag(RobotViewMode.inside)
                        Text("Behind it").tag(RobotViewMode.behind)
                    }
                    .pickerStyle(.segmented)
                    Toggle("Show my real hands", isOn: $m.showRealHands)
                    Toggle("Fade near real objects", isOn: $m.watchRoom)
                    if !model.watchRoom { Text("Off: nothing warns you about real objects.").font(.caption).foregroundStyle(.orange) }
                    Button("Start the chores over") { model.controller?.reset() }
                    Text(model.numbers).font(.caption2).monospacedDigit().foregroundStyle(.secondary)
                }
            }
            .font(.callout)
        }
        .padding(14)
        .frame(width: 430, alignment: .leading)
        .glassBackgroundEffect()
    }
}

/// The window, while the robot's space is open.
struct RobotWindowPart: View {
    @Environment(RobotModel.self) private var model
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(model.status).font(.headline)
            ChoreList()
            Button { model.wantsRoom.toggle() } label: {
                Label(model.wantsRoom ? "Back to the house" : "Show my room", systemImage: model.wantsRoom ? "house.fill" : "eye.fill").font(.title2.bold()).frame(maxWidth: .infinity, minHeight: 56)
            }
            .tint(model.wantsRoom ? .blue : .red)
            Button("Leave the house") { Task { await dismissSpace() } }
            Text("Your hands are its hands: reach for something near it and pinch to hold it, open your fingers to let go. It walks where you walk, and stops at what it can't walk through. To go further than your room allows, use Rooms, or Walk there and pinch the floor.").font(.callout)
        }
    }
}
