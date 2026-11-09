import RealityKit
import SwiftUI

@main
struct G1HouseApp: App {
    @State private var model = HouseModel()

    var body: some SwiftUI.Scene {
        WindowGroup {
            WindowView().environment(model).environment(model.robot)
        }
        .defaultSize(width: 620, height: 820)

        // Mixed, not full or progressive. The house has to give way to the real room while the person walks, and only in mixed can an app do that itself: fade its
        // content and the room is what's left. The system's own boundary in full and progressive would stop a walk at about 1.5 m from where it began, and it knows
        // nothing of furniture inside that. The price: per Apple's forum, a mixed space with occluding content gets no system fade, so all of that protection
        // is ours (Logic/Safety.swift) and has only been tested off the headset. See README.md.
        ImmersiveSpace(id: HouseModel.spaceID) {
            HouseSpace().environment(model)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)

        // Be the robot: the same reasons, the same protection.
        ImmersiveSpace(id: RobotModel.spaceID) {
            RobotSpace().environment(model).environment(model.robot)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

@MainActor
@Observable
final class HouseModel {
    static let spaceID = "house"

    var asset: HouseAsset?
    var loadError: String?
    var spaceOpen = false
    var spaceOpening = false
    /// The person asked to see their room. Latches until they ask for the house back.
    var wantsRoom = false
    /// On at every launch. Kept in nothing that outlives the app. Off for a session, the panel says so all the time.
    var watchRoom = true
    var opacity: Float = 0
    var reason: RoomReason = .notStarted
    var failure: String?
    var directionsSeen = 0
    var directionsNeeded = 6
    var areaSeen: Float = 0
    var areaNeeded: Float = 3
    var speed: Float = 0
    var currentRoom: String?
    var standingHeight: Float = 0
    var note: String?
    var drawCalls = 0
    let robot = RobotModel()
    /// The numbers behind the status, for when the house doesn't come.
    var readout = ""
    /// The nearest real thing, in the person's terms.
    var whatIsClose = ""
    var space: SpaceController?

    var places: [HouseHeader.Place] { asset?.header.places ?? [] }
    var startPlace: HouseHeader.Place? { asset.flatMap { a in a.header.places.first { $0.id == a.header.start } } }
    var onLanding: Bool { standingHeight > 1 }

    var statusText: String {
        if let failure, reason == .sensorsFailed { return failure }
        if reason == .nearSomething, !whatIsClose.isEmpty { return "Something real is close: \(whatIsClose)." }
        if reason == .scanning { return "\(reason.text) (\(directionsSeen) of \(directionsNeeded) directions, \(Int(areaSeen)) of \(Int(areaNeeded)) m²)" }
        return reason.text
    }

    func load() async {
        guard asset == nil else { return }
        DiagLog.shared.say("loading")
        guard let url = Bundle.main.url(forResource: "house", withExtension: "g1h") else {
            DiagLog.shared.say("house.g1h missing")
            loadError = "house.g1h isn't in this build: run export_house.py, then build again."
            return
        }
        do {
            asset = try await Task.detached(priority: .userInitiated) { try HouseAsset.load(url) }.value
            DiagLog.shared.say("asset loaded: \(asset?.header.triangles ?? 0) triangles")
        } catch {
            DiagLog.shared.say("asset failed: \(error)")
            loadError = "Couldn't read the house: \(error)"
        }
    }
}

struct HouseSpace: View {
    @Environment(HouseModel.self) private var model

    var body: some View {
        RealityView { content, attachments in
            DiagLog.shared.say("space making, asset \(model.asset == nil ? "NIL" : "ok")")
            guard let asset = model.asset else { return }
            let controller = SpaceController(model: model)
            model.space = controller
            let panel = attachments.entity(for: "panel")
            if let panel { content.add(panel) }
            do {
                let built = try await HouseBuilder.build(asset)
                content.add(built.root)
                controller.attach(built, plan: asset.header.plan, panel: panel)
                model.drawCalls = built.drawCalls
            } catch {
                DiagLog.shared.say("build failed: \(error)")
                model.loadError = "Couldn't build the house: \(error)"
            }
        } attachments: {
            Attachment(id: "panel") { DockPanel().environment(model) }
        }
        .upperLimbVisibility(.visible)
        .gesture(SpatialTapGesture().targetedToAnyEntity().onEnded { value in
            let point = value.convert(value.location3D, from: .local, to: .scene)
            model.space?.pinch(on: value.entity.name, at: point)
        })
        .simultaneousGesture(LongPressGesture(minimumDuration: 1).targetedToAnyEntity().onEnded { _ in
            model.space?.holdPinch()
        })
        .task {
            // Whatever comes of this, the frame loop reads it through sample(), and until it's all running the room stays in view.
            while model.space == nil && !Task.isCancelled { try? await Task.sleep(for: .milliseconds(50)) }
            await model.space?.sensors.run()
        }
        .task {
            while model.space == nil && !Task.isCancelled { try? await Task.sleep(for: .milliseconds(50)) }
            await model.space?.run()
        }
        .onAppear {
            DiagLog.shared.say("space appeared")
            model.spaceOpen = true
            model.spaceOpening = false
        }
        .onDisappear {
            DiagLog.shared.say("space disappeared")
            model.spaceOpen = false
            model.space = nil
            model.opacity = 0
            model.reason = .notStarted
            model.failure = nil
            model.note = nil
            model.wantsRoom = false
            model.standingHeight = 0
        }
    }
}

/// The big control for the room, and the rooms, staying near where the person is looking.
struct DockPanel: View {
    @Environment(HouseModel.self) private var model
    @Environment(\.dismissImmersiveSpace) private var dismissSpace
    @State private var showRooms = false

    var body: some View {
        VStack(spacing: 10) {
            if model.wantsRoom {
                Button { model.wantsRoom = false } label: {
                    Label("Back to the house", systemImage: "house.fill").font(.title2.bold()).frame(maxWidth: .infinity, minHeight: 56)
                }
                .tint(.blue)
            } else {
                Button { model.wantsRoom = true } label: {
                    Label("Show my room", systemImage: "eye.fill").font(.title2.bold()).frame(maxWidth: .infinity, minHeight: 56)
                }
                .tint(.red)
            }
            if !model.statusText.isEmpty {
                Text(model.statusText).font(.callout).multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            }
            if let note = model.note {
                Text(note).font(.callout).foregroundStyle(.orange).multilineTextAlignment(.center)
            }
            if model.opacity < 0.99, !model.readout.isEmpty {
                Text(model.readout).font(.caption2).monospacedDigit().foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            if model.onLanding {
                Text("The simulator's stairs stop here: there's no upper floor. Past the walls you're looking at your real room. Your real floor is flat, under your feet.")
                    .font(.callout).multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                if let room = model.currentRoom { Text(room.capitalized).font(.callout.bold()) }
                Spacer()
                Button(showRooms ? "Hide rooms" : "Rooms") { showRooms.toggle() }
                Button("Leave") { Task { await dismissSpace() } }
            }
            @Bindable var bound = model
            Toggle("Fade near real objects", isOn: $bound.watchRoom).font(.callout)
            if !model.watchRoom {
                Label("Off: nothing warns you about real objects.", systemImage: "exclamationmark.triangle.fill").font(.callout.bold()).foregroundStyle(.orange)
            }
            if showRooms {
                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 6) {
                    ForEach(model.places) { place in
                        Button(place.title) { model.space?.jump(to: place) }.lineLimit(1).minimumScaleFactor(0.7)
                    }
                }
            }
        }
        .padding(14)
        .frame(width: 400)
        .glassBackgroundEffect()
    }
}

struct WindowView: View {
    @Environment(HouseModel.self) private var model
    @Environment(RobotModel.self) private var robot
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace
    @State private var openFailed = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("G1 House").font(.largeTitle.bold())
                Text("Walk through the simulator's apartment at full size. It's a model of a room from a robot simulator, not a real place, with a G1 standing still beside the bed. No robot, no Mac and no network are involved.")
                VStack(alignment: .leading, spacing: 6) {
                    Text("Before you walk").font(.headline)
                    Text("The house covers your real room, so:")
                    Text("• Use one clear room, on one level. No stairs, balcony or open door to a drop nearby.")
                    Text("• Nobody moving around you, and no pets. The headset's map of your room lags behind things that move.")
                    Text("• Things under about 25 cm, like cables, low stools and bags, don't fade the house. Clear them first.")
                    Text("• Walk slowly. The house fades when you come within 0.7 m of something real, move fast or back up, or if tracking is lost.")
                    Text("• Pressing the Digital Crown takes you out at any time.")
                }
                .font(.callout)
                .padding(12)
                .background(.orange.opacity(0.15), in: RoundedRectangle(cornerRadius: 12))
                if let error = model.loadError {
                    Text(error).foregroundStyle(.red)
                }
                if robot.spaceOpen {
                    RobotWindowPart()
                } else if !model.spaceOpen {
                    Button {
                        Task {
                            DiagLog.shared.say("Be the robot pressed")
                            let result = await openSpace(id: RobotModel.spaceID)
                            DiagLog.shared.say("openImmersiveSpace robot: \(result)")
                            if case .opened = result {} else { openFailed = true }
                        }
                    } label: {
                        Label(model.asset == nil ? "Loading…" : "Be the robot: walk and do the chores", systemImage: "figure.walk.motion").font(.title2.bold()).frame(maxWidth: .infinity, minHeight: 60)
                    }
                    .disabled(model.asset == nil)
                    Text("Your hands are its hands, and it walks where you walk: the simulator's physics, running on this headset. Below: look round the house without it.").font(.footnote).foregroundStyle(.secondary)
                }
                if openFailed {
                    Text("The system wouldn't open the house. Close any other immersive app, then try again.").foregroundStyle(.red)
                }
                @Bindable var bound = model
                Toggle("Fade near real objects", isOn: $bound.watchRoom)
                if model.watchRoom {
                    Text("On, as at every launch: the house fades when you come within 0.7 m of something real, and clears at 0.4 m.").font(.footnote).foregroundStyle(.secondary)
                } else {
                    Label("Off: the house stays up however close you are to something real.", systemImage: "exclamationmark.triangle.fill").font(.callout.bold()).foregroundStyle(.orange)
                }
                if robot.spaceOpen {
                    EmptyView()
                } else if model.spaceOpen {
                    Button {
                        model.wantsRoom.toggle()
                    } label: {
                        Label(model.wantsRoom ? "Back to the house" : "Show my room", systemImage: model.wantsRoom ? "house.fill" : "eye.fill")
                            .font(.title2.bold()).frame(maxWidth: .infinity, minHeight: 60)
                    }
                    .tint(model.wantsRoom ? .blue : .red)
                    Text(model.statusText).font(.callout)
                    Text(model.readout).font(.caption2).monospacedDigit().foregroundStyle(.secondary)
                    Text("Rooms").font(.headline)
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                        ForEach(model.places) { place in
                            Button(place.title) { model.space?.jump(to: place) }
                        }
                    }
                    Text("Top of the stairs: the stairs are real in the model and go nowhere. There's no upper floor.").font(.footnote).foregroundStyle(.secondary)
                    Text("To move: walk, or look at the floor and pinch to jump there. Hold a pinch for a second, on anything in the house, to show your room.").font(.callout)
                    Button("Leave the house") { Task { await dismissSpace() } }
                } else {
                    Button {
                        Task {
                            model.spaceOpening = true
                            openFailed = false
                            DiagLog.shared.say("Enter pressed")
                            let result = await openSpace(id: HouseModel.spaceID)
                            DiagLog.shared.say("openImmersiveSpace: \(result)")
                            switch result {
                            case .opened: break
                            default:
                                openFailed = true
                                model.spaceOpening = false
                            }
                        }
                    } label: {
                        Label(model.asset == nil ? "Loading…" : "Just look around", systemImage: "eye").font(.title3).frame(maxWidth: .infinity, minHeight: 44)
                    }
                    .disabled(model.asset == nil || model.spaceOpening)
                    Text("The house appears with you standing in its hall.").font(.footnote).foregroundStyle(.secondary)
                }
                DisclosureGroup("About") {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("This is the room of a robot simulator (MuJoCo), drawn with no physics running.")
                        Text("Furniture and appliances: NVIDIA SimReady assets, licensed CC-BY-4.0, reduced and recoloured from their textures' average colours.")
                        Text("Robot: Unitree G1, from Google DeepMind's MuJoCo Menagerie, and Unitree's Dex5-1 hands (both BSD-3-Clause). Decimated.")
                        Text("Physics: MuJoCo (Apache-2.0). Balance and walking: NVIDIA's GR00T policies, on this device for our own use.")
                        Text("Your room's scan stays on this headset and is forgotten when you leave. Nothing is sent anywhere.")
                    }
                    .font(.footnote)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding(30)
        }
        .task { await model.load() }
    }
}
