import QuartzCore
import RealityKit
import SwiftUI
import UniformTypeIdentifiers

struct SpacePanel: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        if !model.panelOpen {
            FoldedPanel().environment(model)
        } else {
            fullPanel
        }
    }

    @ViewBuilder private var fullPanel: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 10) {
            if model.loading {
                HStack { ProgressView(); Text("Building the world…") }
            }
            if model.game.active {
                GameHUD(director: model.game, quit: { if !model.game.quit(now: CACurrentMediaTime()).isEmpty { model.send { $0.stopTask = true } } },
                        skipStep: { model.game.skipTutorialStep(now: CACurrentMediaTime()) })
            } else if let rec = model.game.lastRecord {
                GameResult(record: rec, best: model.game.lastWasBest, again: { model.game.start(rec.shift, now: CACurrentMediaTime()) }, done: { model.game.dismissResult() })
            } else if let id = model.stats.taskID {
                TaskCard(id: id).environment(model)
            }
            HStack(spacing: 8) {
                Text(model.headline.isEmpty ? "Starting…" : model.headline).font(.callout.weight(.semibold)).lineLimit(2)
                Spacer(minLength: 8)
                Button { withAnimation { m.panelOpen.toggle() } } label: {
                    Image(systemName: model.panelOpen ? "chevron.down" : "chevron.up")
                }
                .buttonBorderShape(.circle)
                .accessibilityLabel(model.panelOpen ? "Fold the panel" : "Open the panel")
            }
            if model.inWorld, model.safetyReason != .none, model.opacity < 0.99 {
                Text(model.headline).font(.title2.bold()).fixedSize(horizontal: false, vertical: true)
                if !model.safetyDetail.isEmpty { Text(model.safetyDetail).font(.body.monospacedDigit()) }
            }
            if let problem = model.problem { Text(problem).font(.title3.bold()).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
            if let note = model.note { Text(note).font(.caption).foregroundStyle(.secondary) }
            if model.currentRobot?.isMime == false {
                // Always in view, not under Numbers: whether an invisible hand that a real robot doesn't have is on, and once it has helped, for how long.
                // "0 s so far" read as a warning to someone who'd just walked in; "on" doesn't.
                Label(!model.assist ? "Balance help off: as a real robot" : model.stats.assistSeconds >= 1 ? String(format: "Balance help: %.0f s so far", model.stats.assistSeconds) : "Balance help on",
                      systemImage: model.assist ? "hand.raised" : "figure.stand")
                    .font(.callout.monospacedDigit()).foregroundStyle(model.assist && model.stats.assistSeconds > 0 ? .orange : .secondary)
            }
            if !model.drawsSplat {
                HStack(spacing: 8) {
                    Menu {
                        ForEach(model.robots.filter { model.built($0.id, in: model.worldID) }, id: \.id) { r in
                            Button(r.name) { RoomJump.shared.switchRobot(r.id, model: model) }
                        }
                        if model.inWorld { Button("No robot: just the house") { RoomJump.shared.switchRobot(AppModel.noRobot, model: model) } }
                    } label: {
                        Label(model.tour ? "No robot" : (model.currentRobot?.name ?? "Robot"), systemImage: "figure.stand")
                    }
                    .disabled(model.loading)
                    if model.inWorld {
                        Toggle("House", isOn: Binding(get: { model.houseOn }, set: { RoomJump.shared.setHouse($0, model: model) }))
                            .toggleStyle(.button)
                    }
                }
                #if os(visionOS)
                if model.inWorld {
                    Toggle(isOn: $m.crown) {
                        Text(model.crown ? String(format: "Turn with the crown%@", model.crownAmount.map { String(format: ": %.0f%%", $0 * 100) } ?? "") : "Turn with the crown")
                    }
                    .font(.callout)
                    if model.crown {
                        Toggle("Small room", isOn: $m.smallRoom).font(.callout)
                        if model.smallRoom {
                            Text("Small room is on: the house only in a portal up to a third, fading from 45 cm of anything real instead of 70. Watch your step.")
                                .font(.caption).foregroundStyle(.orange)
                        }
                    }
                }
                #endif
                // what there is to do first, then how: it was under six toggles
                HStack(spacing: 8) {
                    if let world = model.currentWorld, !world.tasks.isEmpty, !model.drawsSplat {
                        Menu(model.stats.taskID == nil ? "Start a task…" : "Another task…") {
                            ForEach(world.tasks) { t in
                                Button(t.title) { model.send { $0.startTask = t.id } }
                            }
                        }
                        .menuStyle(.button)
                        .buttonStyle(.borderedProminent)
                    }
                    if let world = model.currentWorld, !world.spawns.isEmpty {
                        Menu("Go to…") {
                            ForEach(world.spawns.filter { !$0.id.hasPrefix("station_") }) { s in
                                Button(s.label) { RoomJump.shared.go(s, in: world) }
                            }
                        }
                        .menuStyle(.button)
                    }
                }
                if model.inWorld, !model.houseOn {
                    Text(model.tour ? "The house is off and there's no robot: only your room." : "House off: the robot in your room. It still bumps into the world's walls, which aren't drawn.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            #if os(visionOS)
            if model.inWorld {
                Button(model.wantsRoom ? "Back to the world" : "Show my room") { m.wantsRoom.toggle() }
                    .buttonStyle(.borderedProminent)
                    .tint(model.wantsRoom ? .accentColor : .orange)
            }
            #endif
            if model.panelOpen {
                if !model.drawsSplat, !model.tour, !model.game.active {
                    DisclosureGroup("Watch a skill") { SkillPlaybackCard() }
                }
                Picker("You", selection: $m.viewChoice) {
                    ForEach(ViewChoice.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                Picker("Walking", selection: $m.walk) {
                    ForEach(WalkChoice.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                Toggle("Copy my arms", isOn: $m.copyArms)
                if model.viewChoice == .behind { Toggle("Face me, like a mirror", isOn: $m.facing) }
                if model.currentRobot?.isMime == false {
                    Toggle("I can push it", isOn: $m.touch)
                    Toggle("Help it balance", isOn: $m.assist)
                }
                #if os(visionOS)
                if model.inWorld {
                    Toggle("Fade near real objects", isOn: $m.fadeNearRealObjects)
                    if !model.fadeNearRealObjects { Text("Real objects won't fade the world. Watch your step.").font(.caption).foregroundStyle(.orange) }
                } else {
                    Toggle("The real room hides it", isOn: $m.roomHidesIt)
                }
                #else
                Text("On a Mac: no real room, so no room safety, no crown and no Show my room. Recordings are marked as keyboard and mouse.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                #endif
                HStack(spacing: 8) {
                    if model.walk != .follow { Button("Come here") { model.send { $0.comeHere = true } } }
                    Button("Wave") { model.send { $0.wave = true } }
                    if model.currentRobot?.isMime == false {
                        Button("Shove") { model.send { $0.shove = true } }
                    }
                }
                HStack(spacing: 8) {
                    Button(model.paused ? "Resume" : "Pause") {
                        model.paused.toggle()
                        model.loop?.setPaused(model.paused)
                    }
                    Button("Reset") { model.loop?.requestReset() }
                    Button("Back to the menu", role: .destructive) {
                        #if os(visionOS)
                        Task { await dismissSpace() }
                        #else
                        RoomJump.shared.close(model: model)
                        #endif
                    }
                }
                if model.inWorld, !model.drawsSplat, !model.game.active {
                    DisclosureGroup("Play a shift") {
                        GameMenu(director: model.game, worlds: model.worlds, only: model.worldID, robots: model.robots,
                                 reach: { model.library?.reach(world: $0) ?? [:] }, built: { model.built($0, in: $1) }, robot: $m.robotID,
                                 play: { shift in
                                     if shift.robot != model.robotID { RoomJump.shared.switchRobot(shift.robot, model: model) }
                                     model.game.begin(.shift(shift), now: CACurrentMediaTime())
                                 },
                                 tutorial: { model.game.begin(.tutorial, now: CACurrentMediaTime()) })
                    }
                    .font(.callout)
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
        .frame(width: 380, alignment: .leading)
        .panelGlass()
    }
}

/// The panel folded: a pill with the robot, the task's clock and score, Show my room, and a button to open it again.
struct FoldedPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var m = model
        HStack(spacing: 10) {
            Text(model.tour ? "No robot" : (model.currentRobot?.name ?? "Robot")).font(.callout.weight(.semibold)).lineLimit(1)
            if model.stats.taskID != nil, model.stats.taskPhase == .running {
                Text(clock(max(0, model.stats.taskSeconds - model.stats.taskElapsed))).font(.callout.monospacedDigit().weight(.bold))
                Text("\(model.stats.taskScore)").font(.callout.monospacedDigit())
                GripLine(grip: model.stats.grip, compact: true)
            } else if model.inWorld, model.safetyReason != .none, model.opacity < 0.99 {
                Text(model.headline).font(.caption).lineLimit(1).foregroundStyle(.orange)
            }
            #if os(visionOS)
            if model.inWorld {
                Button(model.wantsRoom ? "World" : "My room") { m.wantsRoom.toggle() }
                    .tint(model.wantsRoom ? .accentColor : .orange)
            }
            #endif
            Button { withAnimation { m.panelOpen = true } } label: { Image(systemName: "chevron.up") }
                .buttonBorderShape(.circle)
                .accessibilityLabel("Open the panel")
        }
        .padding(.horizontal, 14).padding(.vertical, 8)
        .panelGlass()
    }

    private func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded(.up))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// When the panel's out of view: a small Menu in view, and Show my room, since that's safety.
struct MenuPill: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var m = model
        HStack(spacing: 10) {
            Button { RoomJump.shared.recallPanel() } label: { Label("Menu", systemImage: "slider.horizontal.3") }
            if model.inWorld {
                Button(model.wantsRoom ? "Back to the world" : "Show my room") { m.wantsRoom.toggle() }
                    .tint(model.wantsRoom ? .accentColor : .orange)
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 8)
        .panelGlass()
    }
}

/// A task as it goes: the clock, how far, and at the end what happened.
struct TaskCard: View {
    @Environment(AppModel.self) private var model
    let id: String

    var body: some View {
        let s = model.stats
        VStack(alignment: .leading, spacing: 6) {
            Text(s.taskTitle).font(.headline).lineLimit(2)
            // what counts and how far: WorldTask.progressWords, e.g. "0 of 6 crumbs off it. Push them off the edge or into the sink; 2 may stay."
            if !s.taskProgress.isEmpty, s.taskPhase == .running {
                Text(s.taskProgress).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            switch s.taskPhase {
            case .running:
                HStack {
                    Text(clock(max(0, s.taskSeconds - s.taskElapsed))).font(.title.monospacedDigit().weight(.bold))
                        .foregroundStyle(s.taskSeconds - s.taskElapsed < 15 ? .orange : .primary)
                    Spacer()
                    Text("\(s.taskScore)").font(.title.monospacedDigit().weight(.bold))
                }
                ProgressView(value: Double(s.taskScore), total: 100)
                if s.taskProgress.isEmpty { Text("\(s.taskCounted) of \(s.taskNeeded) done").font(.caption).foregroundStyle(.secondary) }
                GripLine(grip: s.grip)
            case .succeeded:
                Label(String(format: "Done in %@", clock(s.taskElapsed)), systemImage: "checkmark.seal.fill").font(.title2.weight(.bold)).foregroundStyle(.green)
                finishButtons(s)
            case .timedOut:
                Label("Time's up: \(s.taskScore) points of 100", systemImage: "clock.fill").font(.title2.weight(.bold)).foregroundStyle(.orange)
                finishButtons(s)
            case .abandoned:
                Text("Stopped").foregroundStyle(.secondary)
            }
            if s.taskFalls > 0 { Text("Fell \(s.taskFalls) time\(s.taskFalls == 1 ? "" : "s")").font(.caption).foregroundStyle(.orange) }
        }
        .padding(12)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 14))
    }

    @ViewBuilder private func finishButtons(_ s: SimStats) -> some View {
        if s.recordingFolder != nil { Text("Recorded for training.").font(.caption).foregroundStyle(.secondary) }
        HStack {
            Button("Again") { model.send { $0.startTask = id } }
            Button("Stop") { model.send { $0.stopTask = true } }
        }
    }

    private func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded(.up))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// Pick a world, a robot, a task.
struct MenuView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("Robot World").font(.robotWorldTitle)
                if model.loading { Text("Building the world…").font(.title.bold()) }
                if let problem = model.problem { Text(problem).font(.title2.bold()).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
                if model.spaceOpen, model.splatSession == nil, model.inWorld, !model.loading, model.safetyReason != .none, model.opacity < 0.99 {
                    Text(model.headline).font(.title.bold()).fixedSize(horizontal: false, vertical: true)
                    if !model.safetyDetail.isEmpty { Text(model.safetyDetail).font(.title3.monospacedDigit()) }
                }
                if model.splatSession != nil {
                    Text(model.splatLine).font(.largeTitle.bold()).fixedSize(horizontal: false, vertical: true)
                    if !model.safetyDetail.isEmpty { Text(model.safetyDetail).font(.title3.monospacedDigit()) }
                }
                #if os(visionOS)
                Text("Simulated robots in places you can walk through. Everything runs on this headset. No real robot is involved.").foregroundStyle(.secondary)
                #else
                Text("Simulated robots in places you can walk through, on this Mac. No real robot is involved. Pick a world, a robot and a task, then Go.").foregroundStyle(.secondary)
                #endif

                section("World", note: Self.worldNote) {
                    choice(title: "Your room", detail: Self.yourRoomDetail, selected: model.worldID == AssetLibrary.yourRoomID) {
                        m.worldID = AssetLibrary.yourRoomID
                        m.taskID = nil
                        m.viewChoice = .behind
                        if model.tour { m.robotID = "g1" }
                    }
                    ForEach(model.worlds) { w in
                        choice(title: w.name, detail: "\(w.rooms.count) room\(w.rooms.count == 1 ? "" : "s") · \(w.tasks.count) task\(w.tasks.count == 1 ? "" : "s")", selected: model.worldID == w.id) {
                            m.worldID = w.id
                            m.taskID = nil
                            m.viewChoice = .inside
                        }
                    }
                }
                section("Robot") {
                    if model.inWorld {
                        choice(title: "No robot", detail: "A tour of the house: walk it, pinch the floor to jump, Go to a room.", selected: model.tour) { m.robotID = AppModel.noRobot }
                    }
                    ForEach(model.robots, id: \.id) { r in
                        let ok = model.built(r.id, in: model.worldID)
                        choice(title: r.name + (r.isMime ? "  (mime)" : ""), detail: ok ? r.note : "Not built for this world", selected: model.robotID == r.id) {
                            if ok { m.robotID = r.id }
                        }
                        .disabled(!ok)
                    }
                }
                if model.currentRobot?.isMime == false {
                    Toggle("Help it balance", isOn: $m.assist)
                    Text(model.assist ? "An invisible hand steadies it past 14° of lean, and a soft spring holds it where it stands while you work: a real robot has neither. Off shows how it really behaves. How long it helped goes in the recording." : "Off: no hand, no spring. It falls when it would really fall.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                if model.splatFile != nil {
                    section("Drawing") {
                        Toggle("As the real photographs (a splat)", isOn: $m.useSplat)
                        Text(model.useSplat ? "Objects you can pick up aren't drawn in a splat, so there are no tasks this way." : "As meshes, with its tasks.").font(.footnote).foregroundStyle(.secondary)
                    }
                }
                if let world = model.currentWorld, !world.tasks.isEmpty, !model.drawsSplat {
                    section("Task") {
                        choice(title: "Just walk around", detail: "No clock, no score.", selected: model.taskID == nil) { m.taskID = nil }
                        let reach = model.library?.reach(world: world.id) ?? [:]
                        ForEach(world.tasks) { t in
                            let why = reach[t.id]?[model.robotID] ?? ""
                            choice(title: t.title, detail: why.isEmpty ? "\(Int(t.seconds)) seconds" : "\(Int(t.seconds)) seconds. Probably not with this robot: \(why).", selected: model.taskID == t.id) { m.taskID = t.id }
                        }
                    }
                }
                #if !os(visionOS)
                Text("At the keyboard you're the person: W A S D walks, the pointer is your hand, click and hold to pinch. The keys are shown on the world.")
                    .font(.callout).padding(12).background(.quaternary, in: RoundedRectangle(cornerRadius: 12))
                #endif
                #if os(visionOS)
                if model.inWorld {
                    // G1 House's list, which the safety's behaviour depends on (house-walk)
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Before you walk").font(.headline)
                        Text("A world covers your real room, so:")
                        Text("• Use one clear room, on one level. No stairs, balcony or open door to a drop nearby.")
                        Text("• Nobody moving around you, and no pets. The headset's map of your room lags behind things that move.")
                        Text("• Things under about 25 cm, like cables, low stools and bags, don't fade the world. Clear them first.")
                        Text("• Walk slowly. The world fades when you come within 0.7 m of something real, move fast or back up, or if tracking is lost. Show my room is always on the panel.")
                        Text("• Turn the Digital Crown to see less of the world and more of your room. Pressing it takes you out at any time.")
                    }
                    .font(.callout)
                    .padding(12)
                    .background(.orange.opacity(0.15), in: RoundedRectangle(cornerRadius: 12))
                }
                goButton
                #endif
                section("Watch a skill") { SkillPlaybackCard() }
                if let problem = model.problem { Text(problem).foregroundStyle(.red) }
                if model.spaceOpen { Text(model.status).font(.footnote).monospacedDigit() }
                if model.splatSession != nil { SpacePanel().environment(model) }
                if !model.drawsSplat {
                    section("Or play a shift") {
                        GameMenu(director: model.game, worlds: model.worlds, robots: model.robots, reach: { model.library?.reach(world: $0) ?? [:] },
                                 built: { model.built($0, in: $1) }, robot: $m.robotID,
                                 play: { shift in
                                     m.pendingGame = .shift(shift); m.worldID = shift.world; m.robotID = shift.robot; m.taskID = nil; m.viewChoice = .inside
                                     Task { await reopen() }
                                 },
                                 tutorial: {
                                     m.pendingGame = .tutorial; m.worldID = GameDirector.tutorialWorld(model.worlds, reach: { model.library?.reach(world: $0) ?? [:] }, built: { model.built("g1", in: $0) }) ?? model.worldID; m.taskID = nil; m.viewChoice = .inside
                                     Task { await reopen() }
                                 })
                    }
                }
                DisclosureGroup("About these worlds and robots") { AboutText() }.font(.callout)
                Text(model.bench).font(.caption2).monospacedDigit().foregroundStyle(.tertiary)
            }
            .padding(32)
        }
        #if !os(visionOS)
        // On a Mac, Go is always in view: the menu is three screens of worlds, robots and tasks
        .safeAreaInset(edge: .bottom) {
            goButton.padding(.horizontal, 32).padding(.vertical, 14).background(.bar)
        }
        #endif
        .task { await model.runBench() }
        #if os(visionOS)
        .task(id: model.splatSession != nil) {
            guard let session = model.splatSession else { return }
            await session.sensors.run()
        }
        // What RealityKit's update event does for the room space. If this stops, the world goes and the room shows: FreshOpacity.
        .task(id: model.splatSession != nil) {
            guard let session = model.splatSession else { return }
            var ticks = 0
            var slowFor = 0.0
            while !Task.isCancelled, model.splatSession === session {
                session.frame(model: model)
                ticks += 1
                if ticks % 15 == 0 { model.refreshStatus() }
                let (stats, fps) = SplatHost.shared.stats
                slowFor = stats.loaded && fps > 0 && fps < 40 ? slowFor + 0.011 : 0
                if stats.failure != nil || slowFor > 10 {
                    // Back to its meshes, and say why: nothing in this space could.
                    let why = stats.failure.map { "The photographs couldn't be drawn: \($0)" } ?? String(format: "The photographs ran at %.0f frames a second, so this is the mesh version.", fps)
                    DiagLog.shared.say(why)
                    await dismissSpace()
                    model.endSplat()
                    model.useSplat = false
                    model.problem = why
                    _ = await openSpace(id: "room")
                    return
                }
                if let gone = SplatHost.shared.sinceDrawn(now: ProcessInfo.processInfo.systemUptime), gone > 2 {
                    // The system closed it, with the Crown or by taking it off: the simulation goes with it.
                    await dismissSpace()
                    model.endSplat()
                    return
                }
                try? await Task.sleep(for: .milliseconds(11))
            }
        }
        #endif
    }

    /// What Go opens, said on it, and Go: while the simulation's being timed (a few seconds at launch) it says so rather than sitting greyed out.
    @ViewBuilder private var goButton: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !model.spaceOpen {
                Text(goSummary).font(.callout).foregroundStyle(.secondary).lineLimit(1)
            }
            Button {
                    #if os(visionOS)
                    Task {
                        if model.spaceOpen {
                            await dismissSpace()
                            if model.splatSession != nil { model.endSplat() }
                        } else if model.drawsSplat {
                            do {
                                try await model.openSplat()
                                if case .error = await openSpace(id: "splat", value: model.worldID) {
                                    model.endSplat()
                                    model.problem = "The space didn't open. Is another app's space open?"
                                }
                            } catch {
                                model.endSplat()
                                model.problem = error.localizedDescription
                            }
                        } else if case .error = await openSpace(id: "room") {
                            model.problem = "The space didn't open. Is another app's space open?"
                        }
                    }
                    #else
                    if model.spaceOpen { RoomJump.shared.close(model: model) } else { RoomJump.shared.open(model: model) }
                    #endif
                } label: {
                    Text(model.spaceOpen ? "Close it" : model.benchDone ? "Go" : "Getting ready…").font(.title2.bold()).frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(!model.benchDone || (!model.spaceOpen && !model.built(model.robotID, in: model.worldID)))
        }
    }

    private var goSummary: String {
        let robot = model.tour ? "No robot" : (model.currentRobot?.name ?? model.robotID)
        let place = model.inWorld ? (model.currentWorld?.name ?? model.worldID) : "your room"
        let task = model.currentTask?.title ?? "just walk around"
        return "\(robot) in \(place) · \(task)"
    }

    static var yourRoomDetail: String {
        #if os(visionOS)
        "No world around you: the robot stands in your real room."
        #else
        "No world: the robot on a plain floor (a Mac has no real room to put it in)."
        #endif
    }

    static var worldNote: String? {
        #if os(visionOS)
        "A world covers your real room."
        #else
        nil
        #endif
    }

    /// The space again, for the world and robot just chosen: closed if it's open, then opened.
    private func reopen() async {
        #if os(visionOS)
        if model.spaceOpen {
            await dismissSpace()
            try? await Task.sleep(for: .milliseconds(400))
        }
        if case .error = await openSpace(id: "room") { model.problem = "The space didn't open. Is another app's space open?" }
        #else
        RoomJump.shared.reopen(model: model)
        #endif
    }

    @ViewBuilder private func section<Content: View>(_ title: String, note: String? = nil, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.title3.weight(.semibold))
            if let note { Text(note).font(.footnote).foregroundStyle(.secondary) }
            content()
        }
    }

    private func choice(title: String, detail: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.body.weight(.medium))
                    Text(detail).font(.footnote).foregroundStyle(.secondary).lineLimit(2)
                }
                Spacer()
                Image(systemName: selected ? "checkmark.circle.fill" : "circle").foregroundStyle(selected ? Color.accentColor : .secondary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.bordered)
        .buttonBorderShape(.roundedRectangle(radius: 14))
    }
}

extension View {
    /// The panel's background: the headset's glass, a Mac's window material.
    @ViewBuilder func panelGlass() -> some View {
        #if os(visionOS)
        glassBackgroundEffect()
        #else
        background(.regularMaterial, in: RoundedRectangle(cornerRadius: 22))
        #endif
    }
}

extension Font {
    static var robotWorldTitle: Font {
        #if os(visionOS)
        .extraLargeTitle2.bold()
        #else
        .largeTitle.bold()
        #endif
    }
}

/// Each hand's grip as the simulation sees it (WorldHands.State): what a pinch would do now, or what it's holding. A hand with nothing near says nothing.
/// "A pinch takes it" answers the commonest question, why a pinch didn't catch: it only catches within 11 cm.
struct GripLine: View {
    let grip: [String]
    var compact = false

    var body: some View {
        let hands = grip.enumerated().compactMap { i, g -> (String, String, Color, String)? in
            let side = i == 0 ? "Left" : "Right"
            switch g {
            case "near": return compact ? nil : (side, "near something", .secondary, "hand.raised")
            case "grabbable": return (side, "a pinch takes it", .accentColor, "hand.pinch")
            case "holding": return (side, "holding", .green, "hand.pinch.fill")
            case "slipping": return (side, "slipping", .orange, "exclamationmark.triangle.fill")
            case "lost": return (side, "dropped it", .orange, "arrow.down.circle")
            default: return nil
            }
        }
        if !hands.isEmpty {
            HStack(spacing: 12) {
                ForEach(hands, id: \.0) { h in
                    Label(compact ? h.1 : "\(h.0): \(h.1)", systemImage: h.3).foregroundStyle(h.2)
                }
            }
            .font(compact ? .caption : .callout)
            .lineLimit(1)
        }
    }
}

/// Observe bounded simulation recipes without giving them task-success scores.
struct SkillPlaybackCard: View {
    @Environment(AppModel.self) private var model
    @State private var importing = false
    @State private var browsingOnline = false

    var body: some View {
        @Bindable var m = model
        let s = model.stats.skill
        VStack(alignment: .leading, spacing: 8) {
            Text("Watch a robot try a movement recipe in the selected space.").font(.callout)
            Picker("Playbook", selection: $m.selectedSkill) {
                ForEach(model.skillPrograms) { Text($0.name).tag($0.name) }
            }
            Text("Prototype motions: not trained cleaning or linen-changing skills. Moves use simulation-world axes in metres (Z up), from the current hand positions.")
                .font(.caption).foregroundStyle(.secondary)
            Text("Grips use simulated attachment constraints. They do not prove a robot's fingers can grasp an object.")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                Button(s.name.isEmpty ? "Play" : "Replay") { model.playSkill() }
                    .buttonStyle(.borderedProminent)
                    .disabled(!model.canPlaySkill || s.running)
                Button("Stop") { model.loop?.requestSkillStop() }.disabled(model.loop == nil)
                Button("Import JSON…") { importing = true }
            }
            Button("Online Skills…", systemImage: "globe") { browsingOnline = true }
            if let source = model.importedSkillSources[model.selectedSkill] {
                Text(source).font(.caption2.monospaced()).textSelection(.enabled)
            }
            if !model.spaceOpen {
                Text("Choose a world and a robot, then Go. Use Go to… to place it near the work area before playing.").font(.caption)
            } else if model.tour || model.drawsSplat {
                Text("Choose a robot and mesh drawing to play a skill.").font(.caption)
            } else if model.game.active {
                Text("Finish or quit the shift before skill playback.").font(.caption)
            }
            if !s.name.isEmpty || s.phase != "Ready" {
                Text("\(s.phase) · \(s.name)").font(.callout.weight(.semibold))
                ProgressView(value: min(s.elapsed, s.duration), total: max(s.duration, 0.01))
                Text("Step \(min(s.step + 1, s.total))/\(s.total) · \(s.elapsed, specifier: "%.1f") / \(s.duration, specifier: "%.1f") s\(model.paused ? " · Paused" : "")")
                    .font(.caption.monospacedDigit())
                Text(s.detail).font(.caption).fixedSize(horizontal: false, vertical: true)
                Text("Wrist error: L \(model.stats.wristErrorCm[0], specifier: "%.1f") / R \(model.stats.wristErrorCm[1], specifier: "%.1f") cm · Grips: \(model.stats.grip.joined(separator: " / "))")
                    .font(.caption.monospacedDigit())
                Text("Balance help: \(model.assist ? "on" : "off") · \(model.stats.assistSeconds, specifier: "%.1f") s in this scene")
                    .font(.caption).foregroundStyle(model.assist ? .orange : .secondary)
            }
            Text("Pause freezes the simulation. Stop releases both hands, including while paused. Copy my arms or walking controls take over from playback.")
                .font(.caption).foregroundStyle(.secondary)
            if let error = model.skillProblem { Text(error).font(.caption).foregroundStyle(.red) }
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.json]) { result in
            switch result {
            case .success(let url): model.importSkill(from: url)
            case .failure(let error): model.skillProblem = error.localizedDescription
            }
        }
        .sheet(isPresented: $browsingOnline) { OnlineSkillsView().environment(model) }
    }
}

/// What the worlds are and what's invented in them, and whose robots, policies and code these are: short, with the full texts in the app's
/// G1Assets/LICENSES-assets.txt and each public world's world.json "source".
struct AboutText: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Robots simulated in MuJoCo, live on this device. Nothing here talks to a real robot.")
            Text("**The named apartments** are built from company floor plans: walls, doors and rooms to the plan's scale, each room's area checked against the plan's (most within a few per cent; a loft's sloping rooms are off by more). Furniture is generated at each piece's footprint and a typical height. What a plan doesn't show is invented, and each world's notes say what: wall cabinets, a fridge's place, a sink where none is drawn, pictures, heaters, ceilings fitted to the rooms' heights. The office floor is a scan, its cabinets regenerated. These worlds stay on this device.")
            Text("**The apartment**: the household simulator's flat, with NVIDIA SimReady furniture and appliances (CC-BY-4.0). **Eyeful lounge and playroom**: the Eyeful Tower dataset, Meta Platforms, Inc. (MIT). Xu et al., VR-NeRF: High-Fidelity Virtualized Walkable Spaces, SIGGRAPH Asia 2023.")
            Text("**Robots**: Unitree G1 and H1 from Google DeepMind's MuJoCo Menagerie and Unitree's Dex5-1 hands (BSD-3-Clause, Unitree); H1-2 and the H1 walking policies from Unitree's unitree_rl_gym (BSD-3-Clause); Booster T1 from MuJoCo Menagerie and Booster's booster_gym policy (Apache-2.0); the R1 AIR's body from Unitree's unitree_ros (BSD-3-Clause). **AgiBot X1**: its model, meshes and walking policy from AgiBot's agibot_x1_infer (Mulan PSL v2). Ours, not AgiBot's: its colours, its waist held still, collision shapes on its hands, extra inertia in its arm joints, a stride finished before it stands, and walking speeds kept inside what it was trained on.")
            Text("**Berkeley Humanoid Lite**: its walking policy from The Berkeley Humanoid Lite Project Developers' berkeley-humanoid-lite (MIT); its model and meshes are \"Berkeley Humanoid Lite Assets\" by the same developers (Yufeng Chi, Qiayuan Liao, Junfeng Long, Xiaoyu Huang, Sophia Shao, Borivoje Nikolic, Zhongyu Li, Koushil Sreenath; Hybrid Robotics, UC Berkeley), github.com/HybridRobotics/berkeley-humanoid-lite-assets, under CC BY-SA 4.0 (creativecommons.org/licenses/by-sa/4.0). Ours, changed: meshes welded and simplified, the base frame moved, collision boxes, colours; this adapted model, its meshes and render files are CC BY-SA 4.0 too.")
            Text("**Not settled**: the G1's balance and walking policies are NVIDIA's GR00T, whose repository states no licence; the R1 EDU's model and both R1s' walking policies, taken from Unitree's firmware, come from community sources, under no licence we've seen. Both are for our own devices only.")
            Text("**Code**: MuJoCo (Apache-2.0, Google DeepMind), libccd (BSD-3-Clause, Daniel Fiser), MetalSplatter (MIT, Sean Cier), spz-swift (MIT, Niantic Labs and Sean Cier). The robots' and the code's full licence texts are in the app, in G1Assets/LICENSES-assets.txt.")
        }
        .font(.footnote)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.top, 4)
    }
}
