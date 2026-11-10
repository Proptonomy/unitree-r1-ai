import SwiftUI

// The game's panel views, visionOS only (the Mac check doesn't compile this folder). They read GameDirector and call back; opening a world, choosing a robot,
// and the room safety stay with the app: `play` is how the menu asks for a shift, and the app opens the world and calls director.start once it's there.

/// Pick a shift: the tutorial first, then apartments in order, each with its levels and personal bests.
struct GameMenu: View {
    let director: GameDirector
    let worlds: [WorldInfo]
    /// In a world: show only this apartment, still locked or open by the same chain as the window's menu (worlds is every world, so the order is the same).
    var only: String? = nil
    let robots: [RobotDefinition]
    let reach: (String) -> [String: [String: String]]
    let built: (String, String) -> Bool          // robot, world
    @Binding var robot: String
    let play: (GameShift) -> Void
    let tutorial: () -> Void

    var body: some View {
        // the unlock chain runs over the apartments this robot can play, so no robot meets one it can't earn a star in; the others are named below, not dropped
        let order = ShiftPlanner.playOrder(worlds, robot: robot, reach: reach, built: { built(robot, $0) })
        let ids = order.map(\.id)
        let notHere = ShiftPlanner.apartments(worlds).filter { !ids.contains($0.id) && (only == nil || $0.id == only) }
        let p = director.progress
        // the open apartments and the next one to open; the rest only counted, not a wall of locks before anyone has played
        let isOpen = { (id: String) in p.unlocked(world: id, level: .standard, order: ids) }
        let nextLocked = order.first { !isOpen($0.id) }?.id
        let shown = only.map { id in order.filter { $0.id == id } } ?? order.filter { isOpen($0.id) || $0.id == nextLocked }
        let hidden = only == nil ? order.count - shown.count : 0
        VStack(alignment: .leading, spacing: 14) {
            Text("Do the chores with the robot. Each one you finish is scored by the physics alone, and every attempt is recorded to teach robots.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Button(p.tutorialDone ? "Tutorial again" : "Start here: the 1-minute tutorial", systemImage: "graduationcap") { tutorial() }
                    .buttonStyle(.borderedProminent)
                if p.shiftsPlayed > 0 { Text("\(p.shiftsPlayed) shifts, \(p.choresDone) chores done").font(.caption).foregroundStyle(.secondary) }
            }
            Picker("Robot", selection: $robot) {
                ForEach(robots.filter { !$0.isMime }, id: \.id) { Text($0.name).tag($0.id) }
            }
            .pickerStyle(.menu)
            if GameProgress.challengeRobots.contains(robot) {
                Text("Hard mode: a small robot with fists for hands, no crouch, and it falls more easily. Its scores are kept apart.").font(.caption).foregroundStyle(.orange)
            }
            ForEach(shown) { w in
                let open = isOpen(w.id)
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Image(systemName: open ? "house.fill" : "lock.fill")
                        Text(w.name).font(.headline)
                        Spacer()
                        Text(String(repeating: "★", count: p.stars(world: w.id, atLeast: .standard)) + String(repeating: "☆", count: 3 - p.stars(world: w.id, atLeast: .standard)))
                            .foregroundStyle(.yellow)
                    }
                    if !open {
                        Text(ids.firstIndex(of: w.id).map { $0 == 0 ? "Do the tutorial to open this one." : "Get a star in \(order[$0 - 1].name) to open this one." } ?? "").font(.caption).foregroundStyle(.secondary)
                    } else if !built(robot, w.id) {
                        Text("This robot isn't built for this apartment.").font(.caption).foregroundStyle(.orange)
                    } else if !p.robotUnlocked(robot, world: w.id) {
                        Text("Two stars here to play it with this robot.").font(.caption).foregroundStyle(.secondary)
                    } else {
                        HStack {
                            ForEach(ShiftLevel.allCases, id: \.self) { level in
                                if let shift = ShiftPlanner.shift(world: w, robot: robot, level: level, reach: reach(w.id)) {
                                    let can = p.unlocked(world: w.id, level: level, order: ids)
                                    Button {
                                        play(shift)
                                    } label: {
                                        VStack(spacing: 2) {
                                            Text(level.title).font(.callout.weight(.semibold))
                                            Text("\(shift.chores.count) chores, \(Int((shift.totalSeconds / 60).rounded(.up))) min").font(.caption2)
                                            if let best = p.best(shift) { Text("Best \(best.points)").font(.caption2.monospacedDigit()) }
                                        }
                                    }
                                    .disabled(!can)
                                } else if level == .standard {
                                    Text("Too few chores this robot can reach here.").font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }
                .padding(10)
                .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
            }
            if hidden > 0 {
                Text("\(hidden) more apartment\(hidden == 1 ? "" : "s") open as you earn stars.").font(.callout).foregroundStyle(.secondary)
            }
            if !notHere.isEmpty {
                let why = { (w: WorldInfo) in built(robot, w.id) ? "too few chores it can reach" : "not built for it" }
                Text(only != nil ? "No shift here with this robot: \(why(notHere[0]))."
                     : order.isEmpty ? "This robot can't reach the chores yet. Pick another robot to play a shift."
                     : "Not with this robot: " + notHere.map { "\($0.name) (\(why($0)))" }.joined(separator: ", ") + ".")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// While playing: the chore, the clock, the score, the last thing that happened. Big enough to read at a glance.
struct GameHUD: View {
    let director: GameDirector
    let quit: () -> Void
    let skipStep: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let t = director.tutorial, let step = t.step {
                Text("Tutorial · \(t.number(step)) of \(t.steps.count): \(step.title)").font(.headline)
                Text(t.line(step)).font(.title3).fixedSize(horizontal: false, vertical: true)
                HStack {
                    ForEach(t.steps, id: \.self) { s in
                        Image(systemName: t.passed.contains(s) ? "checkmark.circle.fill" : t.skipped.contains(s) ? "minus.circle" : s == step ? "circle.dotted" : "circle")
                            .foregroundStyle(t.passed.contains(s) ? .green : .secondary)
                    }
                    Spacer()
                    Button("Skip") { skipStep() }
                    Button("Stop") { quit() }
                }
            } else if let r = director.run {
                let s = director.signals ?? GameDirector.idleSignals
                HStack(alignment: .firstTextBaseline) {
                    Text(r.chore?.title ?? "Shift").font(.headline).lineLimit(2)
                    Spacer()
                    Text("\(r.total)").font(.title.monospacedDigit().weight(.bold))
                }
                if let left = r.timeLeft(s) {
                    Text(clock(left)).font(.largeTitle.monospacedDigit().weight(.bold)).foregroundStyle(left < 10 ? .orange : .primary)
                    if s.needed > 0 { ProgressView(value: Double(s.counted), total: Double(max(s.needed, 1))) }
                }
                HStack(spacing: 6) {
                    ForEach(Array(r.shift.chores.enumerated()), id: \.offset) { i, _ in
                        let res = i < r.results.count ? r.results[i] : nil
                        Image(systemName: res.map { $0.done ? "checkmark.seal.fill" : "xmark.seal" } ?? (i == r.index ? "circle.inset.filled" : "circle"))
                            .foregroundStyle(res.map { $0.done ? Color.green : Color.orange } ?? .secondary)
                    }
                    Spacer()
                    Button("End shift") { quit() }
                }
                Text(director.caption).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(12)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 14))
    }
}

/// After a shift: each chore with its points, the stars, a personal best.
struct GameResult: View {
    let record: ShiftRecord
    let best: Bool
    let again: () -> Void
    let done: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Shift over").font(.title.bold())
                Spacer()
                Text(String(repeating: "★", count: record.stars) + String(repeating: "☆", count: 3 - record.stars)).font(.title).foregroundStyle(.yellow)
            }
            Text("\(record.total) points" + (best ? "  ·  personal best" : "")).font(.title2.monospacedDigit().weight(.semibold))
            ForEach(Array(record.results.enumerated()), id: \.offset) { _, r in
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Image(systemName: r.done ? "checkmark.seal.fill" : "xmark.seal").foregroundStyle(r.done ? .green : .orange)
                        Text(r.title).font(.headline)
                        Spacer()
                        Text("\(r.points)").font(.headline.monospacedDigit())
                    }
                    ForEach(GameScore.points(r).lines, id: \.label) { l in
                        Text("\(l.label)  +\(l.points)").font(.caption).foregroundStyle(.secondary)
                    }
                    if r.done == false {
                        Text(r.outcome == .fell ? "It fell." : r.outcome == .timeUp ? "Out of time." : "Not finished.").font(.caption).foregroundStyle(.orange)
                    }
                }
            }
            Text("Every chore was recorded for training.").font(.caption).foregroundStyle(.secondary)
            HStack {
                Button("Play again", action: again).buttonStyle(.borderedProminent)
                Button("Done", action: done)
            }
        }
        .padding(14)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }
}

private func clock(_ seconds: Double) -> String {
    let s = Int(seconds.rounded(.up))
    return String(format: "%d:%02d", s / 60, s % 60)
}
