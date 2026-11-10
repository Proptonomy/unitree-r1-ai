import AppKit
import QuartzCore
import SwiftUI
import simd

/// For checks and screenshots without a person at the keyboard: with ROBOTWORLD_DRIVE=<file> set at launch (`open --env ROBOTWORLD_DRIVE=... \"Robot World.app\"`), the app reads one command per line appended
/// to that file and does what a person's keys and pointer would. Off otherwise. Writes what it did, and `state`, to <file>.log.
///     world <id> | robot <id> | task <id|none> | go | menu
///     hold <w|a|s|d|q|e|c|left|right|up|down> <seconds>     tap <h|x>
///     point <u> <v>   (0...1 across and down the world view)   aim <movable> [dz]   pinch <0|1>   reach <metres>   look <dyaw> <dpitch>   dbl
///     switch <robot> | start <task> | stop | reset | tutorial | shift <world> <level 0|1|2> | fold | unfold | view <inside|behind> | walk <follow|stay|send>
///     render <menu|game|about|panel> <png>   notes <png>   state
@MainActor
final class MacDriver {
    static let shared = MacDriver()
    private var file: URL?
    private var offset: UInt64 = 0
    private var holds: [UInt16: Double] = [:]
    weak var model: AppModel?

    func start(model: AppModel) {
        guard file == nil, let path = ProcessInfo.processInfo.environment["ROBOTWORLD_DRIVE"] else { return }
        self.model = model
        let url = URL(fileURLWithPath: path)
        if !FileManager.default.fileExists(atPath: path) { FileManager.default.createFile(atPath: path, contents: nil) }
        offset = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? UInt64) ?? 0
        file = url
        log("driver on, \(AppModel.documents.path)")
        Task { @MainActor in
            while true {
                poll()
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
    }

    private func log(_ s: String) {
        guard let file else { return }
        let url = file.appendingPathExtension("log")
        let line = Data((String(format: "%.2f ", CACurrentMediaTime()) + s + "\n").utf8)
        if let h = try? FileHandle(forWritingTo: url) { _ = try? h.seekToEnd(); h.write(line); try? h.close() } else { try? line.write(to: url) }
    }

    private func poll() {
        let now = CACurrentMediaTime()
        if let input = RoomJump.shared.input {
            for (k, until) in holds where now > until { input.keys.remove(k); holds[k] = nil }
        }
        guard let file, let h = try? FileHandle(forReadingFrom: file) else { return }
        defer { try? h.close() }
        try? h.seek(toOffset: offset)
        guard let data = try? h.readToEnd(), !data.isEmpty, let text = String(data: data, encoding: .utf8), let lastNL = text.lastIndex(of: "\n") else { return }
        let complete = text[...lastNL]
        offset += UInt64(complete.utf8.count)
        for line in complete.split(separator: "\n") { run(line.split(separator: " ").map(String.init)) }
    }

    private static let keys: [String: UInt16] = ["w": MacInput.w, "a": MacInput.a, "s": MacInput.s, "d": MacInput.d, "q": MacInput.q, "e": MacInput.e, "c": MacInput.c,
                                                 "left": MacInput.left, "right": MacInput.right, "up": MacInput.up, "down": MacInput.down]

    private func run(_ a: [String]) {
        guard let cmd = a.first, let model else { return }
        let input = RoomJump.shared.input, session = RoomJump.shared.session
        func num(_ i: Int) -> Double { a.count > i ? Double(a[i]) ?? 0 : 0 }
        switch cmd {
        case "world": model.worldID = a[1]; model.taskID = nil; model.viewChoice = a[1] == AssetLibrary.yourRoomID ? .behind : .inside
        case "robot": model.robotID = a[1]
        case "task": model.taskID = a[1] == "none" ? nil : a[1]
        case "go": RoomJump.shared.open(model: model)
        case "menu": RoomJump.shared.close(model: model)
        case "hold": if let k = Self.keys[a[1]], let input { input.keys.insert(k); holds[k] = CACurrentMediaTime() + num(2) }
        case "tap":
            if a[1] == "h" { session?.person.switchHand() }
            if a[1] == "x" { session?.person.dropHands(); input?.pointer = nil }
        case "point": if let input { input.pointer = CGPoint(x: num(1) * input.size.width, y: num(2) * input.size.height) }
        case "aim":
            // the pointer onto a movable's centre (top, plus dz metres): its MuJoCo position into the window's camera
            if let input, let session, let sim = session.sim, let f = session.loop?.currentFrame.frame {
                let at: V3 = SimTaskState(sim).position(a[1])
                let m: V3 = V3(at.x, at.y, at.z + (a.count > 2 ? num(2) : 0))
                let rot: M3 = f.toARKit.rotation, shift: V3 = f.toARKit.position
                let w: V3 = rot * m + shift
                let c: V3 = session.person.cameraPosition
                let local: V3 = session.person.orientation.inverse.act(w - c)
                let t: Double = tan(Double(session.camera.camera.fieldOfViewInDegrees) * .pi / 360)
                let aspect: Double = Double(input.size.width / input.size.height)
                if local.z < -0.01 {
                    let depth: Double = -local.z
                    let u: Double = 0.5 + local.x / depth / (t * aspect) / 2
                    let v: Double = 0.5 - local.y / depth / t / 2
                    input.pointer = CGPoint(x: u * Double(input.size.width), y: v * Double(input.size.height))
                    log(String(format: "aim %@ at %.2f %.2f", a[1], u, v))
                } else { log("aim: \(a[1]) is behind the camera") }
            }
        case "palm": session?.palmBack = num(1); session?.palmUp = num(2)
        case "pinch": input?.pinch = num(1) > 0
        case "reach": session?.person.setReach(num(1))
        case "look": session?.person.turn(yaw: num(1), pitch: num(2))
        case "dbl": if let input, let session, let ray = input.ray(fovDeg: session.camera.camera.fieldOfViewInDegrees) { session.tapped(ray: ray, model: model) }
        case "switch": RoomJump.shared.switchRobot(a[1], model: model)
        case "start": model.send { $0.startTask = a[1] }
        case "stop": model.send { $0.stopTask = true }
        case "reset": model.loop?.requestReset()
        case "tutorial": model.game.begin(.tutorial, now: CACurrentMediaTime())
        case "shift":
            if let w = model.worlds.first(where: { $0.id == a[1] }), let level = ShiftLevel.allCases.first(where: { "\($0.rawValue)" == a[2] }),
               let shift = ShiftPlanner.shift(world: w, robot: model.robotID, level: level, reach: model.library?.reach(world: w.id) ?? [:]) {
                model.game.begin(.shift(shift), now: CACurrentMediaTime())
            } else { log("no such shift") }
        case "fold": model.panelOpen = false
        case "unfold": model.panelOpen = true
        case "view": model.viewChoice = a[1] == "inside" ? .inside : .behind
        case "walk": model.walk = a[1] == "stay" ? .stay : a[1] == "send" ? .send : .follow
        case "render": render(a[1], to: a[2])
        case "notes": notes(to: a[1])
        case "state": state()
        default: log("unknown: \(a.joined(separator: " "))")
        }
        log("did: \(a.joined(separator: " "))")
    }

    private func state() {
        guard let model else { return }
        let s = model.stats
        var row: [String: Any] = ["headline": model.headline, "problem": model.problem ?? "", "note": model.note ?? "", "loading": model.loading, "open": model.spaceOpen,
                                  "task": s.taskID ?? "", "phase": "\(s.taskPhase)", "score": s.taskScore, "elapsed": s.taskElapsed, "counted": s.taskCounted, "needed": s.taskNeeded,
                                  "holding": s.holding.map { $0 ?? "" }, "grip": s.grip, "progress": s.taskProgress, "fell": s.fell, "falls": s.falls, "walking": s.walking, "seen": s.seen, "wrist_err_cm": s.wristErrorCm,
                                  "recording": s.recordingFolder ?? "", "status": model.status, "sim_s": s.simTime, "game_active": model.game.active, "bench_done": model.benchDone]
        if let p = RoomJump.shared.session?.person { row["person"] = [p.x, p.eye, p.z, p.yaw, p.pitch] }
        row["pointing"] = RoomJump.shared.session?.pointing ?? ""
        if let session = RoomJump.shared.session, let sim = session.sim {
            // read from the main thread while the simulation runs: numbers for a check, a tick apart at worst
            let b = sim.basePosition(); row["robot"] = [b.x, b.y, b.z, sim.robot.yaw(sim.d)]
            row["wrists"] = (0..<2).map { s -> [Double] in let w = sim.wristWorld(s); return [w.x, w.y, w.z] }
            if let f = session.loop?.currentFrame.frame {
                row["hand_targets"] = (0..<2).map { s -> [Double] in session.person.wrist(s).map { w in let m = f.fromARKit(w); return [m.x, m.y, m.z] } ?? [] }
                let e = f.fromARKit(session.person.eyePosition); row["eye_m"] = [e.x, e.y, e.z]
            }
            let st = SimTaskState(sim)
            for n in sim.worldInfo?.movables ?? [] { let p = st.position(n); row["at_" + n] = [p.x, p.y, p.z] }
        }
        if let data = try? JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]), let text = String(data: data, encoding: .utf8) { log("state " + text) }
    }

    /// The SwiftUI views on their own, offscreen, at their whole height: for reading a menu longer than the window.
    /// The menu's robot rows at the headset window's width (760, the menu's 32 of padding), each note as the menu draws it (footnote, two lines), twice:
    /// in this Mac's text sizes and in the headset's (body 17, footnote 13). Logs, per note and size, whether two lines cut it. PNG at <path>.
    private func notes(to path: String) {
        guard let model else { return }
        let width: CGFloat = 760 - 64
        func row(_ r: RobotDefinition, headset: Bool) -> some View {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(r.name).font(headset ? .system(size: 17, weight: .medium) : .body.weight(.medium))
                    Text(r.note).font(headset ? .system(size: 13) : .footnote).foregroundStyle(.secondary).lineLimit(2)
                }
                Spacer()
                Image(systemName: "circle").foregroundStyle(.secondary)
            }
            .padding(.horizontal, headset ? 20 : 12).padding(.vertical, 10)
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 14))
        }
        // cut or not: the note alone at the row's text width, two lines against as many as it takes
        func cut(_ r: RobotDefinition, headset: Bool) -> Bool {
            let textWidth = width - (headset ? 40 : 24) - 30
            func height(_ limit: Int?) -> CGFloat {
                let v = Text(r.note).font(headset ? .system(size: 13) : .footnote).lineLimit(limit).frame(width: textWidth, alignment: .leading).fixedSize(horizontal: false, vertical: true)
                let ir = ImageRenderer(content: v)
                ir.proposedSize = ProposedViewSize(width: textWidth, height: nil)
                return ir.cgImage.map { CGFloat($0.height) } ?? 0
            }
            return height(nil) > height(2) + 1
        }
        for r in model.robots { for h in [false, true] { log("note \(r.id) \(h ? "headset" : "mac") sizes: \(cut(r, headset: h) ? "CUT at two lines" : "fits in two lines")") } }
        let view = VStack(alignment: .leading, spacing: 18) {
            Text("Robot: this Mac's text sizes").font(.title3.weight(.semibold))
            ForEach(model.robots, id: \.id) { r in row(r, headset: false) }
            Text("Robot: the headset's text sizes (body 17, footnote 13)").font(.title3.weight(.semibold)).padding(.top, 12)
            ForEach(model.robots, id: \.id) { r in row(r, headset: true) }
        }
        .padding(32).frame(width: 760)
        let ir = ImageRenderer(content: view.background(Color(nsColor: .windowBackgroundColor)).environment(\.colorScheme, .dark))
        ir.scale = 2
        guard let cg = ir.cgImage, let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil) else { log("render failed"); return }
        CGImageDestinationAddImage(dest, cg, nil)
        CGImageDestinationFinalize(dest)
    }

    private func render(_ what: String, to path: String) {
        guard let model else { return }
        // game: the menu's "Or play a shift" section alone, as the menu draws it (the whole menu is a ScrollView, which ImageRenderer leaves blank)
        let game = VStack(alignment: .leading, spacing: 8) {
            Text("Or play a shift").font(.title3.weight(.semibold))
            GameMenu(director: model.game, worlds: model.worlds, robots: model.robots, reach: { model.library?.reach(world: $0) ?? [:] },
                     built: { model.built($0, in: $1) }, robot: .constant(model.robotID), play: { _ in }, tutorial: {})
        }
        let view: AnyView = what == "menu" ? AnyView(MenuView().environment(model).frame(width: 760))
            : what == "game" ? AnyView(game.padding(20).frame(width: 760))
            : what == "about" ? AnyView(AboutText().padding(20).frame(width: 700))
            : AnyView(SpacePanel().environment(model).frame(width: 410))
        let r = ImageRenderer(content: view.background(Color(nsColor: .windowBackgroundColor)).environment(\.colorScheme, .dark))
        r.scale = 2
        r.proposedSize = ProposedViewSize(width: what == "menu" || what == "game" ? 760 : what == "about" ? 700 : 410, height: nil)
        guard let cg = r.cgImage, let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil) else { log("render failed"); return }
        CGImageDestinationAddImage(dest, cg, nil)
        CGImageDestinationFinalize(dest)
    }
}
