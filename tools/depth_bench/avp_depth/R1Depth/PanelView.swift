import SwiftUI

struct PanelView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var closeSpace
    @Environment(\.dismissWindow) private var dismissWindow

    var body: some View {
        @Bindable var app = app
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("R1 Depth").font(.largeTitle.bold())
                    Text("What the robot sees, in metres. Depth Pro 2 runs here on the headset; the floor in view sets the scale.")
                        .font(.callout).foregroundStyle(.secondary)
                }

                ZStack(alignment: .bottomLeading) {
                    if let img = app.preview {
                        Image(decorative: img, scale: 1).resizable().aspectRatio(518.0 / 336.0, contentMode: .fit)
                            .clipShape(RoundedRectangle(cornerRadius: 18))
                    } else {
                        RoundedRectangle(cornerRadius: 18).fill(.black.opacity(0.3)).aspectRatio(518.0 / 336.0, contentMode: .fit)
                            .overlay(ProgressView())
                    }
                    Text(app.status).font(.caption).padding(8).background(.black.opacity(0.45), in: Capsule()).padding(10)
                }

                HStack(spacing: 14) {
                    tile("Dial", String(format: "%.2f m", app.probe), .cyan)
                    tile("In the path", app.stats.nearest.map { String(format: "%.1f m", $0) } ?? "clear",
                         (app.stats.nearest ?? 9) < 0.8 ? .orange : .primary)
                    tile("Rate", String(format: "%.0f fps", app.stats.fps), .primary,
                         sub: String(format: "model %.0f ms · all %.0f ms", app.stats.modelMs, app.stats.totalMs))
                }
                Text(floorLine).font(.footnote).foregroundStyle(app.stats.floorSeen ? Color.secondary : Color.orange)

                HStack {
                    Button(app.spaceOpen ? "Leave 3D" : "Enter 3D") {
                        Task {
                            if app.spaceOpen { await closeSpace() } else {
                                switch await openSpace(id: "depth") {
                                case .opened: break
                                default: app.note = "the 3D space didn't open"
                                }
                            }
                        }
                    }
                    .buttonStyle(.borderedProminent).controlSize(.large)
                    Text("In 3D, turn the Digital Crown to sweep the dial: the slice at that distance glows, beyond it dims.")
                        .font(.footnote).foregroundStyle(.secondary)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Dial distance (the crown sets this too)").font(.headline)
                    Slider(value: Binding(get: { log(Double(app.probe)) }, set: { app.probe = Float(exp($0)) }),
                           in: log(Double(AppModel.probeMin))...log(Double(AppModel.probeMax)))
                    if app.crownEvents > 0 {
                        Text(String(format: "crown: %d readings, last amount %.2f", app.crownEvents, app.crownAmount ?? -1))
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }

                Picker("Source", selection: $app.source) { ForEach(SourceKind.allCases) { Text($0.rawValue).tag($0) } }
                    .pickerStyle(.segmented)
                if app.source == .robot {
                    VStack(alignment: .leading, spacing: 8) {
                        TextField("Bridge address, e.g. http://my-mac.local:8765", text: $app.bridge).textInputAutocapitalization(.never).autocorrectionDisabled()
                        SecureField("Bridge token", text: $app.token)
                        HStack {
                            Button("Connect") { app.restart() }
                            Text("Only reads the camera (GET /api/frame.jpg). Start the bridge with --host 0.0.0.0 and a token.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    .textFieldStyle(.roundedBorder)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Picker("Model", selection: $app.model) { ForEach(ModelChoice.allCases) { Text($0.rawValue).tag($0) } }
                    Text(app.model.blurb).font(.caption).foregroundStyle(.secondary)
                }
                HStack {
                    Picker("View", selection: $app.view) { ForEach(ViewMode.allCases) { Text($0.rawValue).tag($0) } }.pickerStyle(.segmented)
                    Picker("Beyond the dial", selection: $app.beyond) { ForEach(Beyond.allCases) { Text($0.rawValue).tag($0) } }.pickerStyle(.segmented)
                }
                HStack {
                    Toggle("Freeze", isOn: $app.frozen).toggleStyle(.button)
                    Button("Save scan (PLY)") { app.saveScan() }
                }
                if let n = app.note { Text(n).font(.caption).foregroundStyle(.secondary) }
                Text("Depth Pro 2: Apple research licence, not for commercial use. Orange: things in the robot's path (±35 cm) nearer than 0.8 m.")
                    .font(.caption2).foregroundStyle(.tertiary)
            }
            .padding(32)
        }
        #if targetEnvironment(simulator)
        // simulator screenshots only (build.sh sim): --open-space opens the 3D view, --table picks the tabletop view
        .task {
            let args = ProcessInfo.processInfo.arguments
            func arg(_ k: String) -> String? { args.firstIndex(of: k).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
            if args.contains("--table") { app.view = .table }
            if args.contains("--lift") { app.renderer?.root.position.y += 0.75; app.renderer?.root.position.z -= 0.3 }  // into the simulator camera's view
            if let b = arg("--robot") { app.bridge = b; app.token = arg("--token") ?? ""; app.source = .robot }
            if args.contains("--open-space") {
                try? await Task.sleep(for: .seconds(2))
                _ = await openSpace(id: "depth")
                if args.contains("--hide-panel") { try? await Task.sleep(for: .seconds(1)); dismissWindow(id: "panel") }
            }
        }
        #endif
    }

    private var floorLine: String {
        guard let s = app.stats.scale else { return "waiting for a floor in view to set the scale" }
        let inl = app.stats.inliers.map { String(format: "%.0f %%", $0 * 100) } ?? "–"
        return app.stats.floorSeen ? String(format: "floor scale ×%.2f (%@ of the floor fits)", s, inl)
            : String(format: "floor not clear in view (%@ fits): keeping ×%.2f", inl, s)
    }

    private func tile(_ title: String, _ value: String, _ color: Color, sub: String? = nil) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.system(size: 30, weight: .bold, design: .rounded)).foregroundStyle(color).monospacedDigit()
            if let sub { Text(sub).font(.caption2).foregroundStyle(.secondary) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14).background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }
}
