import RealityKit
import SwiftUI

@main
struct AVPCaptureApp: App {
    @State private var model = AppModel()

    var body: some SwiftUI.Scene {
        WindowGroup {
            ContentView().environment(model)
        }
        .defaultSize(width: 560, height: 500)

        // Mixed, so the room stays visible: a person has to see the pillowcase. ARKit hand tracking only runs in an open space.
        ImmersiveSpace(id: "capture") {
            CaptureSpace().environment(model)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

struct CaptureSpace: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        RealityView { _ in }
            .upperLimbVisibility(.visible)
            .onAppear { model.trackingStarted() }
            .onDisappear { model.trackingEnded() }
    }
}

struct ContentView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace

    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 14) {
            Text("AVP Capture").font(.largeTitle.bold())
            HStack {
                Circle().fill(model.macConnected ? .green : .orange).frame(width: 12, height: 12)
                Text(model.macConnected ? "Mac: \(model.macName)" : "Looking for the Mac (avp/mac/receiver.py)…")
            }
            HStack {
                TextField("Mac address, empty = find by Bonjour", text: $m.host)
                    .textFieldStyle(.roundedBorder)
                Button("Use") { model.applyHost() }
            }
            Text("Hands \(Int(model.handHz)) Hz · head \(Int(model.headHz)) Hz").monospacedDigit()
            Text(model.cameraSummary).font(.footnote).foregroundStyle(.secondary)
            Text(model.note).font(.footnote)
            HStack(spacing: 12) {
                Button(model.spaceOpen ? "Close capture space" : "Open capture space") {
                    Task {
                        if model.spaceOpen {
                            await dismissSpace()
                        } else {
                            _ = await openSpace(id: "capture")
                        }
                    }
                }
                Button(model.recording ? "Stop" : "Record") {
                    if model.recording { model.stopRecording() } else { model.startRecording() }
                }
                .tint(model.recording ? .red : .accentColor)
                .disabled(!model.spaceOpen)
            }
            if model.recording {
                Text("Recording \(model.take)").foregroundStyle(.red).bold()
            }
        }
        .padding(30)
    }
}
