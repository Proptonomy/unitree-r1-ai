import SwiftUI

/// Milestone 2: proves MuJoCo runs here and how fast. The benchmark runs by itself on launch and writes Documents/bench.json (avp/native/build.sh report fetches it).
@main
struct G1SimApp: App {
    @State private var model = AppModel()

    var body: some SwiftUI.Scene {
        WindowGroup {
            VStack(alignment: .leading, spacing: 12) {
                Text("G1 Sim").font(.largeTitle.bold())
                Text(model.bench).font(.body).monospacedDigit()
            }
            .padding(32)
            .frame(width: 560)
            .task { await model.runBench() }
        }
        .defaultSize(width: 620, height: 360)
    }
}

@MainActor @Observable
final class AppModel {
    var bench = "Measuring…"

    func runBench() async {
        guard let assets = Bundle.main.url(forResource: "G1Assets", withExtension: nil) else {
            bench = "G1Assets is missing from the app"
            return
        }
        let result = await Task.detached(priority: .userInitiated) { () -> String in
            do {
                let report = try Bench.run(assets: assets)
                if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
                   let json = try? JSONEncoder().encode(report) {
                    try? json.write(to: docs.appendingPathComponent("bench.json"))
                }
                return report.text
            } catch {
                return "Failed: \(error.localizedDescription)"
            }
        }.value
        bench = result
    }
}
