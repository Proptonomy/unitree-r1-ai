// R1 Depth: what the Unitree R1 sees, in metres, around you. Depth Pro 2 runs on the headset (Core ML) on the robot's
// camera, live from the bridge or from a bundled recording, and the result stands in the room at life size or on a
// table. The Digital Crown sweeps a distance dial through it: the slice at that distance glows, what lies beyond dims.
//
// visionOS gives apps the crown only as the immersion amount of a progressive immersive space (digitalCrownRotation is
// watchOS-only), so the dial is that amount: turning the crown up opens the robot's world wider and pushes the dial
// further out. The panel's slider sets the same dial.
//
// Opens as a plain window; the 3D space opens only from its button (an immersive space takes over the room).
import CoreGraphics
import RealityKit
import SwiftUI

@main
struct R1DepthApp: App {
    @State private var app = AppModel()
    @State private var style: ImmersionStyle = .progressive(AppModel.crownRange, initialAmount: AppModel.crownInitial)

    var body: some SwiftUI.Scene {
        WindowGroup(id: "panel") {
            PanelView().environment(app)
        }
        .defaultSize(width: 720, height: 900)

        ImmersiveSpace(id: "depth") {
            DepthSpace().environment(app)
        }
        .immersionStyle(selection: $style, in: .progressive(AppModel.crownRange, initialAmount: AppModel.crownInitial))
    }
}

@Observable
@MainActor
final class AppModel {
    static let crownRange: ClosedRange<Double> = 0.2...1.0
    static let crownInitial = 0.6
    static let probeMin: Float = 0.4, probeMax: Float = 12

    var source: SourceKind = .recording { didSet { if source != oldValue { restart() } } }
    var model: ModelChoice = .sANE { didSet { if model != oldValue { restart() } } }
    var view: ViewMode = .life { didSet { renderer?.setView(view) } }
    var beyond: Beyond = .dim { didSet { pushLook() } }
    var probe: Float = 2.2 { didSet { pushLook() } }
    var frozen = false { didSet { engine?.frozen = frozen } }
    var bridge: String = UserDefaults.standard.string(forKey: "bridge") ?? "http://Mathias-M5P.local:8765" {
        didSet { UserDefaults.standard.set(bridge, forKey: "bridge") }
    }
    var token: String = UserDefaults.standard.string(forKey: "token") ?? "" { didSet { UserDefaults.standard.set(token, forKey: "token") } }

    var status = "starting…"
    var stats = Stats()
    var preview: CGImage?
    var crownAmount: Double?
    var crownEvents = 0
    var spaceOpen = false
    var note: String?

    @ObservationIgnored let log = Log()
    @ObservationIgnored var engine: Engine?
    @ObservationIgnored var renderer: DepthRenderer?
    @ObservationIgnored private let slot = FrameSlot()

    init() {
        do {
            let e = try Engine(log: log)
            renderer = try DepthRenderer(width: e.cam.width, height: e.cam.height, gw: e.gw, gh: e.gh)
            let slot = slot
            e.onFrame = { [weak self] mf, st in
                if slot.put(mf, st) { Task { @MainActor in self?.drain() } }
            }
            e.onStatus = { [weak self] s in Task { @MainActor in self?.status = s } }
            engine = e
            log.write(["event": "launch", "os": ProcessInfo.processInfo.operatingSystemVersionString])
            pushLook()
            restart()
        } catch {
            status = "can't start: \(error.localizedDescription)"
        }
    }

    func restart() {
        engine?.start(source: source, model: model, bridge: bridge, token: token)
        log.write(["event": "start", "source": source.rawValue, "model": model.file])
    }

    private func pushLook() {
        engine?.look = Look(probe: probe, beyond: beyond)
        renderer?.setProbe(probe)
        if frozen { engine?.rebuild() }
    }

    /// The newest frame only: if the main thread is behind, older ones are skipped.
    private func drain() {
        guard let (mf, st) = slot.take() else { return }
        renderer?.apply(mf)
        stats = st
        preview = Self.image(mf.rgba, width: engine?.cam.width ?? 0, height: engine?.cam.height ?? 0)
    }

    // the crown: immersion amount in crownRange -> dial distance, logarithmic from 0.4 m to 12 m
    static func probe(fromCrown a: Double) -> Float {
        let t = Float((a - crownRange.lowerBound) / (crownRange.upperBound - crownRange.lowerBound))
        return probeMin * pow(probeMax / probeMin, min(max(t, 0), 1))
    }

    func crown(_ amount: Double?) {
        crownEvents += 1
        crownAmount = amount
        log.write(["event": "crown", "amount": amount ?? -1, "n": crownEvents])
        if let amount { probe = Self.probe(fromCrown: amount) }
    }

    func saveScan() {
        guard let engine else { return }
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("scan-\(f.string(from: Date())).ply")
        do {
            let n = try engine.savePLY(to: url)
            note = "saved \(url.lastPathComponent), \(n) points (build.sh fetch copies it to the Mac)"
            log.write(["event": "scan", "file": url.lastPathComponent, "points": n])
        } catch { note = "save failed: \(error.localizedDescription)" }
    }

    static func image(_ rgba: [UInt8], width: Int, height: Int) -> CGImage? {
        guard width > 0, rgba.count == width * height * 4, let p = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: p, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

/// One frame handed from the depth thread to the main actor.
final class FrameSlot: @unchecked Sendable {
    private let lock = NSLock()
    private var item: (MeshFrame, Stats)?
    /// true when the main actor needs waking (nothing was waiting yet)
    func put(_ f: MeshFrame, _ s: Stats) -> Bool { lock.withLock { let wake = item == nil; item = (f, s); return wake } }
    func take() -> (MeshFrame, Stats)? { lock.withLock { defer { item = nil }; return item } }
}

struct DepthSpace: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        RealityView { content, attachments in
            if let r = app.renderer { content.add(r.root) }
            if let a = attachments.entity(for: "dial") { app.renderer?.root.addChild(a) }
            if let a = attachments.entity(for: "path") { app.renderer?.root.addChild(a) }
        } update: { content, attachments in
            let r = app.renderer
            let s: Float = app.view == .table ? 5 : 1  // labels keep their size when the world shrinks
            if let a = attachments.entity(for: "dial") {
                a.position = [0, 0.35 * s / 1.6 + 0.05, -app.probe]
                a.scale = SIMD3(repeating: s)
            }
            if let a = attachments.entity(for: "path") {
                a.isEnabled = app.stats.nearest != nil
                a.position = [0, 0.12 * s, -(app.stats.nearest ?? 1)]
                a.scale = SIMD3(repeating: s * 0.8)
            }
            _ = r
        } attachments: {
            Attachment(id: "dial") {
                Text(String(format: "%.2f m", app.probe))
                    .font(.system(size: 34, weight: .bold, design: .rounded)).foregroundStyle(.cyan)
                    .padding(.horizontal, 14).padding(.vertical, 6).glassBackgroundEffect()
            }
            Attachment(id: "path") {
                Text(String(format: "%.1f m ahead", app.stats.nearest ?? 0))
                    .font(.system(size: 22, weight: .semibold, design: .rounded))
                    .foregroundStyle((app.stats.nearest ?? 9) < 0.8 ? .orange : .white)
                    .padding(.horizontal, 10).padding(.vertical, 4).glassBackgroundEffect()
            }
        }
        .onImmersionChange { _, new in app.crown(new.amount) }
        .onAppear { app.spaceOpen = true; app.log.write(["event": "space", "open": true]) }
        .onDisappear { app.spaceOpen = false; app.log.write(["event": "space", "open": false]) }
    }
}
