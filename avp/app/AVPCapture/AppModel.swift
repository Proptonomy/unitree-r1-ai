import ARKit
import Foundation
import Observation
import SwiftUI

@MainActor
@Observable
final class AppModel {
    var macConnected = false
    var macName = ""
    var host = UserDefaults.standard.string(forKey: "host") ?? ""
    var note = "Open the capture space, then Record here or from the Mac."
    var recording = false
    var take = ""
    var handHz = 0.0
    var headHz = 0.0
    var spaceOpen = false
    var showHands = true

    let tracker = Tracker()
    let link = MacLink()
    let recorder = TakeRecorder()
    private let main = MainCamera()
    private let strap = StrapCamera()
    private var handCount = 0
    private var headCount = 0
    private var trackingTask: Task<Void, Never>?
    private var isSynthetic: Bool { !Tracker.handTrackingAvailable }

    var cameraSummary: String {
        if MainCamera.available { return "Main camera: licensed" }
        if StrapCamera.device != nil { return "USB camera connected" }
        return "No headset video (no licence, no USB camera): use the Mac's and phones' cameras"
    }

    init() {
        let rec = recorder, lnk = link
        tracker.emit = { packet in
            lnk.send(packet)
            rec.append(packet)
        }
        tracker.counted = { [weak self] kind in
            Task { @MainActor in
                if kind == .hand { self?.handCount += 1 } else { self?.headCount += 1 }
            }
        }
        tracker.note = { [weak self] msg in Task { @MainActor in self?.note = msg } }
        link.onState = { [weak self] connected, name in
            Task { @MainActor in self?.macConnected = connected; self?.macName = name }
        }
        link.onCommand = { [weak self] obj in
            let cmd = obj["cmd"] as? String, take = obj["take"] as? String
            Task { @MainActor in
                if cmd == "start" { self?.startRecording(take: take) }
                if cmd == "stop" { self?.stopRecording() }
            }
        }
        let synthetic = isSynthetic
        link.helloInfo = {
            ["app": "AVPCapture", "version": 1, "source": synthetic ? "synthetic" : "arkit",
             "main_camera": MainCamera.available, "usb_camera": StrapCamera.device != nil,
             "os": ProcessInfo.processInfo.operatingSystemVersionString]
        }
        link.start(manualHost: host)
        Task { await rateLoop() }
    }

    func applyHost() {
        UserDefaults.standard.set(host, forKey: "host")
        link.start(manualHost: host)
    }

    private func rateLoop() async {
        while true {
            try? await Task.sleep(for: .seconds(1))
            handHz = Double(handCount); headHz = Double(headCount)
            handCount = 0; headCount = 0
            let body: [String: Any] = ["recording": recording, "take": take, "hand_hz": handHz, "head_hz": headHz,
                                       "packets": recorder.packets, "space_open": spaceOpen]
            if let data = try? JSONSerialization.data(withJSONObject: body) {
                link.send(encode(Header(kind: .status, source: isSynthetic ? .synthetic : .arkit, t: CACurrentMediaTimeSeconds()), payload: data))
            }
        }
    }

    func trackingStarted() {
        spaceOpen = true
        guard trackingTask == nil else { return }
        let t = tracker
        trackingTask = Task.detached { await t.run() }
    }

    func trackingEnded() {
        spaceOpen = false
    }

    func startRecording(take name: String? = nil) {
        guard !recording else { return }
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        let take = name ?? f.string(from: Date())
        do {
            let dir = try recorder.start(take: take, meta: ["source": isSynthetic ? "synthetic" : "arkit",
                                                            "joints": Tracker.joints.map { String(describing: $0) }])
            self.take = take
            recording = true
            let onNote: @Sendable (String) -> Void = { [weak self] msg in Task { @MainActor in self?.note = msg } }
            main.start(directory: dir, note: onNote)
            strap.start(directory: dir, note: onNote)
        } catch {
            note = "Could not start: \(error)"
        }
    }

    func stopRecording() {
        guard recording else { return }
        recording = false
        recorder.stop()
        note = "Saved \(take): \(recorder.packets) packets"
        Task {
            await main.stop()
            await strap.stop()
        }
    }
}
