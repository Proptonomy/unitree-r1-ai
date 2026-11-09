import ARKit
import Foundation
import Observation
import SwiftUI

@MainActor
@Observable
final class AppModel {
    /// What's being demonstrated, in the take's meta.json. A take started from the Mac gets the Mac's instead.
    static let tasks = ["pillowcase off", "pillowcase on", "pillow placement", "other"]

    var macConnected = false
    var macName = ""
    var host = UserDefaults.standard.string(forKey: "host") ?? ""
    var note = "Open the capture space, then Record here or from the Mac."
    var recording = false
    var take = ""
    var handHz = 0.0
    var headHz = 0.0
    var leftSeen = 0.0
    var rightSeen = 0.0
    var leftHidden = 0.0
    var rightHidden = 0.0
    var handAgeMs: Double?
    var spaceOpen = false
    var showHands = true
    var showRobot = true
    var teleop = false
    var task = UserDefaults.standard.string(forKey: "task") ?? AppModel.tasks[1] {
        didSet { UserDefaults.standard.set(task, forKey: "task") }
    }
    var recordingSince: Date?
    var awaitingVerdict = false
    var takesOnHeadset = TakeRecorder.takeCount
    /// The Mac asked for a take while the space was closed: starts when the space opens.
    private var pendingTake: String?

    let tracker = Tracker()
    let link = MacLink()
    let recorder = TakeRecorder()
    /// New for each take: a stopped data provider can't run again, and each writes one file.
    private var main: MainCamera?
    private var strap: StrapCamera?
    private var handCount = 0
    private var headCount = 0
    private var trackingTask: Task<Void, Never>?
    private var isSynthetic: Bool { !Tracker.handTrackingAvailable }
    private static let minFreeBytes: Int64 = 500_000_000

    var live: LiveView { tracker.live }

    var cameraSummary: String {
        if MainCamera.available { return "Main camera: licensed" }
        if StrapCamera.device != nil { return "USB camera connected" }
        return "No headset video (no licence, no USB camera): use the Mac's and phones' cameras"
    }

    init() {
        let rec = recorder, lnk = link, view = tracker.live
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
        link.onNote = { [weak self] msg in Task { @MainActor in self?.note = msg } }
        link.onRobot = { picture in view.robot(picture, now: CACurrentMediaTimeSeconds()) }
        link.onState = { [weak self] connected, name in
            Task { @MainActor in
                self?.macConnected = connected
                self?.macName = name
                // Drive only works while the Mac listens. Coming back later must not find the switch still on.
                if !connected, self?.teleop == true { self?.teleop = false; self?.note = "Mac lost: Drive the robot turned off" }
            }
        }
        link.onCommand = { [weak self] obj in
            let cmd = obj["cmd"] as? String, take = obj["take"] as? String, armed = obj["armed"] as? Bool
            Task { @MainActor in
                if cmd == "start" { self?.macStart(take: take) }
                if cmd == "stop" { self?.macStop() }
                if cmd == "teleop", armed == false, self?.teleop == true {
                    self?.teleop = false
                    self?.note = "Tracking lost: Drive the robot turned off. Turn it on again to go on."
                    self?.sendStatus()
                }
            }
        }
        let synthetic = isSynthetic
        link.helloInfo = {
            ["app": "AVPCapture", "version": 2, "source": synthetic ? "synthetic" : "arkit",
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
            handHz = Double(handCount) / 2; headHz = Double(headCount)     // per hand: both hands count here
            handCount = 0; headCount = 0
            let now = CACurrentMediaTimeSeconds()
            leftSeen = live.seenFraction(side: 0, now: now)
            rightSeen = live.seenFraction(side: 1, now: now)
            leftHidden = live.longestHidden(side: 0, now: now)
            rightHidden = live.longestHidden(side: 1, now: now)
            handAgeMs = live.takeHandAgeMs() ?? handAgeMs
            sendStatus()
        }
    }

    /// Once a second, and at once when something the Mac waits on changes. In the take's file too, so a take carries its own numbers.
    func sendStatus() {
        var body: [String: Any] = ["recording": recording, "take": take, "hand_hz": handHz, "head_hz": headHz,
                                   "packets": recorder.packets, "space_open": spaceOpen, "teleop": teleop,
                                   "left_seen": leftSeen, "right_seen": rightSeen,
                                   "left_hidden_s": leftHidden, "right_hidden_s": rightHidden,
                                   "link_dropped": link.dropped, "free_gb": Double(TakeRecorder.freeBytes) / 1e9]
        if let handAgeMs { body["hand_age_ms"] = handAgeMs }
        guard let data = try? JSONSerialization.data(withJSONObject: body) else { return }
        let packet = encode(Header(kind: .status, source: isSynthetic ? .synthetic : .arkit, t: CACurrentMediaTimeSeconds()), payload: data)
        link.send(packet)
        if recording { recorder.append(packet) }
    }

    func trackingStarted() {
        spaceOpen = true
        trackingTask?.cancel()
        let t = tracker
        trackingTask = Task.detached { await t.run() }
        if let pending = pendingTake { pendingTake = nil; startRecording(take: pending) }
        sendStatus()
    }

    func trackingEnded() {
        spaceOpen = false
        teleop = false
        trackingTask?.cancel()
        trackingTask = nil
        if recording {
            stopRecording()
            note = "The capture space closed: \(note)"
        }
        sendStatus()
    }

    func setTeleop(_ on: Bool) {
        teleop = on && spaceOpen
        sendStatus()
    }

    private func macStart(take name: String?) {
        guard spaceOpen else {
            pendingTake = name
            note = "The Mac wants to record: open the capture space"
            return
        }
        startRecording(take: name)
    }

    private func macStop() {
        pendingTake = nil
        stopRecording()
    }

    func startRecording(take name: String? = nil) {
        // A start comes again until the Mac sees it: the same take running is the answer, not a new one.
        if recording {
            if let name, name != take { stopRecording() } else { return }
        }
        guard spaceOpen else { note = "Open the capture space first: no hands to record yet"; return }
        guard TakeRecorder.freeBytes > Self.minFreeBytes else {
            note = "Under 0.5 GB free on the headset: fetch and delete takes first. Not recording."
            return
        }
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        let requested = name ?? f.string(from: Date())
        do {
            let dir = try recorder.start(take: requested, meta: ["source": isSynthetic ? "synthetic" : "arkit",
                                                                 "task_text": task, "started_by": name == nil ? "headset" : "mac",
                                                                 "joints": Tracker.joints.map { String(describing: $0) }])
            take = requested
            recording = true
            recordingSince = Date()
            awaitingVerdict = false
            takesOnHeadset = TakeRecorder.takeCount
            let onNote: @Sendable (String) -> Void = { [weak self] msg in Task { @MainActor in self?.note = msg } }
            let cameraMain = MainCamera(), cameraStrap = StrapCamera()
            main = cameraMain
            strap = cameraStrap
            cameraMain.start(directory: dir, note: onNote)
            cameraStrap.start(directory: dir, note: onNote)
            note = "Recording \(dir.lastPathComponent)"
        } catch {
            note = "Could not start: \(error)"
        }
        sendStatus()
    }

    func stopRecording() {
        guard recording else { return }
        recording = false
        recordingSince = nil
        recorder.stop()
        note = "Saved \(recorder.directory?.lastPathComponent ?? take): \(recorder.packets) packets"
        awaitingVerdict = true
        take = ""
        sendStatus()
        let cameraMain = main, cameraStrap = strap
        main = nil
        strap = nil
        Task {
            await cameraMain?.stop()
            await cameraStrap?.stop()
        }
    }

    func verdict(_ outcome: String) {
        if let dir = recorder.directory { TakeRecorder.setOutcome(outcome, in: dir) }
        awaitingVerdict = false
        note = "Marked \(outcome)"
    }
}
