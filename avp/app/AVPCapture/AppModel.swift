import ARKit
import Foundation
import Observation
import SwiftUI

@MainActor
@Observable
final class AppModel {
    /// What's being demonstrated, in the take's meta.json. A take started from the Mac gets the Mac's instead.
    static let tasks = [
        "case_swap (short-side hotel)",
        "case_swap (long-side)",
        "case_on (short-side hotel)",
        "case_on (long-side)",
        "case_off",
        "duvet cover swap",
        "room scan",
        "other",
    ]
    static let walkModes = ["off", "pad", "steps"]

    var macConnected = false
    var macName = ""
    var host = UserDefaults.standard.string(forKey: "host") ?? ""
    var note = "Open the capture space, then Record, Scan Room, or Drive Robot."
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
    var showSimTwin = true
    var showRobotCamera = true {
        didSet { syncRobotFeed() }
    }
    var recordSceneMesh = true
    var sceneStats = SceneStats()

    /// Deadman arming switch for live robot teleop (`r1_teleop.py --live`). Never persists across launches or space closes.
    var teleopArmed = false
    var walkMode = "off"
    var walkCmd: [Double] = [0.0, 0.0, 0.0]
    private(set) var stopSeq = 0
    private var walkExpireTask: Task<Void, Never>?

    var task = UserDefaults.standard.string(forKey: "task").flatMap { AppModel.tasks.contains($0) ? $0 : nil } ?? AppModel.tasks[2] {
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
    let robotFeed = RobotFeed()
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
        if MainCamera.available { return "Main stereo cameras: licensed + 3D room mesh" }
        if StrapCamera.device != nil { return "USB strap camera connected + 3D room mesh" }
        return "3D room mesh + 27-joint hands active (add Enterprise.license or USB strap for ego RGB)"
    }

    init() {
        let rec = recorder, lnk = link, lv = tracker.live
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
        link.onRobot = { picture in
            lv.robot(picture, now: CACurrentMediaTimeSeconds())
        }
        link.onState = { [weak self] connected, name in
            Task { @MainActor in
                guard let self else { return }
                let lost = self.macConnected && !connected
                self.macConnected = connected
                self.macName = name
                if lost, self.teleopArmed {
                    self.disarmTeleop(reason: "Mac link lost: robot disarmed")
                }
            }
        }
        link.onCommand = { [weak self] obj in
            let cmd = obj["cmd"] as? String
            let take = obj["take"] as? String
            let armed = obj["armed"] as? Bool
            let viewPort = obj["port"] as? Int
            let viewHost = obj["host"] as? String
            let backend = obj["backend"] as? String
            let mode = obj["mode"] as? String
            let battery = (obj["battery"] as? Int) ?? (obj["battery"] as? Double).flatMap { $0.isFinite ? Int($0.rounded()) : nil }
            let tilt = obj["tilt_deg"] as? Double
            let armsAct = obj["arms_active"] as? Bool
            let walkAct = obj["walk_active"] as? Bool
            Task { @MainActor in
                guard let self else { return }
                switch cmd {
                case "start":
                    self.macStart(take: take)
                case "stop":
                    self.macStop()
                case "scan":
                    self.saveRoomScan()
                case "teleop":
                    if armed == false, self.teleopArmed {
                        self.disarmTeleop(reason: "Disarmed by Mac safety monitor")
                    }
                case "robot_view":
                    var meta = [String: Any]()
                    if let backend { meta["backend"] = backend }
                    if let mode { meta["mode"] = mode }
                    if let battery { meta["battery"] = battery }
                    if let tilt { meta["tilt_deg"] = tilt }
                    if let armsAct { meta["arms_active"] = armsAct }
                    if let walkAct { meta["walk_active"] = walkAct }
                    let resolved = (viewHost?.isEmpty == false ? viewHost! : self.link.peerHost)
                    if let viewPort, viewPort > 0 {
                        self.robotFeed.configure(host: resolved, port: viewPort, meta: meta)
                        self.syncRobotFeed()
                    } else {
                        self.robotFeed.applyTelemetry(meta)
                    }
                default:
                    break
                }
            }
        }
        let synthetic = isSynthetic
        link.helloInfo = {
            ["app": "AVPCapture", "version": 3, "source": synthetic ? "synthetic" : "arkit",
             "main_camera": MainCamera.available, "usb_camera": StrapCamera.device != nil,
             "scene_mesh": true, "teleop_hud": true,
             "os": ProcessInfo.processInfo.operatingSystemVersionString]
        }
        link.start(manualHost: host)
        Task { await rateLoop() }
    }

    func applyHost() {
        UserDefaults.standard.set(host, forKey: "host")
        link.start(manualHost: host)
    }

    func setTeleopArmed(_ want: Bool) {
        if !want {
            disarmTeleop(reason: "Robot disarmed")
            return
        }
        guard spaceOpen else {
            teleopArmed = false
            note = "Open the capture space before arming robot drive."
            return
        }
        guard macConnected else {
            teleopArmed = false
            note = "Connect to the Mac (r1_teleop.py --live) before arming robot drive."
            return
        }
        teleopArmed = true
        walkCmd = [0.0, 0.0, 0.0]
        note = "Robot ARMED — keep hands in view; tap STOP anytime."
        sendStatus()
    }

    func disarmTeleop(reason: String) {
        walkExpireTask?.cancel()
        walkExpireTask = nil
        teleopArmed = false
        walkCmd = [0.0, 0.0, 0.0]
        note = reason
        sendStatus()
    }

    func setWalkMode(_ mode: String) {
        guard Self.walkModes.contains(mode) else { return }
        walkMode = mode
        walkExpireTask?.cancel()
        walkExpireTask = nil
        walkCmd = [0.0, 0.0, 0.0]
        sendStatus()
    }

    /// Bounded 0.65 s walk step from the headset's floating pad. Never continuous: auto-zeroes if not tapped again.
    func pulseWalk(vx: Double, vy: Double, wz: Double) {
        guard teleopArmed, spaceOpen, macConnected else {
            note = "Arm 'Drive Robot' first to send walk commands."
            return
        }
        if walkMode != "pad" { walkMode = "pad" }
        walkCmd = [vx, vy, wz]
        sendStatus()
        walkExpireTask?.cancel()
        walkExpireTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(650))
            guard let self, !Task.isCancelled else { return }
            self.walkCmd = [0.0, 0.0, 0.0]
            self.sendStatus()
        }
    }

    func stopWalkPad() {
        walkExpireTask?.cancel()
        walkExpireTask = nil
        walkCmd = [0.0, 0.0, 0.0]
        sendStatus()
    }

    /// Immediate STOP: disarms teleop, zeroes walk, increments stop_seq, and bursts 3 UDP status frames so packet loss cannot hide it.
    func triggerEmergencyStop() {
        walkExpireTask?.cancel()
        walkExpireTask = nil
        stopSeq += 1
        teleopArmed = false
        walkCmd = [0.0, 0.0, 0.0]
        note = "STOP sent (#\(stopSeq)) — robot disarmed."
        sendStatus()
        Task { [weak self] in
            for _ in 0..<2 {
                try? await Task.sleep(for: .milliseconds(35))
                self?.sendStatus()
            }
        }
    }

    private func syncRobotFeed() {
        if spaceOpen && showRobotCamera && robotFeed.available {
            robotFeed.start()
        } else {
            robotFeed.stop()
        }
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
            sceneStats = tracker.scene.stats()
            sendStatus()
        }
    }

    /// Once a second, and at once when something the Mac waits on changes. In the take's file too, so a take carries its own numbers.
    func sendStatus() {
        let activeTeleop = teleopArmed && spaceOpen && macConnected
        var body: [String: Any] = ["recording": recording, "take": take, "hand_hz": handHz, "head_hz": headHz,
                                   "packets": recorder.packets, "space_open": spaceOpen, "teleop": activeTeleop,
                                   "walk_mode": activeTeleop ? walkMode : "off",
                                   "walk_cmd": activeTeleop ? walkCmd : [0.0, 0.0, 0.0],
                                   "stop_seq": stopSeq,
                                   "mesh_anchors": sceneStats.anchors, "mesh_faces": sceneStats.faces,
                                   "mesh_classes": sceneStats.classes,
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
        syncRobotFeed()
        sendStatus()
    }

    func trackingEnded() {
        spaceOpen = false
        trackingTask?.cancel()
        trackingTask = nil
        walkExpireTask?.cancel()
        walkExpireTask = nil
        teleopArmed = false
        walkCmd = [0.0, 0.0, 0.0]
        syncRobotFeed()
        if recording {
            stopRecording()
            note = "The capture space closed: \(note)"
        }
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
        let opening: String = if task.contains("long-side") {
            "long_side"
        } else if task.contains("short-side") {
            "short_side"
        } else {
            "unspecified"
        }
        do {
            let dir = try recorder.start(take: requested, meta: ["source": isSynthetic ? "synthetic" : "arkit",
                                                                 "task_text": task,
                                                                 "pillowcase_opening": opening,
                                                                 "started_by": name == nil ? "headset" : "mac",
                                                                 "record_scene_mesh": recordSceneMesh,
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
        let savedDir = recorder.directory
        let savedPackets = recorder.packets
        recorder.stop()
        var meshInfo = ""
        if recordSceneMesh, let dir = savedDir {
            if let summary = try? tracker.scene.write(to: dir), let faces = summary["faces"] as? Int {
                Self.mergeMeta(["scene_mesh_file": "scene.ply", "scene_faces": faces], in: dir)
                meshInfo = " + \(faces) room tris"
            }
        }
        sceneStats = tracker.scene.stats()
        takesOnHeadset = TakeRecorder.takeCount
        note = "Saved \(savedDir?.lastPathComponent ?? take): \(savedPackets) packets\(meshInfo)"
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

    /// Save the accumulated 3D ARKit room mesh (`scene.ply` + `scene.json`) into its own folder without needing a hand demo take.
    func saveRoomScan() {
        let stats = tracker.scene.stats()
        sceneStats = stats
        guard stats.faces > 0 else {
            note = "No 3D room mesh yet: open the capture space and look around the room first."
            return
        }
        guard TakeRecorder.freeBytes > Self.minFreeBytes else {
            note = "Under 0.5 GB free on the headset: fetch and delete takes first."
            return
        }
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        let safe = TakeRecorder.folderName("\(f.string(from: Date()))-scan")
        do {
            try FileManager.default.createDirectory(at: TakeRecorder.root, withIntermediateDirectories: true)
            let dir = TakeRecorder.freshFolder(safe)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let summary = try tracker.scene.write(to: dir) ?? [:]
            let meta: [String: Any] = [
                "take": dir.lastPathComponent,
                "kind": "room_scan",
                "source": isSynthetic ? "synthetic" : "arkit",
                "started_utc": ISO8601DateFormatter().string(from: Date()),
                "scene_mesh_file": "scene.ply",
                "scene_faces": summary["faces"] as? Int ?? stats.faces,
                "floor_y": summary["floor_y"] as Any,
            ]
            try JSONSerialization.data(withJSONObject: meta, options: .prettyPrinted).write(to: dir.appending(path: "meta.json"))
            takesOnHeadset = TakeRecorder.takeCount
            note = "Saved room scan \(dir.lastPathComponent): \(stats.faces) triangles (\(stats.classes.joined(separator: ", ")))"
            sendStatus()
        } catch {
            note = "Could not save room scan: \(error)"
        }
    }

    private static func mergeMeta(_ extra: [String: Any], in dir: URL) {
        let file = dir.appending(path: "meta.json")
        guard let data = try? Data(contentsOf: file),
              var m = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        for (k, v) in extra { m[k] = v }
        try? JSONSerialization.data(withJSONObject: m, options: .prettyPrinted).write(to: file, options: .atomic)
    }

    func verdict(_ outcome: String) {
        if let dir = recorder.directory { TakeRecorder.setOutcome(outcome, in: dir) }
        awaitingVerdict = false
        note = "Marked \(outcome)"
    }
}
