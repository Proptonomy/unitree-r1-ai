// The app's own network and file code on a Mac: a test of Wire.swift, MacLink.swift, TakeRecorder.swift and Stats.swift over a real
// socket. Build and run: avp/app/fake_headset/run.sh [seconds] [host:port]. Sends synthetic hands, labelled as such.
//   AVP_FAKE_STOP_TRACKING_AT=<s>   hands and head stop then, hello and status go on, as when the headset comes off.
//   AVP_FAKE_DROP_COMMANDS=<n>      ignore the first n commands, as a network that lost them.
//   AVP_FAKE_TELEOP=1               the person's "Drive the robot" switch is on, until told off.
import Foundation
import QuartzCore
import simd

let seconds = CommandLine.arguments.count > 1 ? Double(CommandLine.arguments[1]) ?? 5 : 5
let host = CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : nil
let env = ProcessInfo.processInfo.environment
let stopTrackingAt = Double(env["AVP_FAKE_STOP_TRACKING_AT"] ?? "") ?? .infinity
let link = MacLink()
let recorder = TakeRecorder()
let view = LiveView()
let scene = SceneStore()
scene.populateSyntheticRoom()
TakeRecorder.root = FileManager.default.temporaryDirectory.appending(path: "avp-fake-\(ProcessInfo.processInfo.processIdentifier)")
final class State: @unchecked Sendable {
    let lock = NSLock()
    var recording = false
    var take = ""
    var commands = [String]()
    var dropCommands = Int(env["AVP_FAKE_DROP_COMMANDS"] ?? "") ?? 0
    var robots = 0
    var lastRobot = RobotPicture()
    var directories = [String]()
    var teleop = env["AVP_FAKE_TELEOP"] == "1"
    var teleopOffs = 0
    var robotViews = 0
    var lastViewPort = 0
    var walkMode = env["AVP_FAKE_WALK_MODE"] ?? "off"
    var stopSeq = Int(env["AVP_FAKE_STOP_SEQ"] ?? "") ?? 0
}
let state = State()

link.helloInfo = { ["app": "fake_headset", "version": 2, "source": "synthetic"] }
link.onCommand = { obj in
    let cmd = obj["cmd"] as? String ?? ""
    state.lock.withLock {
        if state.dropCommands > 0 { state.dropCommands -= 1; return }
        state.commands.append(cmd)
        if cmd == "teleop", obj["armed"] as? Bool == false {
            if state.teleop { state.teleopOffs += 1 }
            state.teleop = false
        }
        if cmd == "robot_view" {
            state.robotViews += 1
            state.lastViewPort = obj["port"] as? Int ?? 0
        }
        if cmd == "start" {
            let name = obj["take"] as? String ?? "take"
            if state.recording && name == state.take { return }     // as AppModel: a start that comes again is the same take
            if let dir = try? recorder.start(take: name, meta: ["source": "synthetic"]) { state.directories.append(dir.lastPathComponent) }
            state.recording = true
            state.take = name
        } else if cmd == "stop" {
            if state.recording {
                let dir = recorder.directory
                recorder.stop()
                if let dir { _ = try? scene.write(to: dir) }
            }
            state.recording = false
            state.take = ""
        }
    }
}
link.onRobot = { picture in
    state.lock.withLock { state.robots += 1; state.lastRobot = picture }
    view.robot(picture, now: CACurrentMediaTime())
}
link.start(manualHost: host)

func sendStatus() {
    let (recording, take, teleop, walkMode, stopSeq) = state.lock.withLock {
        (state.recording, state.take, state.teleop, state.walkMode, state.stopSeq)
    }
    let st = scene.stats()
    let now = CACurrentMediaTime()
    var body: [String: Any] = ["recording": recording, "take": take, "hand_hz": 90.0, "head_hz": 90.0, "packets": recorder.packets,
                               "space_open": true, "teleop": teleop, "walk_mode": teleop ? walkMode : "off",
                               "walk_cmd": (teleop && walkMode == "pad") ? [0.25, 0.0, 0.0] : [0.0, 0.0, 0.0],
                               "stop_seq": stopSeq, "mesh_anchors": st.anchors, "mesh_faces": st.faces, "mesh_classes": st.classes,
                               "left_seen": view.seenFraction(side: 0, now: now),
                               "right_seen": view.seenFraction(side: 1, now: now), "link_dropped": link.dropped]
    if let age = view.takeHandAgeMs() { body["hand_age_ms"] = age }
    if let data = try? JSONSerialization.data(withJSONObject: body) {
        let packet = encode(Header(kind: .status, source: .synthetic, t: now), payload: data)
        link.send(packet)
        if recording { recorder.append(packet) }
    }
}

let start = CACurrentMediaTime()
var seq: UInt32 = 0
var nextStatus = start
while CACurrentMediaTime() - start < seconds {
    let t = CACurrentMediaTime()
    if t >= nextStatus {
        nextStatus = t + 0.2
        sendStatus()
    }
    if t - start < stopTrackingAt {
        let a = Float(t - start)
        for side: UInt8 in [0, 1] {
            var pose = [Float]()
            for j in 0..<jointCount {
                let s: Float = side == 0 ? -1 : 1
                let back: Float = j == jointCount - 1 ? 0.09 : 0                        // forearmArm: a forearm to go on
                pose += [s * 0.25 + 0.08 * cos(a) + Float(j) * 0.001, 1.15 + 0.08 * sin(a), -0.4 + back, 0, 0, 0, 1]
            }
            var payload = Data()
            withUnsafeBytes(of: UInt32((1 << jointCount) - 1).littleEndian) { payload.append(contentsOf: $0) }
            payload.append(floatData(pose))
            seq += 1
            let packet = encode(Header(kind: .hand, source: .synthetic, side: side, tracked: 1, seq: seq, t: t), payload: payload)
            link.send(packet)
            recorder.append(packet)
            view.hand(side: Int(side), points: [], mask: 0, tracked: true, t: t, now: CACurrentMediaTime())
        }
        seq += 1
        let head = encode(Header(kind: .head, source: .synthetic, tracked: 1, seq: seq, t: t), payload: floatData([0, 1.6, 0, 0, 0, 0, 1]))
        link.send(head)
        recorder.append(head)
    }
    usleep(11_000)
}
state.lock.withLock { if state.recording { recorder.stop() } }

// The small pure parts, with known answers.
var w = SeenWindow(seconds: 5)
for i in 0..<100 { w.add(t: Double(i) * 0.1, seen: i < 50 || i >= 80) }     // hidden from 5.0 to 8.0
let stickFrom = SIMD3<Float>(0, 1, 0), stickTo = SIMD3<Float>(0, 1, 2)
let stick = stickPose(from: stickFrom, to: stickTo)
let tipOfStick = stick.mid + stick.rotation.act(SIMD3<Float>(0, stick.length / 2, 0))
let badRobots = [
    Data(encode(Header(kind: .robot), payload: Data([5]))),
    Data(encode(Header(kind: .robot), payload: Data([200, 0]))),
    Data(encode(Header(kind: .robot), payload: Data([1, 0, 9, 9] + [UInt8](repeating: 0, count: 12)))),     // a parent beyond the points
]
let sceneTmp = FileManager.default.temporaryDirectory.appending(path: "avp-scene-\(ProcessInfo.processInfo.processIdentifier)")
try? FileManager.default.createDirectory(at: sceneTmp, withIntermediateDirectories: true)
let sceneSummary = (try? scene.write(to: sceneTmp)) ?? [:]
try? FileManager.default.removeItem(at: sceneTmp)
let out: [String: Any] = [
    "sent": Int(seq), "commands": state.commands, "file": recorder.directory?.path ?? "", "directories": state.directories,
    "robots": state.robots, "robot_points": state.lastRobot.points.count, "robot_parents": state.lastRobot.parents,
    "robot_first": state.lastRobot.points.first.map { [Double($0.x), Double($0.y), Double($0.z)] } ?? [], "robot_active": state.lastRobot.active,
    "seen_fraction": w.fraction(now: 9.9) ?? -1, "longest_hidden": w.longestHidden(now: 9.9),
    "stick_length": Double(stick.length), "stick_tip_z": Double(tipOfStick.z), "stick_tip_y": Double(tipOfStick.y),
    "folder_traversal": TakeRecorder.folderName("../../etc/x y"), "folder_empty": TakeRecorder.folderName(""),
    "bad_robots_rejected": badRobots.filter { decodeRobot($0) == nil }.count, "bad_robots": badRobots.count,
    "packets_recorded": recorder.packets, "link_dropped": link.dropped, "teleop_offs": state.teleopOffs,
    "robot_views": state.robotViews, "last_view_port": state.lastViewPort,
    "scene_faces": sceneSummary["faces"] as? Int ?? 0, "scene_floor_y": sceneSummary["floor_y"] as? Double ?? 999,
]
print(String(data: try! JSONSerialization.data(withJSONObject: out), encoding: .utf8)!)
