// The app's own network code on a Mac: a test of Wire.swift, MacLink.swift and TakeRecorder.swift over a real socket.
// Build and run: avp/app/fake_headset/run.sh [seconds] [host:port]. Sends synthetic hands, labelled as such.
import Foundation
import QuartzCore

let seconds = CommandLine.arguments.count > 1 ? Double(CommandLine.arguments[1]) ?? 5 : 5
let host = CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : nil
let link = MacLink()
let recorder = TakeRecorder()
TakeRecorder.root = FileManager.default.temporaryDirectory.appending(path: "avp-fake-\(ProcessInfo.processInfo.processIdentifier)")
final class State: @unchecked Sendable { var recording = false; var commands = [String]() }
let state = State()

link.helloInfo = { ["app": "fake_headset", "version": 1, "source": "synthetic"] }
link.onCommand = { obj in
    let cmd = obj["cmd"] as? String ?? ""
    state.commands.append(cmd)
    if cmd == "start" {
        _ = try? recorder.start(take: obj["take"] as? String ?? "take", meta: ["source": "synthetic"])
        state.recording = true
    } else if cmd == "stop" {
        recorder.stop()
        state.recording = false
    }
}
link.start(manualHost: host)

let start = CACurrentMediaTime()
var seq: UInt32 = 0
while CACurrentMediaTime() - start < seconds {
    let t = CACurrentMediaTime()
    let a = Float(t - start)
    for side: UInt8 in [0, 1] {
        var pose = [Float]()
        for j in 0..<jointCount {
            let s: Float = side == 0 ? -1 : 1
            pose += [s * 0.25 + 0.08 * cos(a) + Float(j) * 0.001, 1.15 + 0.08 * sin(a), -0.4, 0, 0, 0, 1]
        }
        var payload = Data()
        withUnsafeBytes(of: UInt32((1 << jointCount) - 1).littleEndian) { payload.append(contentsOf: $0) }
        payload.append(floatData(pose))
        seq += 1
        let packet = encode(Header(kind: .hand, source: .synthetic, side: side, tracked: 1, seq: seq, t: t), payload: payload)
        link.send(packet)
        recorder.append(packet)
    }
    seq += 1
    let head = encode(Header(kind: .head, source: .synthetic, tracked: 1, seq: seq, t: t), payload: floatData([0, 1.6, 0, 0, 0, 0, 1]))
    link.send(head)
    recorder.append(head)
    usleep(11_000)
}
if state.recording { recorder.stop() }
print("{\"sent\": \(seq), \"commands\": \(state.commands), \"file\": \"\(recorder.directory?.path ?? "")\"}")
