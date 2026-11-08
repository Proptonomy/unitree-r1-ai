import Foundation
import QuartzCore

func CACurrentMediaTimeSeconds() -> Double { CACurrentMediaTime() }

/// The lossless copy: Documents/takes/<take>/tracks.avp, each packet prefixed with its u16 length, same bytes as the
/// wire. A Wi-Fi drop loses nothing here. Fetch with avp/app/fetch_takes.sh.
final class TakeRecorder: @unchecked Sendable {
    private let queue = DispatchQueue(label: "avp.take")
    private var handle: FileHandle?
    private var buffer = Data()
    private(set) var directory: URL?
    private(set) var packets = 0

    /// Documents/takes in the app's container on the headset (a Mac test sets this to a temporary folder).
    nonisolated(unsafe) static var root = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appending(path: "takes")

    func start(take: String, meta: [String: Any]) throws -> URL {
        let safe = take.replacingOccurrences(of: "/", with: "_")
        let dir = Self.root.appending(path: safe)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tracks = dir.appending(path: "tracks.avp")
        FileManager.default.createFile(atPath: tracks.path, contents: nil)
        let h = try FileHandle(forWritingTo: tracks)
        var m = meta
        m["take"] = safe
        m["started_device_s"] = CACurrentMediaTime()
        m["started_utc"] = ISO8601DateFormatter().string(from: Date())
        try JSONSerialization.data(withJSONObject: m, options: .prettyPrinted).write(to: dir.appending(path: "meta.json"))
        queue.sync { handle = h; directory = dir; packets = 0; buffer.removeAll() }
        return dir
    }

    func append(_ packet: Data) {
        queue.async { [self] in
            guard handle != nil else { return }
            var n = UInt16(packet.count).littleEndian
            withUnsafeBytes(of: &n) { buffer.append(contentsOf: $0) }
            buffer.append(packet)
            packets += 1
            if buffer.count > 64 * 1024 { flush() }
        }
    }

    private func flush() {
        guard let handle, !buffer.isEmpty else { return }
        try? handle.write(contentsOf: buffer)
        buffer.removeAll(keepingCapacity: true)
    }

    func stop() {
        queue.sync {
            flush()
            try? handle?.close()
            handle = nil
        }
    }
}
