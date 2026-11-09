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
    private var count = 0
    var packets: Int { queue.sync { count } }

    /// Documents/takes in the app's container on the headset (a Mac test sets this to a temporary folder).
    nonisolated(unsafe) static var root = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appending(path: "takes")

    /// A take's name arrives over the network: it stays one plain folder name.
    static func folderName(_ take: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
        let clean = String(String.UnicodeScalarView(take.unicodeScalars.map { allowed.contains($0) ? $0 : "_" }))
        return clean.isEmpty ? "take" : String(clean.prefix(100))
    }

    /// Never over an earlier take: the same name again (an app restarted mid-take, then told to start) gets its own folder.
    static func freshFolder(_ safe: String) -> URL {
        var dir = root.appending(path: safe)
        var n = 2
        while FileManager.default.fileExists(atPath: dir.path) {
            dir = root.appending(path: "\(safe)-\(n)")
            n += 1
        }
        return dir
    }

    static var freeBytes: Int64 {
        let v = try? root.deletingLastPathComponent().resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return v?.volumeAvailableCapacityForImportantUsage ?? Int64.max
    }

    static var takeCount: Int {
        (try? FileManager.default.contentsOfDirectory(atPath: root.path).filter { !$0.hasPrefix(".") }.count) ?? 0
    }

    /// Good, bad: the person's verdict, in the take's meta.json.
    static func setOutcome(_ outcome: String, in dir: URL) {
        let file = dir.appending(path: "meta.json")
        guard let data = try? Data(contentsOf: file), var m = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        m["outcome"] = outcome
        try? JSONSerialization.data(withJSONObject: m, options: .prettyPrinted).write(to: file)
    }

    func start(take: String, meta: [String: Any]) throws -> URL {
        let safe = Self.folderName(take)
        try FileManager.default.createDirectory(at: Self.root, withIntermediateDirectories: true)
        let dir = Self.freshFolder(safe)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tracks = dir.appending(path: "tracks.avp")
        FileManager.default.createFile(atPath: tracks.path, contents: nil)
        let h = try FileHandle(forWritingTo: tracks)
        var m = meta
        m["take"] = dir.lastPathComponent
        m["started_device_s"] = CACurrentMediaTime()
        m["started_utc"] = ISO8601DateFormatter().string(from: Date())
        try JSONSerialization.data(withJSONObject: m, options: .prettyPrinted).write(to: dir.appending(path: "meta.json"))
        queue.sync { handle = h; directory = dir; count = 0; buffer.removeAll() }
        return dir
    }

    func append(_ packet: Data) {
        queue.async { [self] in
            guard handle != nil else { return }
            var n = UInt16(packet.count).littleEndian
            withUnsafeBytes(of: &n) { buffer.append(contentsOf: $0) }
            buffer.append(packet)
            count += 1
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
