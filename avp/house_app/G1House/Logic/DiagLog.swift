import Foundation
import QuartzCore

/// What the app did, in a file in its Documents: nobody can watch a headset from outside, and a house that doesn't appear says nothing by itself.
///     xcrun devicectl device copy from --device <udid> --domain-type appDataContainer --domain-identifier ai.proptonomy.g1house --source Documents/g1house.log --destination /tmp/g1house.log
/// New file per launch. Holds no picture or map of the room: reasons, counters and the head's position.
final class DiagLog: @unchecked Sendable {
    static let shared = DiagLog()
    private let lock = NSLock()
    private var handle: FileHandle?
    private let start = CACurrentMediaTime()

    private init() {
        guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let url = dir.appendingPathComponent("g1house.log")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try? FileHandle(forWritingTo: url)
    }

    func say(_ text: String) {
        let line = String(format: "%8.2f ", CACurrentMediaTime() - start) + text + "\n"
        lock.lock(); defer { lock.unlock() }
        try? handle?.write(contentsOf: Data(line.utf8))
    }
}
