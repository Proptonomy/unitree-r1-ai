import Foundation

/// The app's home is ~/.cache/r1ai/avp_native/mac_home, not the person's: everything the shared code writes to "Documents" (recordings, the game's progress,
/// timing.jsonl, mujoco.log, g1house.log) then stays in this project's cache, off ~/Documents (which may sync to iCloud, and which macOS guards with a
/// permission prompt that held the simulation thread mid-write). If it isn't set, the app starts itself again with it, before anything has read the home.
enum MacHome {
    static var realHome: String { getpwuid(getuid()).map { String(cString: $0.pointee.pw_dir) } ?? NSHomeDirectory() }
    static var path: String { realHome + "/.cache/r1ai/avp_native/mac_home" }

    static func ensure() {
        let want = path
        if ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"] == want { return }
        try? FileManager.default.createDirectory(atPath: want + "/Documents", withIntermediateDirectories: true)
        setenv("CFFIXED_USER_HOME", want, 1)
        let args = CommandLine.arguments
        var argv: [UnsafeMutablePointer<CChar>?] = args.map { strdup($0) } + [nil]
        execv(Bundle.main.executablePath ?? args[0], &argv)
        // execv only returns on failure: carry on, AppModel's own paths still avoid ~/Documents
    }
}
