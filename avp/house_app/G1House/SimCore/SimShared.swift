import Foundation
import simd

/// G1 Sim's stack, pinned: ArmIK, G1Robot, Mapper and Policy in this folder are avp/native/G1Sim/Core as of commit c324323, copied unchanged, and this file holds the few things this app
/// used from its Mirror, Walker and Controls. avp/native is being reworked into a general Robot World; when that settles, this app should take it from there and lose this folder.
let maxJointSpeed = 3.0, standHeight = 0.74, maxCrouch = 0.16, crouchRate = 0.15
typealias V2 = SIMD2<Double>

func wrapAngle(_ a: Double) -> Double { wrapAngleD(a) }

func fiveFingerPose(side: Int, closed: Double, curls: [Double]?) -> [Double] {
    let grip = handGrip(side: side)
    var out = [Double](repeating: 0, count: 20)
    for i in 0..<5 {
        let curl = curls?[i] ?? closed
        let amount = i <= 2 ? max(curl, closed) : curl      // thumb, index, middle close on each other in a pinch
        for k in 0..<4 { out[4 * i + k] = grip[4 * i + k] * amount }
    }
    return out
}

/// MuJoCo's defaults print to a console nobody sees here, and its error handler then exits: into the log first, so a crash leaves a reason. Set once, before anything else touches the engine.
let mujocoHandlersInstalled: Void = {
    mju_user_warning = { message in
        if let message { logMuJoCo("warning: " + String(cString: message)) }
    }
    mju_user_error = { message in      // must not return: the engine's code after a mju_error assumes it never gets there
        if let message { logMuJoCo("error: " + String(cString: message)) }
        abort()
    }
}()

func logMuJoCo(_ line: String) {
    NSLog("MuJoCo %@", line)
    guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
    let url = docs.appendingPathComponent("mujoco.log")
    let data = Data((line + "\n").utf8)
    if let h = try? FileHandle(forWritingTo: url) {
        _ = try? h.seekToEnd()
        h.write(data)
        try? h.close()
    } else {
        try? data.write(to: url)
    }
}

/// The engine's loader takes bytes; the file loader is in the XML layer this build leaves out. nil from MuJoCo means a wrong version or a bad file.
func loadMJB(_ url: URL) throws -> UnsafeMutablePointer<mjModel> {
    _ = mujocoHandlersInstalled
    let data = try Data(contentsOf: url)
    let model = data.withUnsafeBytes { mj_loadModelBuffer($0.baseAddress, mjtSize($0.count)) }
    guard let model else {
        throw NSError(domain: "MuJoCo", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(url.lastPathComponent) did not load in MuJoCo \(String(cString: mj_versionString()))"])
    }
    return model
}

/// MuJoCo's world in the room. p_robotaxes = origin + R(yaw) p_mujoco, and robot axes are ARKit's by AR2R.
struct RoomFrame: Equatable {
    var origin: V3
    var yaw: Double

    func fromARKit(_ p: V3) -> V3 { rotz(-yaw) * (AR2R * p - origin) }
    /// The rotation and position that carry MuJoCo's world into ARKit's, for RealityKit's root entity.
    var toARKit: (rotation: M3, position: V3) { (AR2R.transpose * rotz(yaw), AR2R.transpose * origin) }
}
