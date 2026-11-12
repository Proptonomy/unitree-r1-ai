import Foundation
import simd

/// What the panel asks of the simulation. The main thread writes, the simulation thread takes a copy each tick.
struct ControlState {
    var copyArms = false
    var mode = WalkMode.follow
    var facing = false
    var touch = true
    var shove = false       // one shot
    var wave = false        // one shot
    var comeHere = false    // one shot
    var sendTo: V3?         // one shot: a point in ARKit's world
    var view = PersonView.behind
    var assist = false      // an invisible hand on the pelvis past 14 deg of lean. What's recorded says how long it worked
    var shoveWith: V3?      // one shot, for checks: this force, for shoveSeconds
    var jump: (x: Double, y: Double, yaw: Double, floor: Double)?       // one shot: stand it there, the person with it
    var reanchor = false    // one shot: the person back with the robot, wherever it got to
    var startTask: String?  // one shot: from its spawn, the clock running, recording
    var stopTask = false    // one shot
    var startSkill: SkillProgram? // one shot: simulated playback, never a human demonstration
}

final class SimControls: @unchecked Sendable {
    private let lock = NSLock()
    private var state = ControlState()

    func change(_ body: (inout ControlState) -> Void) {
        lock.lock(); defer { lock.unlock() }
        body(&state)
    }

    /// The current state, one-shots cleared behind it.
    func take() -> ControlState {
        lock.lock(); defer { lock.unlock() }
        let now = state
        state.shove = false; state.wave = false; state.comeHere = false; state.sendTo = nil; state.shoveWith = nil; state.jump = nil; state.reanchor = false; state.startTask = nil; state.stopTask = false; state.startSkill = nil
        return now
    }
}

/// MuJoCo's world in the room. p_robotaxes = origin + R(yaw) p_mujoco, and robot axes are ARKit's by AR2R.
struct RoomFrame: Equatable {
    var origin: V3
    var yaw: Double

    func fromARKit(_ p: V3) -> V3 { rotz(-yaw) * (AR2R * p - origin) }
    /// The rotation and position that carry MuJoCo's world into ARKit's, for RealityKit's root entity.
    var toARKit: (rotation: M3, position: V3) { (AR2R.transpose * rotz(yaw), AR2R.transpose * origin) }
}
