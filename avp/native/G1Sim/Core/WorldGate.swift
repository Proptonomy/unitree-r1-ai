import Foundation

/// In a world, each display frame: how much of it may show, and whether the room's frame may change yet. No RealityKit or ARKit here, so `g1sim-check gate` runs this very code on the Mac.
/// The safety's word on the real room, times a short fade whenever the world has to move, which it only does once that fade has gone dark. A headset's comfort rule: the world never moves in view.
struct WorldGate {
    private(set) var roomGuard = RoomGuard()
    private var floorLocked = false
    private var teleport = TeleportFade()
    private var fadedPastMove = false
    private var last: (multiplier: Float, moveNow: Bool) = (1, false)
    private(set) var appliedVersion = -1

    mutating func beginFade(now: Double) { teleport.begin(now: now) }

    mutating func step(_ reading: RoomReading, wantsRoom: Bool, watchRoom: Bool, now: Double) -> (out: SafetyOutput, multiplier: Float, opacity: Float, moveNow: Bool) {
        let out = roomGuard.step(reading, wantsRoom: wantsRoom, watchRoom: watchRoom, now: now)
        if roomGuard.scanned, !floorLocked {
            roomGuard.lockFloor()
            floorLocked = true
        }
        let fade = teleport.step(now: now)
        if fade.moveNow { fadedPastMove = true }
        if !teleport.active { fadedPastMove = false }
        last = fade
        return (out, fade.multiplier, out.opacity * fade.multiplier, fade.moveNow)
    }

    /// A new version of the room's frame. The first is applied at once: nothing's on show yet. After that it waits for the dark, starting a fade if none is under way.
    mutating func mayApply(version: Int, now: Double) -> Bool {
        guard appliedVersion >= 0, version != appliedVersion else { return true }
        if last.moveNow || (fadedPastMove && last.multiplier < 0.3) { return true }
        teleport.begin(now: now)
        return false
    }

    mutating func applied(version: Int) { appliedVersion = version }
}
