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

    /// The small-room setting: the real-object fade from this near (start) to gone (clear), in metres. nil: the shared safety's own (0.7 to 0.4).
    mutating func setNearFade(_ distances: (start: Float, clear: Float)?) {
        let base = SafetyConfig()
        let start = distances?.start ?? base.fadeStart, clear = distances?.clear ?? base.clearAt
        if roomGuard.safety.config.fadeStart != start || roomGuard.safety.config.clearAt != clear {
            roomGuard.safety.config.fadeStart = start
            roomGuard.safety.config.clearAt = clear
        }
    }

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
        guard appliedVersion != -1, version != appliedVersion else { return true }
        if last.moveNow || (fadedPastMove && last.multiplier < 0.3) { return true }
        teleport.begin(now: now)
        return false
    }

    mutating func applied(version: Int) { appliedVersion = version }

    /// Frames from a new simulation (another robot), numbered afresh: its first waits for a fade like any other change, unless nothing's been shown yet.
    mutating func newSource() { if appliedVersion != -1 { appliedVersion = Int.min } }
}

/// Whether the crown's portal (progressive) may be the style, or the room has to show everywhere (mixed). Fails open: anything less than the safety's full
/// go-ahead, or the person asking for their room, goes to mixed at once; back to progressive only after `holdSeconds` of an unbroken go-ahead.
/// What a progressive portal shows where the world is see-through (the room, or black) is unknown until a headset says, so it's never asked to.
struct ImmersionChooser {
    static let holdSeconds = 2.0
    private(set) var progressive = false
    private var clearSince: Double?

    /// guardOpacity: the safety's own opacity, before any teleport fade. wanted: the crown is on, the house shows, the room isn't asked for. Returns a reason when it changes.
    mutating func step(guardOpacity: Float, wanted: Bool, why: @autoclosure () -> String, now: Double) -> String? {
        guard wanted, guardOpacity >= 0.999 else {
            clearSince = nil
            if progressive {
                progressive = false
                return wanted ? "safety: \(why())" : why()
            }
            return nil
        }
        if clearSince == nil { clearSince = now }
        if !progressive, now - (clearSince ?? now) >= Self.holdSeconds {
            progressive = true
            return "the safety's been clear for \(Self.holdSeconds) s"
        }
        return nil
    }
}
