import Foundation
import simd

/// Whether the house may hide the person's real room. Nothing here knows about RealityKit or ARKit, so all of it runs in `swift test` on a Mac:
/// nobody can walk this into a wall for us.
///
/// The rule is fail open: opacity is 0 (the real room, nothing drawn) unless every input is present, fresh and good. A missing input is a reason
/// to show the room, never a default that lets the house stay up.
struct SafetyConfig {
    /// Real surfaces, horizontally from the head's column: the house starts to fade here...
    var fadeStart: Float = 0.7
    /// ...and is gone here.
    var clearAt: Float = 0.4
    /// The distance is also taken this far ahead along the person's motion, at their speed. At a walk the reaction starts about 35 cm earlier.
    var lookAheadSeconds: Float = 0.25
    /// Metres per second, level. A brisk walk is about 1.5.
    var speedFadeStart: Float = 1.3
    var speedClearAt: Float = 2.0
    /// Backing up, where the eyes can't see: fade from this backward speed to clear at the next.
    var backwardFadeStart: Float = 0.35
    var backwardClearAt: Float = 0.85
    /// The share of the ground around the head ARKit has actually seen. Below the second, this is unknown ground and the room shows.
    var knownFadeStart: Float = 0.45
    var knownClearAt: Float = 0.25
    /// Reaction per second. Out fast enough to win against a walk through the 30 cm band; back in slowly, so nobody is lured on.
    var fadeOutPerSecond: Float = 6
    var fadeInPerSecond: Float = 0.8
    /// A head pose or a frame older than this means we no longer know where the person is.
    var maxPoseAge: Double = 0.25
    var maxFrameGap: Double = 0.5
    /// After a hard failure, the house stays away this long once all is well again.
    var holdAfterFailure: Double = 1.5
    /// Time constant of the speed estimate. Long enough to ignore head nods, short enough to catch a stride.
    var speedSmoothing: Float = 0.15
    /// Before anything hides the room: square metres ARKit must have seen, and directions out of 8 the head must have looked. A headset that already knows the room (12 m² in the first moment,
    /// on the real runs: ARKit keeps its map) needs no look round. What's next to the person is covered every frame anyway, by the unseen-ground fade.
    var scanArea: Float = 3
    var scanDirections: Int = 3
    var scanEnoughArea: Float = 8
}

/// Why the room is showing: said to the person in their own terms, and used by the tests.
enum RoomReason: Equatable, Sendable {
    /// Said on the panel while it's the reason, or part of it.
    var text: String {
        switch self {
        case .none: return ""
        case .userAsked: return "Showing your room, as you asked."
        case .permissionDenied: return "G1 House can't see your room, so it won't cover it. Allow Surroundings: Settings > Privacy & Security > Surroundings > G1 House."
        case .sensorsFailed: return "The room sensors have stopped, so the house stays away."
        case .trackingLost: return "Tracking lost: showing your room."
        case .scanning: return "Look around your room for a moment. The house appears when the headset has seen it."
        case .holding: return "Tracking's back. One moment."
        case .nearSomething: return "Something real is close to you."
        case .movingFast: return "Slow down: moving too fast."
        case .backingUp: return "You're moving where you aren't looking."
        case .unseenGround: return "The headset hasn't seen the floor here yet. Look down and around."
        case .notStarted: return "Starting the room sensors."
        }
    }

    case none
    case userAsked
    case permissionDenied
    case sensorsFailed
    case trackingLost
    case scanning
    case holding
    case nearSomething
    case movingFast
    case backingUp
    case unseenGround
    case notStarted
}

struct SafetyInput {
    var now: Double
    /// Sensors running, the space open.
    var sensorsRunning: Bool
    var permissionDenied: Bool = false
    var sensorsFailed: Bool = false
    var userWantsRoom: Bool = false
    /// The switch "Fade near real objects". Off: no look-round first, and neither real surfaces nor unseen ground fade the house. The speed, backing-up and lost-tracking fades stay.
    /// An app starts each launch with it on.
    var watchRoom: Bool = true
    /// False when ARKit says the head isn't fully tracked.
    var tracked: Bool
    /// World space, from ARKit; never moved by a teleport.
    var head: SIMD3<Float>?
    var headForward: SIMD3<Float>?
    /// When the pose was measured, on the same clock as `now`.
    var poseTime: Double
    /// Metres from a point on the ground plane (x, z) to the nearest real surface in the person's height band. Infinity if none is known.
    var clearance: (SIMD2<Float>) -> Float
    /// 0...1 of the ground around that point ARKit has seen.
    var knownGround: (SIMD2<Float>) -> Float
    /// Square metres of ground and surfaces seen so far.
    var scannedArea: Float
}

struct SafetyOutput: Equatable {
    var opacity: Float
    var target: Float
    var reason: RoomReason
    /// Fully clear. The app then disables the house, so a rounding error can't leave a ghost of it over a real obstacle.
    var hidden: Bool { opacity <= 0.001 }
}

struct SafetyController {
    var config = SafetyConfig()
    private(set) var opacity: Float = 0
    private(set) var velocity = SIMD2<Float>(repeating: 0)
    private(set) var scanned = false
    private var yawSeen: UInt8 = 0
    private var lastNow: Double?
    private var lastHead: SIMD2<Float>?
    private var holdUntil: Double = 0

    var speed: Float { simd_length(velocity) }
    var directionsSeen: Int { yawSeen.nonzeroBitCount }

    /// Ramp: 1 at or beyond `start`, 0 at or beyond `clear`, either way round.
    static func ramp(_ value: Float, start: Float, clear: Float) -> Float {
        guard value.isFinite else { return value == .infinity && start > clear ? 1 : 0 }
        return min(1, max(0, (value - clear) / (start - clear)))
    }

    mutating func step(_ input: SafetyInput) -> SafetyOutput {
        let gap = lastNow.map { input.now - $0 } ?? 0
        lastNow = input.now
        let dt = Float(max(0, gap))

        // Anything wrong with the data itself: the room, at once, not in a fifth of a second.
        var hard: RoomReason?
        if !input.sensorsRunning && !input.permissionDenied && !input.sensorsFailed { hard = .notStarted }
        if input.permissionDenied { hard = .permissionDenied }
        if input.sensorsFailed { hard = .sensorsFailed }
        let pose = usablePose(input)
        if hard == nil && pose == nil { hard = .trackingLost }
        if hard == nil && gap > config.maxFrameGap { hard = .trackingLost }

        if let hard {
            lastHead = nil
            velocity = .zero
            holdUntil = input.now + config.holdAfterFailure
            opacity = 0
            return SafetyOutput(opacity: 0, target: 0, reason: hard)
        }
        let (head, forward) = pose!

        // Speed from the real head only, so a teleport, which moves the house and not the person, doesn't look like running.
        let level = SIMD2(head.x, head.z)
        if let last = lastHead, dt > 0 {
            let raw = (level - last) / dt
            let a = min(1, dt / max(config.speedSmoothing, 0.001))
            velocity += (raw - velocity) * a
        }
        lastHead = level
        let look = simd_normalize(SIMD2(forward.x, forward.z))

        let angle = atan2(look.x, look.y)
        let bin = Int(((angle + .pi) / (2 * .pi) * 8).rounded(.down)) & 7
        yawSeen |= 1 << UInt8(bin)
        if !input.watchRoom { scanned = true }
        if !scanned && input.scannedArea >= config.scanArea && (yawSeen.nonzeroBitCount >= config.scanDirections || input.scannedArea >= config.scanEnoughArea) { scanned = true }

        var target: Float = 1
        var reason = RoomReason.none
        func consider(_ value: Float, _ why: RoomReason) {
            if value < target { target = value; reason = why }
        }
        if !scanned { consider(0, .scanning) }
        if input.userWantsRoom { consider(0, .userAsked) }
        if input.now < holdUntil { consider(0, .holding) }

        let ahead = level + velocity * config.lookAheadSeconds
        let near = min(input.clearance(level), input.clearance(ahead))
        // NaN from the map is not "far away".
        if input.watchRoom { consider(near.isNaN ? 0 : Self.ramp(near, start: config.fadeStart, clear: config.clearAt), .nearSomething) }
        consider(Self.ramp(speed, start: config.speedFadeStart, clear: config.speedClearAt), .movingFast)
        consider(Self.ramp(-simd_dot(velocity, look), start: config.backwardFadeStart, clear: config.backwardClearAt), .backingUp)
        let known = min(input.knownGround(level), input.knownGround(ahead))
        if input.watchRoom { consider(known.isNaN ? 0 : Self.ramp(known, start: config.knownFadeStart, clear: config.knownClearAt), .unseenGround) }

        if target < opacity {
            opacity = max(target, opacity - config.fadeOutPerSecond * dt)
        } else {
            opacity = min(target, opacity + config.fadeInPerSecond * dt)
        }
        return SafetyOutput(opacity: opacity, target: target, reason: reason)
    }

    private func usablePose(_ input: SafetyInput) -> (SIMD3<Float>, SIMD3<Float>)? {
        guard input.sensorsRunning, input.tracked, let head = input.head, let forward = input.headForward,
              input.now - input.poseTime <= config.maxPoseAge, input.now >= input.poseTime - config.maxPoseAge else { return nil }
        guard head.x.isFinite, head.y.isFinite, head.z.isFinite, forward.x.isFinite, forward.y.isFinite, forward.z.isFinite else { return nil }
        // Looking straight up or down there's no heading, and that's no reason to lose the room or keep it. Stand on the last one: the ramps only use it to tell backward from forward.
        var f = forward
        if simd_length(SIMD2(f.x, f.z)) < 0.05 { f = SIMD3(0, 0, -1) }
        return (head, f)
    }
}

/// The short fade for a teleport, on top of the safety opacity: out, move, in. It goes through the real room, which is the comfortable and safe thing to pass through.
struct TeleportFade {
    var outSeconds: Double = 0.15
    var inSeconds: Double = 0.3
    private var start: Double?
    private var moved = false

    var active: Bool { start != nil }

    mutating func begin(now: Double) {
        if start == nil { start = now; moved = false }
    }

    /// Multiplier for the opacity, and true once, at the moment the house should jump.
    mutating func step(now: Double) -> (multiplier: Float, moveNow: Bool) {
        guard let s = start else { return (1, false) }
        let t = now - s
        if t < outSeconds { return (Float(1 - t / outSeconds), false) }
        var jump = false
        if !moved { moved = true; jump = true }
        let back = t - outSeconds
        if back >= inSeconds { start = nil; return (1, jump) }
        return (Float(back / inSeconds), jump)
    }
}

/// Where the real floor is, in world space. The space's origin sits on the system's own estimate; ARKit's floor plane is better when there is one.
enum FloorEstimate {
    struct Plane { var y: Float; var area: Float }

    static func floorY(planes: [Plane], head: Float?) -> Float {
        // A plane an eye can plausibly stand above, large enough not to be a footstool: the lowest of those.
        let candidates = planes.filter { p in
            guard p.area >= 0.5, p.y.isFinite else { return false }
            guard let head else { return true }
            let h = head - p.y
            return h > 0.9 && h < 2.3
        }
        if let lowest = candidates.map(\.y).min() { return lowest }
        guard let head, head.isFinite else { return 0 }
        // The origin's floor, unless the head says that can't be right (seated, or the origin is off): eye height from the head.
        return (head > 1.0 && head < 2.2) ? 0 : head - 1.6
    }
}

extension FloorEstimate {
    /// Once standing in the house, the floor moves only for a better look at the same floor. Not by the head: someone crouching to look under a table must not sink the house.
    static func refined(current: Float, planes: [Plane]) -> Float {
        let same = planes.filter { $0.area >= 0.5 && $0.y.isFinite && abs($0.y - current) < 0.3 }
        return same.map(\.y).min() ?? current
    }
}

/// Where a level offset lies from someone looking along `forward`, in their terms.
enum Direction {
    static func words(offset: SIMD2<Float>, forward: SIMD3<Float>) -> String {
        var f = SIMD2(forward.x, forward.z)
        guard simd_length(f) > 0.05, simd_length(offset) > 0.001 else { return "beside you" }
        f = simd_normalize(f)
        let o = simd_normalize(offset)
        let ahead = simd_dot(o, f)
        // RealityKit's axes seen from above: right of forward (fx, fz) is (-fz, fx).
        let right = simd_dot(o, SIMD2(-f.y, f.x))
        if ahead > 0.707 { return "in front of you" }
        if ahead < -0.707 { return "behind you" }
        return right > 0 ? "to your right" : "to your left"
    }
}

/// The panel that follows the person loosely: it stays put while it's near where they look, so it can be looked at and pinched, and glides back when it isn't.
struct LazyFollow {
    var distance: Float = 0.62
    var drop: Float = 0.26
    var deadAngle: Float = 0.5      // radians off-centre before it moves
    var deadDistance: Float = 0.25  // metres the head may move before it moves
    var perSecond: Float = 3
    private(set) var position: SIMD3<Float>?
    private var following = false

    func desired(head: SIMD3<Float>, forward: SIMD3<Float>) -> SIMD3<Float> {
        var f = SIMD3(forward.x, 0, forward.z)
        f = simd_length(f) < 0.05 ? SIMD3(0, 0, -1) : simd_normalize(f)
        return head + f * distance + SIMD3(0, -drop, 0)
    }

    mutating func step(head: SIMD3<Float>, forward: SIMD3<Float>, dt: Float) -> SIMD3<Float> {
        let want = desired(head: head, forward: forward)
        guard var p = position else { position = want; return want }
        let toPanel = SIMD2(p.x - head.x, p.z - head.z)
        let toWant = SIMD2(want.x - head.x, want.z - head.z)
        let lenP = simd_length(toPanel), lenW = simd_length(toWant)
        let cosine = lenP > 0.001 && lenW > 0.001 ? simd_dot(toPanel, toWant) / (lenP * lenW) : 1
        let off = acos(max(-1, min(1, cosine)))
        if off > deadAngle || abs(lenP - lenW) > deadDistance || abs(p.y - want.y) > deadDistance { following = true }
        if following {
            p += (want - p) * min(1, perSecond * dt)
            if simd_length(want - p) < 0.02 { following = false }
        }
        position = p
        return p
    }
}
