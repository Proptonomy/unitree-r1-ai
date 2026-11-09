import Foundation
import simd

/// The robot walks where the person walks, through GR00T's Walk policy's velocity command, never a teleport. The control law is avp/mac/walk.py's, with its measured gains:
/// base velocity for a command is forward 0.1-0.8 m/s within 3 cm/s, back about 0.9 of it, sideways 0.75, turning 0.6, and not at all under about 0.3 rad/s.
/// What's added here: the room is real, so there's nothing to keep clear of in the model, and the person turning takes the robot round to stay ahead of them.
typealias V2 = SIMD2<Double>

enum WalkMode: Equatable {
    case off            // never commands anything: the replays of takes against Python's arms
    case follow         // stays ahead of the person, walking when they do
    case stay           // stays where it is
    case send           // stays, until sent somewhere (send(to:))
}

func wrapAngle(_ a: Double) -> Double {
    let r = a + .pi
    return r - 2 * .pi * floor(r / (2 * .pi)) - .pi
}

final class Walker {
    static let startM = 0.15, stopM = 0.05
    static let startRad = 25 * Double.pi / 180, stopRad = 6 * Double.pi / 180
    static let gain = 2.0, lagS = 0.4, stopSpeed = 0.2
    static let forwardMax = 0.8, backMax = 0.4, sideMax = 0.3, sideGain = 1 / 0.75, speedMin = 0.12
    static let turnGain = 1.5, turnMax = 1.0, turnMin = 0.5
    static let accel = 2.5, turnAccel = 3.0
    static let lowM = 0.12, jumpM = 0.8, stuckS = 1.5
    /// How far the person's slow heading may leave the way the robot was put before it's taken round in front again. A glance doesn't reach this: the heading follows with a 1.5 s lag.
    static let recentreRad = 40 * Double.pi / 180
    static let faceTravelM = 0.3

    /// Keep ahead of the person, beyond walk.py's law: taken round when they turn, and told how fast they're going so it doesn't wait to fall behind first.
    /// Off, it's walk.py's law and nothing else, for comparing with Python.
    var leads = true
    static let leadForwardMax = 1.0             // the policy's own limit, against walk.py's 0.8: a person's ordinary pace is about this
    static let feedForward = 0.9                // of the person's speed. All of it, and the lag term has it overshoot when they stop
    static let personSpeedTau = 0.25            // s
    static let maxPersonSpeed = 4.0             // m/s
    static let walkingSpeed = 0.2               // m/s: they're walking
    static let recentreWalkingRad = 10 * Double.pi / 180
    private var personVelocity = V2.zero
    private var previousNeck: V2?
    private(set) var walking = false
    private(set) var cmd = V3.zero
    private(set) var wanted: V2?
    private var offset: V2?
    private var anchorYaw = 0.0
    private var last: V2?
    private var rest: V2?
    private var restYaw = 0.0
    private var chased: (V2, Double)?
    private var stuck = 0.0
    private var mode = WalkMode.off
    private var goal: V2?
    private var aheadOnEntry = false
    private var ahead = 1.1

    func forget() {
        walking = false
        cmd = .zero
        wanted = nil; offset = nil; last = nil; rest = nil; goal = nil; chased = nil
        personVelocity = .zero; previousNeck = nil
        stuck = 0
        aheadOnEntry = false
    }

    func set(mode new: WalkMode, ahead: Double) {
        guard new != mode else { return }
        self.ahead = ahead
        if new == .follow, mode != .off { aheadOnEntry = true }     // back to following from wherever it was left: in front of them again
        if new != .follow { offset = nil }
        if new == .stay || new == .send { goal = nil }
        mode = new
        rest = nil
    }

    func send(to p: V2) {
        goal = p
        rest = nil
        walking = true
        chased = nil
    }

    private func stop(at: V2, personYaw: Double) -> V3 {
        walking = false
        rest = wanted ?? at
        restYaw = personYaw
        cmd = .zero
        return cmd
    }

    private func noNearer(at: V2, yaw: Double, dt: Double) -> Bool {
        if let c = chased, simd_length(at - c.0) <= 0.04, abs(wrapAngle(yaw - c.1)) <= 0.08 {
            stuck += dt
        } else {
            chased = (at, yaw)
            stuck = 0
        }
        return stuck > Self.stuckS
    }

    /// neck: the person's, in MuJoCo's world. low: they're bending, which isn't walking. personYaw: how far they've turned since the robot was placed, slowly followed, so a glance doesn't count.
    /// heading: the same, now. facing: it faces the person instead of the way they face. Returns (vx, vy, wz), body frame.
    func update(neck: V2, low: Bool, personYaw: Double, heading: Double, base at: V2, velocity: V2, yaw: Double, dt: Double, facing: Bool) -> V3 {
        guard mode != .off else { return .zero }
        if let p = previousNeck {
            let moved = simd_length(neck - p)
            if leads, moved > Self.maxPersonSpeed * dt {
                // Nobody moves that fast: the app was suspended, or tracking came back somewhere else. Not a step to chase at full speed: forget the speed, and go in front of them again.
                personVelocity = .zero
                if mode == .follow { aheadOnEntry = true }
                last = neck
            } else if moved < Self.jumpM {
                personVelocity += ((neck - p) / dt - personVelocity) * min(1, dt / Self.personSpeedTau)
            }
        }
        previousNeck = neck
        var wantedYaw = heading
        var mustTurn = false
        if facing {
            let to = neck - at
            wantedYaw = atan2(to.y, to.x)
            mustTurn = true
        }
        switch mode {
        case .follow:
            if aheadOnEntry {
                offset = V2(ahead * cos(personYaw), ahead * sin(personYaw))
                anchorYaw = personYaw
                aheadOnEntry = false
                walking = true
                chased = nil
            }
            if offset == nil {
                offset = at - neck
                anchorYaw = personYaw
            }
            if let l = last, simd_length(neck - l) > Self.jumpM { offset! -= neck - l }     // tracking was reset, not a step
            let delta = wrapAngle(personYaw - anchorYaw)
            let threshold = simd_length(personVelocity) > Self.walkingSpeed ? Self.recentreWalkingRad : Self.recentreRad
            if leads, abs(delta) > threshold {
                let c = cos(delta), s = sin(delta), o = offset!
                offset = V2(c * o.x - s * o.y, s * o.x + c * o.y)
                anchorYaw = personYaw
            }
            if !low || wanted == nil { wanted = neck + offset! }
        case .stay, .send:
            if let g = goal {
                wanted = g
                if !facing {
                    let e = g - at
                    if simd_length(e) > Self.faceTravelM { wantedYaw = atan2(e.y, e.x) } else { wantedYaw = yaw }
                }
            } else {
                wanted = wanted ?? at
                if !facing { wantedYaw = yaw }
            }
        case .off:
            break
        }
        last = neck
        guard let target = wanted else { return .zero }
        if rest == nil {
            rest = target
            restYaw = personYaw
        }
        let e = target - at
        let dist = simd_length(e)
        let turn = wrapAngle(wantedYaw - yaw)
        if walking {
            let slow = simd_length(velocity) < Self.stopSpeed
            if (dist < Self.stopM && abs(turn) < Self.stopRad && slow) || noNearer(at: at, yaw: yaw, dt: dt) {
                if goal != nil, dist < 2 * Self.stopM { goal = nil }
                return stop(at: at, personYaw: personYaw)
            }
        } else if simd_length(target - rest!) > Self.startM
                    || (abs(wrapAngle(personYaw - restYaw)) > Self.startRad && abs(turn) > Self.startRad)
                    || (mustTurn && abs(turn) > Self.startRad) {
            walking = true
            chased = nil
        }
        guard walking else { return cmd }
        let ahead = leads && mode == .follow && !low
        let want = Self.command(e - Self.lagS * velocity, dist: dist, turn: turn, yaw: yaw, feed: ahead ? Self.feedForward * personVelocity : .zero, forwardMax: leads ? Self.leadForwardMax : Self.forwardMax)
        let step = V3(Self.accel, Self.accel, Self.turnAccel) * dt
        cmd += simd_clamp(want - cmd, -step, step)
        return cmd
    }

    private static func command(_ e: V2, dist: Double, turn: Double, yaw: Double, feed: V2, forwardMax: Double) -> V3 {
        let c = cos(yaw), s = sin(yaw)
        var v = gain * V2(c * e.x + s * e.y, -s * e.x + c * e.y) + V2(c * feed.x + s * feed.y, -s * feed.x + c * feed.y)
        let speed = simd_length(v)
        if dist >= stopM, speed > 0, speed < speedMin, simd_length(e) >= stopM { v *= speedMin / speed }     // not while it's still coasting there
        v.y *= sideGain
        let over = max(1.0, v.x / forwardMax, -v.x / backMax, abs(v.y) / sideMax)     // slower, the same way
        v /= over
        var w = turnGain * turn
        if dist < stopM, abs(turn) >= stopRad { w = (turn < 0 ? -1 : 1) * max(turnMin, abs(w)) }     // turning on the spot
        return V3(v.x, v.y, min(max(w, -turnMax), turnMax))
    }
}
