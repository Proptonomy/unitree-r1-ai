import Foundation
import QuartzCore
import simd

/// The person at a Mac, standing in for the headset's head and hand tracking: WASD walks them, the mouse or arrows turn their head, and one hand is
/// where the pointer is, at a depth the scroll wheel sets, pinching while the button is held. Written on the main thread, read by the simulation
/// thread once per tick through `input()`, in ARKit's frame (y up, -z ahead where they started, the floor at y = 0), as `Tracking` gives it.
final class MacPerson: @unchecked Sendable {
    static let standingEye = 1.6, crouchingEye = 1.2
    static let walkSpeed = 0.9      // m/s: about a person's indoor walk, and what the robots can follow
    static let reachNear = 0.18, reachFar = 0.75
    static let carrySpeed = 0.5     // m/s, the hand while pinching
    private var lastPointAt = CACurrentMediaTime()

    private let lock = NSLock()
    // the person, main thread's copy
    private(set) var x = 0.0, z = 0.0, yaw = 0.0, pitch = -0.12
    private(set) var eye = standingEye
    /// Which hand the pointer moves: 1 right, 0 left. The other stays where it was left.
    private(set) var active = 1
    /// How far in front of the eyes the hand is, along the pointer's ray.
    private(set) var reach = 0.42
    private(set) var pinching = false
    private var hands: [HandInput] = [HandInput(pose: nil, tracked: false), HandInput(pose: nil, tracked: false)]
    private var wrists: [V3?] = [nil, nil]
    // what the simulation reads
    private var published = TickInput(head: nil, hands: [HandInput(pose: nil, tracked: false), HandInput(pose: nil, tracked: false)])

    /// The head as ARKit gives it: px py pz qx qy qz qw. Yaw about y, then pitch about the head's own x.
    var head: [Double] {
        let qy = simd_quatd(angle: yaw, axis: V3(0, 1, 0)), qx = simd_quatd(angle: pitch, axis: V3(1, 0, 0))
        let q = qy * qx
        return [x, eye, z, q.imag.x, q.imag.y, q.imag.z, q.real]
    }
    var eyePosition: V3 { V3(x, eye, z) }
    /// Where the window's camera is: at the eyes, or (watching the robot) pulled back and up so the robot and what it's doing are in view. Only what's drawn:
    /// the simulation always gets the person's own head.
    var cameraBack = 0.0, cameraUp = 0.0
    var cameraPosition: V3 { eyePosition - flatForward * cameraBack + V3(0, cameraUp, 0) }
    var orientation: simd_quatd { simd_quatd(angle: yaw, axis: V3(0, 1, 0)) * simd_quatd(angle: pitch, axis: V3(1, 0, 0)) }
    var flatForward: V3 { V3(-sin(yaw), 0, -cos(yaw)) }
    var flatRight: V3 { V3(cos(yaw), 0, -sin(yaw)) }
    func wrist(_ side: Int) -> V3? { wrists[side] }
    var handsShown: Bool { wrists.contains { $0 != nil } }

    /// Called on the simulation thread. Never blocks for long.
    func input() -> TickInput {
        lock.lock(); defer { lock.unlock() }
        return published
    }

    /// Stand somewhere, facing yaw. The hands go down.
    func place(x: Double, z: Double, yaw: Double) {
        self.x = x; self.z = z; self.yaw = yaw
        dropHands()
    }

    /// One display frame of walking: forward and right in -1...1, already scaled for the frame's dt. `allowed` says whether a step to there is all right.
    func walk(forward: Double, right: Double, dt: Double, allowed: (V3, V3) -> Bool) {
        guard forward != 0 || right != 0 else { return }
        var d = flatForward * forward + flatRight * right
        if simd_length(d) > 1 { d = simd_normalize(d) }
        let from = V3(x, 0, z)
        let to = from + d * Self.walkSpeed * dt
        if allowed(from, to) { x = to.x; z = to.z; return }
        // along a wall: try each axis on its own
        let alongX = V3(to.x, 0, z), alongZ = V3(x, 0, to.z)
        if allowed(from, alongX) { x = alongX.x } else if allowed(from, alongZ) { z = alongZ.z }
    }

    func turn(yaw dYaw: Double, pitch dPitch: Double) {
        yaw = wrapAngle(yaw + dYaw)
        pitch = min(max(pitch + dPitch, -1.35), 1.2)
    }

    func crouch(_ on: Bool) { eye = on ? Self.crouchingEye : Self.standingEye }

    func setReach(_ r: Double) { reach = min(max(r, Self.reachNear), Self.reachFar) }
    /// On a surface, the scroll wheel moves the hand along the pointer's ray from it instead: towards you or into it.
    private(set) var nudge = 0.0
    func scroll(_ by: Double, onSurface: Bool) {
        if onSurface { nudge = min(max(nudge + by, -0.25), 0.1) } else { setReach(reach + by); nudge = 0 }
    }

    func switchHand() { active = 1 - active }

    func dropHands() {
        wrists = [nil, nil]
        hands = [HandInput(pose: nil, tracked: false), HandInput(pose: nil, tracked: false)]
        pinching = false
        publish()
    }

    /// The pointer's ray, in the camera's frame (x right, y up, -z ahead), puts the active hand where it crosses the plane `reach` in front of the eyes,
    /// or at `onSurface` (what the pointer is on, within reach) moved by how far the scroll wheel has nudged it.
    func point(ray: V3, pinch: Bool, onSurface: V3? = nil) {
        let dir = orientation.act(simd_normalize(ray))
        let ahead = orientation.act(V3(0, 0, -1))
        let from = cameraPosition
        let along = max(simd_dot(dir, ahead), 0.2)
        let t = (reach - simd_dot(from - eyePosition, ahead)) / along
        var w = from + dir * max(t, 0.05)
        if let s = onSurface { w = s + dir * nudge }
        // Pinching, the hand moves no faster than a hand carrying something: a pointer can jump in one frame, and a held thing jerked that fast slips out
        let now = CACurrentMediaTime()
        if pinch, let last = wrists[active] {
            let dt = min(now - lastPointAt, 0.1), d = w - last, n = simd_length(d), most = Self.carrySpeed * dt
            if n > most { w = last + d / n * most }
        }
        lastPointAt = now
        w.y = max(w.y, 0.05)        // never under the floor
        let side = active
        wrists[side] = w
        pinching = pinch
        hands[side] = Self.hand(side: side, wrist: w, along: Self.reachDirection(dir), pinch: pinch)
        publish()
    }

    /// Which way the fingers point: the pointer's way across the floor, tilted at most 25 degrees down or up, as a hand reaching for a table does.
    /// Fingers straight down the ray asked the arm for a bent-back wrist it couldn't give, and it stopped 35 cm short.
    static func reachDirection(_ dir: V3) -> V3 {
        let flat = simd_length(V2(dir.x, dir.z))
        guard flat > 1e-3 else { return V3(0, 0, -1) }
        let pitch = min(max(atan2(dir.y, flat), -0.44), 0.44)
        return V3(dir.x / flat * cos(pitch), sin(pitch), dir.z / flat * cos(pitch))
    }

    /// Only the pinch changes, the hand where it is.
    func setPinch(_ on: Bool) {
        pinching = on
        let side = active
        guard let w = wrists[side] else { return }
        let along = hands[side].pose.map { p in simd_normalize(p.position(J.middleKnuckle) - p.position(J.wrist)) } ?? flatForward
        hands[side] = Self.hand(side: side, wrist: w, along: along, pinch: on)
        publish()
    }

    /// The head moved: what the simulation reads changes with it.
    func publish() {
        let h = head, hs = hands
        lock.lock()
        published = TickInput(head: h, hands: hs)
        lock.unlock()
    }

    /// A hand as ARKit's 27 joints would put it, flat, fingers along `along`; pinching, thumb and index tips together. No forearm (the wrist's twice), so the
    /// mapper takes it as a hand seen without its arm, as the headset often does.
    static func hand(side: Int, wrist: V3, along: V3, pinch: Bool) -> HandInput {
        var j = [Double](repeating: 0, count: J.count * 7)
        var up = V3(0, 1, 0)
        if abs(simd_dot(up, along)) > 0.95 { up = V3(0, 0, 1) }
        let across = simd_normalize(simd_cross(along, up)) * (side == 0 ? 1.0 : -1.0)
        func set(_ i: Int, _ p: V3) { j[7 * i] = p.x; j[7 * i + 1] = p.y; j[7 * i + 2] = p.z; j[7 * i + 6] = 1 }
        set(0, wrist)
        for k in 0..<4 { set(1 + k, wrist + along * (0.03 + (pinch ? 0.03 : 0.025) * Double(k)) + across * (pinch ? 0.01 : 0.04)) }
        let spread = [0.03, 0.01, -0.01, -0.03]
        for (f, first) in [5, 10, 15, 20].enumerated() {
            for k in 0..<5 {
                let dist: Double = k == 0 ? 0.03 : 0.08 + (pinch ? 0.01 : 0.03) * Double(k)
                set(first + k, wrist + along * dist + across * spread[f])
            }
        }
        if pinch { for k in 0..<3 { j[7 * J.indexTip + k] = j[7 * J.thumbTip + k] } }
        set(J.forearmWrist, wrist); set(J.forearmArm, wrist)
        return HandInput(pose: HandPose(joints: j), tracked: true)
    }
}
