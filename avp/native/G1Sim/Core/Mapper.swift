import Foundation
import simd

/// Port of avp/mac/retarget.py: a person's head and hands (ARKit frame) to G1 wrist, elbow and grip targets (robot frame).
/// Joint positions only, never ARKit's joint axes. ARKit world is y up, -z forward where tracking started; robot is x forward, y left, z up.
typealias V3 = SIMD3<Double>
typealias M3 = simd_double3x3

enum J {
    static let wrist = 0, forearmWrist = 25, forearmArm = 26
    static let thumb = [1, 2, 3, 4], index = [6, 7, 8, 9], middle = [11, 12, 13, 14], ring = [16, 17, 18, 19], little = [21, 22, 23, 24]
    static let indexKnuckle = 6, middleKnuckle = 11, littleKnuckle = 21, thumbTip = 4, indexTip = 9, middleTip = 14
    static let count = 27
    static let forearmBits: UInt32 = (1 << 25) | (1 << 26)
}

/// One hand's pose: 27 joints of px py pz qx qy qz qw, in ARKit's world.
struct HandPose {
    var joints: [Double]
    func position(_ i: Int) -> V3 { V3(joints[7 * i], joints[7 * i + 1], joints[7 * i + 2]) }
    /// ARKit fills in joints it isn't tracking. An invented forearm is an invented elbow: forearmArm onto forearmWrist reads as no forearm.
    mutating func dropGuessedForearm(mask: UInt32) {
        guard mask & J.forearmBits != J.forearmBits else { return }
        for k in 0..<7 { joints[7 * J.forearmArm + k] = joints[7 * J.forearmWrist + k] }
    }
}

struct HandInput {
    var pose: HandPose?
    var tracked: Bool
}

/// ARKit (x right, y up, z back) to robot (x forward, y left, z up). Columns of retarget.AR2R's rows.
let AR2R = M3(rows: [V3(0, 0, -1), V3(-1, 0, 0), V3(0, 1, 0)])

func rotz(_ a: Double) -> M3 {
    let c = cos(a), s = sin(a)
    return M3(rows: [V3(c, -s, 0), V3(s, c, 0), V3(0, 0, 1)])
}

func quatXYZWToMat(_ x: Double, _ y: Double, _ z: Double, _ w: Double) -> M3 {
    M3(rows: [
        V3(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        V3(2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        V3(2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    ])
}

/// MuJoCo's order (w x y z).
func matToQuatWXYZ(_ R: M3) -> SIMD4<Double> {
    func r(_ i: Int, _ j: Int) -> Double { R[j][i] }
    let t = r(0, 0) + r(1, 1) + r(2, 2)
    var q: SIMD4<Double>
    if t > 0 {
        let s = sqrt(t + 1.0) * 2
        q = SIMD4(0.25 * s, (r(2, 1) - r(1, 2)) / s, (r(0, 2) - r(2, 0)) / s, (r(1, 0) - r(0, 1)) / s)
    } else {
        var i = 0
        if r(1, 1) > r(i, i) { i = 1 }
        if r(2, 2) > r(i, i) { i = 2 }
        let j = (i + 1) % 3, k = (i + 2) % 3
        let s = sqrt(1.0 + r(i, i) - r(j, j) - r(k, k)) * 2
        q = .zero
        q[0] = (r(k, j) - r(j, k)) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (r(j, i) + r(i, j)) / s
        q[k + 1] = (r(k, i) + r(i, k)) / s
    }
    return q / simd_length(q)
}

func unit(_ v: V3, _ fallback: V3 = V3(1, 0, 0)) -> V3 {
    let n = simd_length(v)
    return n < 1e-9 ? fallback : v / n
}

/// The G1 wrist frame from a hand's joints in robot axes: x along the hand, z toward the thumb side, y = z x x.
func handFrame(_ p: [V3]) -> M3 {
    let x = unit(p[J.middleKnuckle] - p[J.wrist])
    let across = p[J.indexKnuckle] - p[J.littleKnuckle]
    let z = unit(across - simd_dot(across, x) * x, V3(0, 0, 1))
    let y = simd_cross(z, x)
    return M3(columns: (x, y, z))
}

/// 0 open, 1 closed: the gap between thumb and index tips, or the fingers curled to the palm, whichever is more closed.
func pinchClosed(_ p: [V3], openM: Double = 0.09, closedM: Double = 0.02) -> Double {
    let pinch = (openM - simd_length(p[J.thumbTip] - p[J.indexTip])) / (openM - closedM)
    let curl = (0.13 - simd_length(p[J.middleTip] - p[J.wrist])) / (0.13 - 0.07)
    return min(max(max(pinch, curl), 0), 1)
}

let straightRatio = 0.97, curledRatio = 0.55

/// 0 straight, 1 curled per finger, in fingerNames' order.
func fingerCurls(_ p: [V3]) -> [Double] {
    [J.thumb, J.index, J.middle, J.ring, J.little].map { ids in
        var length = 0.0
        for k in 0..<3 { length += simd_length(p[ids[k + 1]] - p[ids[k]]) }
        let ratio = simd_length(p[ids[3]] - p[ids[0]]) / max(length, 1e-6)
        return min(max((straightRatio - ratio) / (straightRatio - curledRatio), 0), 1)
    }
}

struct Geometry {
    var robotShoulderZ = 1.085
    var robotShoulderX = 0.0
    var humanArmM = 0.57
    var robotArmM = 0.39
    var robotForearmM = 0.184
    var neckBackM = 0.09
    var neckDownM = 0.08
    var shoulderDownM = 0.12
    var shoulderBackM = 0.10
    var scale: Double { robotArmM / humanArmM }
}

/// The same pose seen in a mirror standing where the robot's forward points: left and right swap, y flips. For a robot facing the person: raise your right hand and the hand on that side rises.
extension Targets {
    func mirrored() -> Targets {
        let flip = V3(1, -1, 1)
        var out = self
        for s in 0..<2 {
            let o = 1 - s
            out.wrist[s] = wrist[o] * flip
            let R = wristR[o]
            let x = R.columns.0 * flip, z = R.columns.2 * flip
            out.wristR[s] = M3(columns: (x, simd_cross(z, x), z))
            out.elbow[s] = elbow[o].map { $0 * flip }
            out.closed[s] = closed[o]
            out.tracked[s] = tracked[o]
            out.curls[s] = curls[o]
        }
        return out
    }
}

struct Targets {
    var wrist: [V3] = [.zero, .zero]
    var wristR: [M3] = [matrix_identity_double3x3, matrix_identity_double3x3]
    var elbow: [V3?] = [nil, nil]
    var closed: [Double] = [0, 0]
    var tracked: [Bool] = [false, false]
    var curls: [[Double]?] = [nil, nil]
    var yaw = 0.0
    var crouch = 0.0
}

final class Mapper {
    var g: Geometry
    let yawTau: Double
    private(set) var yaw: Double?
    private var last: [(wrist: V3, R: M3, elbow: V3?, closed: Double)?] = [nil, nil]
    private var lastCurls: [[Double]?] = [nil, nil]
    var topZ: Double?

    init(_ geometry: Geometry = Geometry(), yawTau: Double = 1.5) {
        g = geometry
        self.yawTau = yawTau
    }

    func forgetPerson() {
        yaw = nil; topZ = nil
        last = [nil, nil]; lastCurls = [nil, nil]
    }

    /// The point the head turns about (robot axes): it stays put when the person looks around, and the eyes don't.
    func neck(_ head: [Double]) -> V3 {
        let R = quatXYZWToMat(head[3], head[4], head[5], head[6])
        return AR2R * V3(head[0], head[1], head[2]) + AR2R * (R * V3(0, -g.neckDownM, g.neckBackM))
    }

    /// The person's shoulder centre (robot axes, not anchored) and heading from the head pose: px py pz qx qy qz qw.
    func shoulderCenter(_ head: [Double]) -> (center: V3, yaw: Double) {
        let R = quatXYZWToMat(head[3], head[4], head[5], head[6])
        let eye = AR2R * V3(head[0], head[1], head[2])
        let neck = eye + AR2R * (R * V3(0, -g.neckDownM, g.neckBackM))
        let fwd = AR2R * (R * V3(0, 0, -1)), up = AR2R * (R * V3(0, 1, 0))
        let v = SIMD2(fwd.x + up.x, fwd.y + up.y)
        let yawNow = simd_length(v) > 1e-6 ? atan2(v.y, v.x) : (yaw ?? 0)
        let center = neck - V3(0, 0, g.shoulderDownM) - rotz(yawNow) * V3(g.shoulderBackM, 0, 0)
        return (center, yawNow)
    }

    func update(head: [Double], hands: [HandInput], dt: Double = 0.02) -> Targets {
        let (center, yawNow) = shoulderCenter(head)
        if yaw == nil { yaw = yawNow }
        // the heading follows slowly: a glance is not a turn of the body. Python's % takes the divisor's sign
        let raw = yawNow - yaw! + .pi
        let d = (raw - 2 * .pi * floor(raw / (2 * .pi))) - .pi
        yaw! += d * min(1, dt / yawTau)
        let Rb = rotz(-yaw!)
        let s = g.scale
        let robotC = V3(g.robotShoulderX, 0, g.robotShoulderZ)
        topZ = topZ.map { max($0, center.z) } ?? center.z
        var out = Targets()
        out.yaw = yaw!
        out.crouch = s * (topZ! - center.z)
        for side in 0..<2 {
            let input = hands[side]
            let ok = input.pose != nil && input.tracked
            if ok, let pose = input.pose {
                var p = [V3](repeating: .zero, count: J.count)
                for i in 0..<J.count { p[i] = Rb * (AR2R * pose.position(i) - center) }
                let wrist = robotC + s * p[J.wrist]
                let fore = p[J.forearmWrist] - p[J.forearmArm]
                let elbow: V3? = simd_length(fore) > 0.01 ? wrist - unit(fore) * g.robotForearmM : nil
                last[side] = (wrist, handFrame(p), elbow, pinchClosed(p))
                lastCurls[side] = fingerCurls(p)
            }
            if let held = last[side] {
                out.wrist[side] = held.wrist
                out.wristR[side] = held.R
                out.elbow[side] = held.elbow
                out.closed[side] = held.closed
            } else {        // never seen yet: hands at rest in front of the robot
                out.wrist[side] = robotC + V3(0.2, side == 0 ? 0.15 : -0.15, -0.2)
            }
            out.tracked[side] = ok
            out.curls[side] = lastCurls[side]
        }
        return out
    }
}
