import Foundation
import simd

/// Why does it fall? A person's hands held in poses and swung, at the app's own settings, from a fresh start and after a reset.
func hand(side: Int, wrist: V3, along: V3, pinch: Bool = false) -> HandInput {
    // joint positions only: Mapper never reads the axes. A flat open hand, thumb toward the body's midline side.
    var j = [Double](repeating: 0, count: 27 * 7)
    let across = simd_normalize(simd_cross(along, V3(0, 1, 0))) * (side == 0 ? 1.0 : -1.0)
    func set(_ i: Int, _ p: V3) { j[7 * i] = p.x; j[7 * i + 1] = p.y; j[7 * i + 2] = p.z; j[7 * i + 6] = 1 }
    set(0, wrist)
    for k in 0..<4 { set(1 + k, wrist + along * (0.03 + 0.025 * Double(k)) + across * 0.04) }
    let spread = [0.03, 0.01, -0.01, -0.03]
    let rows = [[5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19], [20, 21, 22, 23, 24]]
    for (f, ids) in rows.enumerated() {
        for (k, i) in ids.enumerated() {
            let dist: Double = k == 0 ? 0.03 : 0.08 + 0.03 * Double(k)
            set(i, wrist + along * dist + across * spread[f])
        }
    }
    if pinch { for k in 0..<3 { j[7 * 9 + k] = j[7 * 4 + k] } }       // index tip on the thumb tip
    set(25, wrist); set(26, wrist)      // no forearm
    return HandInput(pose: HandPose(joints: j), tracked: true)
}

/// Hands relative to a person's shoulders, looking along -z. forward, outward, up from each shoulder. turn: rad/s for the first seconds, then still. bend: metres the head drops.
private struct Pose { var name: String; var left: V3; var right: V3; var swing = 0.0; var turn = 0.0; var bend = 0.0 }

private func rotY(_ a: Double, _ v: V3) -> V3 { V3(v.x * cos(a) + v.z * sin(a), v.y, -v.x * sin(a) + v.z * cos(a)) }

func stressCheck(assets: URL) throws {
    var poses = [
        Pose(name: "hands at rest low", left: V3(0.3, 0, -0.25), right: V3(0.3, 0, -0.25)),
        Pose(name: "hands on own chest", left: V3(0.15, -0.19, -0.1), right: V3(0.15, -0.19, -0.1)),
        Pose(name: "hands crossed on chest", left: V3(0.15, -0.3, -0.05), right: V3(0.15, -0.3, -0.05)),
        Pose(name: "hands on belly", left: V3(0.12, -0.15, -0.35), right: V3(0.12, -0.15, -0.35)),
        Pose(name: "hands on thighs", left: V3(0.08, 0.0, -0.55), right: V3(0.08, 0.0, -0.55)),
        Pose(name: "hands at sides, hanging", left: V3(0.0, 0.08, -0.6), right: V3(0.0, 0.08, -0.6)),
        Pose(name: "hands behind the back", left: V3(-0.2, -0.1, -0.45), right: V3(-0.2, -0.1, -0.45)),
        Pose(name: "hands behind the head", left: V3(-0.1, -0.08, 0.2), right: V3(-0.1, -0.08, 0.2)),
        Pose(name: "hands at own face", left: V3(0.2, -0.15, 0.15), right: V3(0.2, -0.15, 0.15)),
        Pose(name: "clapping", left: V3(0.35, -0.19, 0.0), right: V3(0.35, -0.19, 0.0), swing: 1.5),
        Pose(name: "one hand on the other shoulder", left: V3(0.3, 0, -0.3), right: V3(0.1, -0.35, 0.0)),
        Pose(name: "both overhead", left: V3(0.05, 0, 0.6), right: V3(0.05, 0, 0.6)),
        Pose(name: "hands forward, turn 90 at 1.5 rad/s", left: V3(0.45, 0, -0.1), right: V3(0.45, 0, -0.1), turn: 1.5),
        Pose(name: "hands forward, turn 180 at 3 rad/s", left: V3(0.45, 0, -0.1), right: V3(0.45, 0, -0.1), turn: 3),
    ]
    for var p in Array(poses.prefix(12)) where p.name != "clapping" {
        p.name += ", squat 0.5"
        p.bend = 0.5
        poses.append(p)
    }
    for pose in poses {
        let mirror = try makeSim(assets)
        mirror.setFootFriction(1.2)
        mirror.settle()
        let c = ControlState(copyArms: true, mode: .stay)
        var fellAt: Double?
        var tiltSum = 0.0, n = 0, t = 0.0, heading = 0.0
        var errSum = [0.0, 0.0]
        while t < 12 {
            let height = 1.6 - min(t / 2, 1) * pose.bend
            if pose.turn > 0, heading < (pose.turn >= 3 ? Double.pi : Double.pi / 2) { heading += pose.turn * Humanoid.stepDt }
            let h: [Double] = [0, height, 0, 0, sin(heading / 2), 0, cos(heading / 2)]
            let shoulderY = height - 0.2
            var hands = [HandInput]()
            for s in 0..<2 {
                let p = s == 0 ? pose.left : pose.right
                let side = s == 0 ? -1.0 : 1.0       // ARKit x: right
                let swing = pose.swing > 0 ? 0.08 * sin(t * 2 * .pi * pose.swing) : 0
                // the person's shoulder 0.19 m to the side and 0.19 back from the eyes
                let w = V3(side * (0.19 + p.y + swing), shoulderY + p.z, 0.19 - p.x)
                hands.append(hand(side: s, wrist: rotY(heading, w), along: rotY(heading, simd_normalize(V3(0, 0.1, -1)))))
            }
            mirror.prepareTick(head: h, hands: hands, controls: c)
            for _ in 0..<mirror.substeps { mirror.substep() }
            mirror.finishTick()
            t += Humanoid.stepDt
            if t > 4 {
                tiltSum += mirror.tilt(); n += 1
                errSum[0] += mirror.wristError(0); errSum[1] += mirror.wristError(1)
            }
            if mirror.fell { fellAt = t; break }
        }
        let verdict = fellAt.map { String(format: "FELL at %4.1f s", $0) } ?? "stood         "
        let held = n > 0 ? tiltSum / Double(n) : 0
        let e0 = n > 0 ? errSum[0] / Double(n) * 100 : 0, e1 = n > 0 ? errSum[1] / Double(n) * 100 : 0
        print(verdict + String(format: " peak tilt %5.1f held %5.1f wrist err %4.1f/%4.1f cm  ", mirror.maxTilt, held, e0, e1) + pose.name)
    }
}

/// Random hands, with forearms, held and moved: what nobody thought to try. Seeded, so a fall can be run again.
private struct RNG: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 { state = state &* 6364136223846793005 &+ 1442695040888963407; var x = state; x ^= x >> 33; x = x &* 0xff51afd7ed558ccd; x ^= x >> 33; return x }
}

private func unitVector(_ g: inout RNG) -> V3 {
    simd_normalize(V3(Double.random(in: -1...1, using: &g), Double.random(in: -1...1, using: &g), Double.random(in: -1...1, using: &g)) + V3(1e-6, 0, 0))
}

/// wild: as a person really is: walking and looking about, hands fast and dropping out, and a Reset in the middle, the way the app does it.
func fuzzCheck(assets: URL, trials: Int, seed: UInt64, facing: Bool, wild: Bool = false, mode: WalkMode = .stay, robot: String = "g1", assist: Bool = false, world: String? = nil, inside: Bool = false) throws {
    var falls = 0, tall = [Double](), helped = 0.0, ran = 0.0
    let library = AssetLibrary(root: assets)
    for trial in 0..<trials {
        var g = RNG(state: seed &+ UInt64(trial) &* 1000003)
        let mirror: WorldSim
        if let world {
            let (sim, info) = try openWorld(library, world: world, robot: robot)
            let s = info.spawns[trial % info.spawns.count]
            sim.stand(x: s.x, y: s.y, yaw: s.yaw, floor: s.floor.map { info.floors[$0].z } ?? 0)
            mirror = sim
        } else {
            mirror = try makeSim(assets, robot: robot)
            mirror.setFootFriction(1.2)
        }
        mirror.settle()
        let c = ControlState(copyArms: true, mode: mode, facing: facing, view: inside ? .inside : .behind, assist: assist)
        let walkSpeed = wild ? Double.random(in: 0...1.0, using: &g) : 0
        let turnRate = wild ? Double.random(in: -1.5...1.5, using: &g) : 0
        let pitch = wild ? Double.random(in: -1.3...1.1, using: &g) : 0
        let swing = wild ? Double.random(in: 0...0.35, using: &g) : 0.12
        let swingHz = wild ? Double.random(in: 0.3...2.5, using: &g) : 0.2
        let dropoutHz = wild ? Double.random(in: 0...2, using: &g) : 0
        // each hand a spot within a person's reach of their shoulder, a direction, a forearm that points roughly back along the arm
        var spots = [V3](), dirs = [V3](), fores = [V3](), drifts = [V3]()
        for s in 0..<2 {
            let side = s == 0 ? -1.0 : 1.0
            spots.append(V3(side * 0.19, 1.4, 0.19) + unitVector(&g) * Double.random(in: 0.1...0.7, using: &g))
            dirs.append(unitVector(&g))
            fores.append(unitVector(&g))
            drifts.append(unitVector(&g) * Double.random(in: 0...swing, using: &g))
        }
        let drop = Bool.random(using: &g) ? Double.random(in: 0...0.5, using: &g) : 0
        let useForearm = Bool.random(using: &g)
        var t = 0.0, fell: Double?
        var x = 0.0, z = 0.0, heading = 0.0
        var didReset = false
        while t < 8 {
            if wild, !didReset, t > 3 {
                didReset = true
                mirror.reset(); mirror.map.forgetPerson(); mirror.settle()
            }
            heading += turnRate * Humanoid.stepDt
            x += -sin(heading) * walkSpeed * Humanoid.stepDt
            z += -cos(heading) * walkSpeed * Humanoid.stepDt
            let height = 1.6 - min(t / 2, 1) * drop
            // yaw then pitch, quaternion product q_yaw * q_pitch
            let qy = simd_quatd(angle: heading, axis: V3(0, 1, 0)), qp = simd_quatd(angle: pitch, axis: V3(1, 0, 0))
            let q = qy * qp
            let h: [Double] = [x, height, z, q.imag.x, q.imag.y, q.imag.z, q.real]
            var hands = [HandInput]()
            for s in 0..<2 {
                let local = spots[s] + V3(0, height - 1.6, 0) + drifts[s] * sin(t * 2 * .pi * swingHz + Double(s))
                let w = rotY(heading, local) + V3(x, 0, z)
                var input = hand(side: s, wrist: w, along: rotY(heading, dirs[s]))
                if dropoutHz > 0, sin(t * 2 * .pi * dropoutHz + Double(s)) > 0.3 { hands.append(HandInput(pose: nil, tracked: false)); continue }
                if useForearm, var pose = input.pose {
                    let a = w - rotY(heading, fores[s]) * 0.25
                    for (k, v) in [a.x, a.y, a.z].enumerated() { pose.joints[7 * J.forearmArm + k] = v }
                    input.pose = pose
                }
                hands.append(input)
            }
            mirror.prepareTick(head: h, hands: hands, controls: c)
            for _ in 0..<mirror.substeps { mirror.substep() }
            mirror.finishTick()
            t += Humanoid.stepDt
            if mirror.fell { fell = t; break }
        }
        tall.append(mirror.maxTilt)
        helped += mirror.assistSeconds
        ran += t
        if let fell {
            falls += 1
            if wild { print(String(format: "  walk %.2f turn %.2f pitch %.2f swing %.2f at %.1f Hz dropout %.1f Hz drop %.2f", walkSpeed, turnRate, pitch, swing, swingHz, dropoutHz, drop)) }
            print(String(format: "trial %d FELL at %.1f s: forearm %@, drop %.2f, L at (%.2f %.2f %.2f) R at (%.2f %.2f %.2f), L fore (%.1f %.1f %.1f) R fore (%.1f %.1f %.1f)", trial, fell, useForearm ? "yes" : "no", drop,
                         spots[0].x, spots[0].y, spots[0].z, spots[1].x, spots[1].y, spots[1].z, fores[0].x, fores[0].y, fores[0].z, fores[1].x, fores[1].y, fores[1].z))
        }
    }
    print(String(format: "fuzz: %d of %d fell, peak tilt median %.0f p95 %.0f max %.0f, assist %.1f s of %.0f (%.1f%%)", falls, trials, percentile(tall, 50), percentile(tall, 95), tall.max() ?? 0, helped, ran, 100 * helped / max(ran, 1)))
}

/// What anyone does first with a robot that copies them: swing their arms about, big and fast, to see. Falls per kind of swing, on the empty floor.
func swingCheck(assets: URL, robot: String, assist: Bool, jointSpeed: Double?, accel: Double?, inside: Bool = false, spring: Bool = true) throws {
    var total = 0, falls = 0, worst = 0.0
    defer { print(String(format: "TOTAL: %d of %d fell, worst tilt of those standing %.1f", falls, total, worst)) }
    let forms: [(String, (Double, Int) -> V3)] = [
        ("both up and down together", { t, _ in V3(0.25, 0, -0.45 + 0.55 * (1 + sin(t * 2 * .pi)) * 0.95) }),
        ("up and down, opposite", { t, s in V3(0.25, 0, -0.45 + 0.55 * (1 + sin(t * 2 * .pi + Double(s) * .pi)) * 0.95) }),
        ("punching forward together", { t, _ in V3(0.1 + 0.28 * (1 + sin(t * 2 * .pi)), 0, -0.05) }),
        ("sweeping side to side together", { t, s in V3(0.3, (s == 0 ? 1.0 : -1.0) * 0.45 * sin(t * 2 * .pi) + 0.05, -0.1) }),
        ("flapping", { t, _ in V3(0.05, 0.35, -0.35 + 0.6 * (1 + sin(t * 2 * .pi)) * 0.5) }),
        ("right arm alone, windmill", { t, s in s == 1 ? V3(0.5 * cos(t * 2 * .pi), 0.1, 0.5 * sin(t * 2 * .pi)) : V3(0.2, 0, -0.3) }),
    ]
    let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
    for (name, shape) in forms {
        for hz in [0.5, 1.0, 1.5, 2.0] {
            let sim = try makeSim(assets, robot: robot)
            sim.setFootFriction(1.2)
            if let jointSpeed { sim.armSpeedLimit = jointSpeed }
            if let accel { sim.armAccelLimit = accel }
            sim.settle()
            sim.holdSpring = spring
            var c = ControlState(copyArms: true, mode: inside ? .follow : .stay, view: inside ? .inside : .behind)
            c.assist = assist
            var t = 0.0, fell: Double?
            while t < 12 {
                var hands = [HandInput]()
                for s in 0..<2 {
                    let p = shape(t * hz, s)
                    let side = s == 0 ? -1.0 : 1.0
                    let w = V3(side * (0.19 + p.y), 1.4 + p.z, 0.19 - p.x)
                    hands.append(hand(side: s, wrist: w, along: simd_normalize(V3(0, 0.1, -1))))
                }
                sim.prepareTick(head: head, hands: hands, controls: c)
                for _ in 0..<sim.substeps { sim.substep() }
                sim.finishTick()
                t += Humanoid.stepDt
                if sim.fell { fell = t; break }
            }
            total += 1
            if fell != nil { falls += 1 } else { worst = max(worst, sim.maxTilt) }
            let verdict = fell.map { String(format: "FELL at %4.1f s", $0) } ?? "stood"
            print(String(format: "%-34@ %.1f Hz: %-16@ peak tilt %5.1f", name as NSString, hz, verdict as NSString, sim.maxTilt))
        }
    }
}
