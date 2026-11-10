import Foundation
import simd

/// A robot with two nets (the R1 AIR: its own 830, and 831 while arms are copied): "Copy my arms" switched on and off while it stands, walks and turns,
/// the switch at ten points of a stride, both ways round, the person's arms held out to the sides (far from the own net's arms). Falls, the worst lean after each switch,
/// and how long the balance help pushed.
///
///     g1sim-check armswitch <assets> [robot] [--assist] [--blend steps] [--hold]     --hold: the same without switching, to tell the switch from the walking
func armSwitchCheck(assets: URL, robot: String, assist: Bool, hold: Bool = false) throws {
    func personHead(x: Double, z: Double, heading: Double) -> [Double] {
        let h = heading / 2
        return [x, 1.6, z, 0, sin(h), 0, cos(h)]
    }
    // ARKit's frame: heading 0 looks along -z, turning left is +heading
    let motions: [(name: String, speed: Double, turn: Double, mode: WalkMode)] = [
        ("standing", 0, 0, .stay),
        ("walking", 0.5, 0, .follow),
        ("walking round", 0.45, 0.35, .follow),
    ]
    var falls = 0, trials = 0, worstTilt = 0.0, assistTotal = 0.0, seconds = 0.0
    defer {
        print(String(format: "TOTAL %@ %@: %d of %d fell; worst tilt in the 2 s after a switch, of those standing, %.1f deg; balance help %.1f s of %.0f (%.1f%%)",
                     robot as NSString, ((assist ? "with help to balance" : "no help") + (hold ? ", never switched" : ", blend \(Humanoid.switchBlendSteps) steps")) as NSString, falls, trials, worstTilt, assistTotal, seconds, 100 * assistTotal / max(seconds, 1)))
    }
    for motion in motions {
        for startOn in [false, true] {
            var line = [String]()
            for phase in 0..<10 {
                let sim = try makeSim(assets, robot: robot)
                sim.setFootFriction(1.2)       // as the app
                sim.settle()
                var c = ControlState(copyArms: startOn, mode: motion.mode)
                c.assist = assist
                var x = 0.0, z = 0.0, heading = 0.0, t = 0.0
                // the switch 3 s in, 0.07 s further each time across a 0.7 s stride, and back 3 s later
                let first = 3.0 + 0.07 * Double(phase), second = first + 3.0, end = second + 3.0
                var peak = 0.0, fellAt: Double?
                while t < end {
                    heading += motion.turn * Humanoid.stepDt
                    x += -sin(heading) * motion.speed * Humanoid.stepDt
                    z += -cos(heading) * motion.speed * Humanoid.stepDt
                    c.copyArms = (t >= first && t < second && !hold) ? !startOn : startOn
                    var hands = [HandInput]()
                    for s in 0..<2 {
                        // out to the side at shoulder height, a little ahead: in the person's frame, then turned with them
                        let side = s == 0 ? -1.0 : 1.0
                        let local = V3(side * 0.62, 1.42, -0.12)
                        let w = V3(x + cos(heading) * local.x + sin(heading) * local.z, local.y, z - sin(heading) * local.x + cos(heading) * local.z)
                        hands.append(hand(side: s, wrist: w, along: simd_normalize(V3(side * cos(heading), 0, -side * sin(heading)))))
                    }
                    sim.prepareTick(head: personHead(x: x, z: z, heading: heading), hands: hands, controls: c)
                    for _ in 0..<sim.substeps { sim.substep() }
                    sim.finishTick()
                    t += Humanoid.stepDt
                    if (t >= first && t < first + 2) || (t >= second && t < second + 2) { peak = max(peak, sim.tilt()) }
                    if sim.fell { fellAt = t; break }
                }
                trials += 1
                seconds += t
                assistTotal += sim.assistSeconds
                if let f = fellAt {
                    falls += 1
                    line.append(String(format: "FELL %.1f s", f))
                } else {
                    worstTilt = max(worstTilt, peak)
                    line.append(String(format: "%.0f", peak))
                }
            }
            print("\(motion.name), arms \(startOn ? "on, off, on" : "off, on, off"): peak tilt by phase " + line.joined(separator: " "))
        }
    }
}
