import Foundation

/// How fast this machine runs the simulation, with nobody watching: the number that decides whether the robot can stand here in real time.
struct BenchReport: Codable {
    var mujoco: String
    var trivialStepUs: Double
    var loadMs: Double
    var substepMsMean: Double
    var substepMsMax: Double
    var policyUsMean: Double
    var ikUsMean: Double
    var tickMsMean: Double
    var tickMsP99: Double
    var tickMsMax: Double
    var budgetFraction: Double
    var fell: Bool
    var text: String {
        String(format: "MuJoCo %@. Pendulum %.1f us/step. G1 model loaded in %.0f ms. Physics %.3f ms/substep (max %.3f). Policy %.0f us, IK %.0f us. Tick %.2f ms (p99 %.2f, max %.2f) of 20 ms: %.0f%% of budget. Fell: %@",
               mujoco, trivialStepUs, loadMs, substepMsMean, substepMsMax, policyUsMean, ikUsMean, tickMsMean, tickMsP99, tickMsMax, budgetFraction * 100, fell ? "yes" : "no")
    }
}

enum Bench {
    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }

    static func run(library: AssetLibrary, robot: String = "g1", ticks: Int = 1000) throws -> BenchReport {
        var trivialUs = Double.nan
        do {
            let t = try loadMJB(library.root.appendingPathComponent("trivial.mjb"))
            let d = mj_makeData(t)!
            let n = 20000
            let t0 = now()
            for _ in 0..<n { mj_step(t, d) }
            trivialUs = (now() - t0) / Double(n) * 1e6
            mj_deleteData(d)
            mj_deleteModel(t)
        }
        let t0 = now()
        guard let model = library.model(robot: robot, world: AssetLibrary.yourRoomID) else { throw NSError(domain: "Bench", code: 1, userInfo: [NSLocalizedDescriptionKey: "no \(robot) in the assets"]) }
        let mirror = try WorldSim(model: model, robotFolder: library.robotFolder(robot))
        let loadMs = (now() - t0) * 1e3
        mirror.settle()
        // A person's head and two moving hands, so the IK does its real work: a synthetic hand with no forearm, the expensive case.
        var hand = [Double](repeating: 0, count: 27 * 7)
        for j in 0..<27 { hand[7 * j + 6] = 1 }
        var ticksMs = [Double](), substep = 0.0, substepMax = 0.0, policy = 0.0, ik = 0.0
        ticksMs.reserveCapacity(ticks)
        for k in 0..<ticks {
            let a = Double(k) * 0.02
            var hands = [HandInput]()
            for s in 0..<2 {
                let sign = s == 0 ? -1.0 : 1.0
                var joints = hand
                let wrist = SIMD3<Double>(sign * (0.25 + 0.08 * cos(a)), 1.15 + 0.08 * sin(a), -0.4)
                for j in 0..<27 {
                    let along = j == 0 || j >= 25 ? 0.0 : 0.02 + 0.0065 * Double(j)
                    let across = Double((j % 5)) * 0.01 * sign
                    joints[7 * j] = wrist.x + across
                    joints[7 * j + 1] = wrist.y
                    joints[7 * j + 2] = wrist.z - along
                }
                hands.append(HandInput(pose: HandPose(joints: joints), tracked: true))
            }
            let head: [Double] = [0, 1.6, 0, 0, 0, 0, 1]
            let start = now()
            mirror.prepareTick(head: head, hands: hands, controls: ControlState(copyArms: true, mode: .off))
            let prepared = now()
            for _ in 0..<mirror.substeps {
                let s0 = now()
                mirror.substep()
                let s = now() - s0
                substep += s
                substepMax = max(substepMax, s)
            }
            mirror.finishTick()
            ticksMs.append((now() - start) * 1e3)
            ik += prepared - start
            let p0 = now()
            mirror.robot.loco.step(mirror.robot, mirror.d)      // a spare policy step, timed alone (its action is overwritten on the next); the locomotion's own, so a robot stepped on the substep clock (policy_dt) is timed too
            policy += now() - p0
        }
        ticksMs.sort()
        let mean = ticksMs.reduce(0, +) / Double(ticks)
        let policyUs = policy / Double(ticks) * 1e6
        return BenchReport(mujoco: String(cString: mj_versionString()), trivialStepUs: trivialUs, loadMs: loadMs,
                           substepMsMean: substep / Double(ticks * mirror.substeps) * 1e3, substepMsMax: substepMax * 1e3,
                           policyUsMean: policyUs, ikUsMean: ik / Double(ticks) * 1e6 - policyUs,
                           tickMsMean: mean, tickMsP99: ticksMs[Int(Double(ticks) * 0.99)], tickMsMax: ticksMs.last ?? 0,
                           budgetFraction: mean / 20, fell: mirror.fell)
    }
}
