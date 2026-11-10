import Accelerate
import Foundation
import simd

/// y = W x + b.
func denseLayer(_ w: UnsafePointer<Float>, _ bias: UnsafePointer<Float>, _ rows: Int, _ cols: Int, _ x: UnsafePointer<Float>, _ y: UnsafeMutablePointer<Float>) {
    vDSP_mmul(w, 1, x, 1, y, 1, vDSP_Length(rows), 1, vDSP_Length(cols))
    vDSP_vadd(y, 1, bias, 1, y, 1, vDSP_Length(rows))
}

/// What keeps a robot up, or doesn't. Writes the motors' targets once per 50 Hz tick.
protocol Locomotion: AnyObject {
    func reset()
    func step(_ robot: Humanoid, _ d: UnsafeMutablePointer<mjData>)
    /// The walking network, rather than the standing one.
    var walking: Bool { get }
}

/// One robot in a compiled model, whatever else is in that model: joint addresses, the motor drivers' PD law at the physics rate, the policy at 50 Hz.
final class Humanoid {
    static let stepDt = 0.02
    let def: RobotDefinition
    let m: UnsafeMutablePointer<mjModel>
    let qadr: [Int], vadr: [Int], act: [Int]
    private(set) var handQ: [[Int]] = [], handV: [[Int]] = [], handA: [[Int]] = []
    let rootQ: Int, rootV: Int, pelvis: Int
    /// The net driving it now: `ownLoco`, or `armsLoco` while arms are copied (`useArmsNet`).
    private(set) var loco: Locomotion
    let ownLoco: Locomotion
    let armsLoco: Locomotion?
    private(set) var onArmsNet = false
    /// Across a switch of nets the arms' targets can go from where they were held to the new net's over this many policy steps (`useArmsNet`). 0: at once, as the firmware
    /// hands over (sim/mujoco-web: a fresh history, nothing blended). Measured (g1sim-check armswitch, 60 switches standing, walking, turning): 0 needs the balance help least,
    /// 0.5% of the time against 1.4% at 10 steps and 8% at 100; blending the legs too fell 24 of 60 at 50 steps. Never blended: 0.2%.
    static var switchBlendSteps = 0
    private var blendFrom: [Double]?
    private var blendStep = 0
    /// A policy step since it was placed: before the first, a switch is a choice, with nothing to blend from.
    private var stepped = false
    var target: [Double]
    var armActive = false
    var armTarget: [[Double]]
    var handTarget: [[Double]]
    var cmd = SIMD3<Double>(0, 0, 0)
    var height: Double
    /// Motors under arm override, by whether each is one of the arms'.
    private let armOf: [(side: Int, k: Int)?]
    /// Substeps between policy steps for a robot whose policy keeps its own rate (`locomotion.policy_dt`); 0: once per tick, from `policyStep`.
    let policyEvery: Int
    private var substepClock = 0

    init(model: UnsafeMutablePointer<mjModel>, definition: RobotDefinition, folder: URL) throws {
        m = model
        def = definition
        func id(_ type: mjtObj, _ n: String) throws -> Int {
            let i = Int(mj_name2id(model, Int32(type.rawValue), n))
            if i < 0 { throw NSError(domain: "Humanoid", code: 2, userInfo: [NSLocalizedDescriptionKey: "\(definition.id): no \(n) in the model"]) }
            return i
        }
        qadr = try definition.motors.map { Int(model.pointee.jnt_qposadr[try id(mjOBJ_JOINT, $0 + "_joint")]) }
        vadr = try definition.motors.map { Int(model.pointee.jnt_dofadr[try id(mjOBJ_JOINT, $0 + "_joint")]) }
        if definition.isMime {
            act = []
        } else {
            act = try definition.motors.map { try id(mjOBJ_ACTUATOR, $0) }
        }
        for side in sideNames where !definition.handJoints.isEmpty {
            let names = definition.handJoints.map { "\(side)_hand_\($0)" }
            handQ.append(try names.map { Int(model.pointee.jnt_qposadr[try id(mjOBJ_JOINT, $0 + "_joint")]) })
            handV.append(try names.map { Int(model.pointee.jnt_dofadr[try id(mjOBJ_JOINT, $0 + "_joint")]) })
            handA.append(try names.map { try id(mjOBJ_ACTUATOR, $0) })
        }
        let root = try id(mjOBJ_JOINT, "floating_base_joint")
        rootQ = Int(model.pointee.jnt_qposadr[root])
        rootV = Int(model.pointee.jnt_dofadr[root])
        pelvis = try id(mjOBJ_BODY, "pelvis")
        target = definition.defaultQ
        height = definition.standHeight
        armTarget = definition.armMotors.map { [Double](repeating: 0, count: $0.count) }
        handTarget = [[Double]](repeating: [Double](repeating: 0, count: definition.handJoints.count), count: 2)
        var map = [(side: Int, k: Int)?](repeating: nil, count: definition.motors.count)
        for (s, arm) in definition.armMotors.enumerated() { for (k, i) in arm.enumerated() { map[i] = (s, k) } }
        armOf = map
        policyEvery = definition.locomotion.policyDt.map { max(1, Int(($0 / model.pointee.opt.timestep).rounded())) } ?? 0
        switch definition.locomotion.type {
        case "groot": ownLoco = try GrootLocomotion(definition, folder)
        case "mlp_816": ownLoco = try ArmSdkLocomotion(definition, folder)
        case "lstm_phase": ownLoco = try PhaseLSTMLocomotion(definition, folder)
        case "mlp_gait": ownLoco = try GaitMLPLocomotion(definition, folder)
        case "r1_gait": ownLoco = try R1GaitLocomotion(definition, folder)
        case "x1_dh": ownLoco = try X1Locomotion(definition, folder)
        case "mlp_velocity": ownLoco = try VelocityMLPLocomotion(definition, folder)
        case "mime": ownLoco = MimeLocomotion(definition)
        default: throw NSError(domain: "Humanoid", code: 3, userInfo: [NSLocalizedDescriptionKey: "\(definition.id): no locomotion \(definition.locomotion.type)"])
        }
        if let arms = definition.locomotionArms {
            guard arms.type == "r1_gait", arms.policyDt == definition.locomotion.policyDt else {
                throw NSError(domain: "Humanoid", code: 3, userInfo: [NSLocalizedDescriptionKey: "\(definition.id): an arms net must be r1_gait, at the same rate"])
            }
            armsLoco = try R1GaitLocomotion(definition, folder, spec: arms)
        } else {
            armsLoco = nil
        }
        loco = ownLoco
    }

    /// The arms net while a person's arms are copied (or it waves), its own otherwise; nothing for a robot with one net. The new net starts with a fresh history from
    /// where the robot is, its last action zero, as the firmware hands over between 830 and 831; with `switchBlendSteps` the arms' targets go from where they were held.
    /// blend false: at once, as the parity check runs it.
    func useArmsNet(_ on: Bool, _ d: UnsafeMutablePointer<mjData>, blend: Bool = true) {
        guard let armsLoco, on != onArmsNet else { return }
        onArmsNet = on
        loco = on ? armsLoco : ownLoco
        loco.reset()
        guard blend, stepped, Self.switchBlendSteps > 0 else { blendFrom = nil; return }
        var from = target      // mid-blend, where the last one had got to
        for i in 0..<def.motors.count where armOf[i] != nil && blendFrom == nil { from[i] = d.pointee.qpos[qadr[i]] }
        blendFrom = from
        blendStep = 0
    }

    /// One step of whichever net is driving, then the blend after a switch.
    private func stepLoco(_ d: UnsafeMutablePointer<mjData>) {
        loco.step(self, d)
        stepped = true
        guard let from = blendFrom else { return }
        blendStep += 1
        let k = Double(blendStep) / Double(Self.switchBlendSteps)
        for i in 0..<target.count where armOf[i] != nil { target[i] = from[i] + (target[i] - from[i]) * k }
        if blendStep >= Self.switchBlendSteps { blendFrom = nil }
    }

    private func resetLoco() {
        ownLoco.reset()
        armsLoco?.reset()
        blendFrom = nil
        stepped = false
    }

    var walkingPolicy: Bool { loco.walking }

    func yaw(_ d: UnsafeMutablePointer<mjData>) -> Double {
        let q = d.pointee.qpos + rootQ + 3
        return atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]))
    }

    func place(_ d: UnsafeMutablePointer<mjData>, x: Double, y: Double, yaw: Double, floor: Double = 0) {
        let q = d.pointee.qpos!, v = d.pointee.qvel!
        q[rootQ] = x; q[rootQ + 1] = y; q[rootQ + 2] = def.placeZ + floor
        q[rootQ + 3] = cos(yaw / 2); q[rootQ + 4] = 0; q[rootQ + 5] = 0; q[rootQ + 6] = sin(yaw / 2)
        for i in 0..<def.motors.count { q[qadr[i]] = def.defaultQ[i]; v[vadr[i]] = 0 }
        for i in 0..<6 { v[rootV + i] = 0 }
        for s in 0..<handQ.count {
            for k in 0..<handQ[s].count { q[handQ[s][k]] = 0; v[handV[s][k]] = 0 }
        }
        target = def.defaultQ
        substepClock = 0
        resetLoco()
    }

    func resetCommands() {
        armActive = false
        height = def.standHeight
        cmd = .zero
        handTarget = handTarget.map { [Double](repeating: 0, count: $0.count) }
        substepClock = 0
        resetLoco()
    }

    /// The policy's half of a tick. A robot whose policy keeps its own rate is stepped from `applyPD` instead, on the substep clock.
    func policyStep(_ d: UnsafeMutablePointer<mjData>) { if policyEvery == 0 { stepLoco(d) } }

    func applyPD(_ d: UnsafeMutablePointer<mjData>) {
        if def.isMime { return }
        if policyEvery > 0 {
            if substepClock % policyEvery == 0 { stepLoco(d) }
            substepClock += 1
        }
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!, ctrl = d.pointee.ctrl!, bias = d.pointee.qfrc_bias!
        for i in 0..<def.motors.count {
            if armActive, let a = armOf[i] {
                ctrl[act[i]] = def.overrideKp * (armTarget[a.side][a.k] - qpos[qadr[i]]) - def.overrideKd * qvel[vadr[i]] + bias[vadr[i]]
            } else {
                ctrl[act[i]] = def.kp[i] * (target[i] - qpos[qadr[i]]) - def.kd[i] * qvel[vadr[i]]
            }
        }
        for p in def.anklePairs {
            // joint-space stiffness, motor-space damping (r1.py, sim/mujoco-web's BaseDriver.pairPD)
            let (a, b) = (p.a, p.b), mm = p.m
            let det = mm[0] * mm[3] - mm[1] * mm[2]
            let mi = [mm[3] / det, -mm[1] / det, -mm[2] / det, mm[0] / det]
            let kdA = def.kd[a] * mm[0] * mm[0] + def.kd[b] * mm[2] * mm[2], kdB = def.kd[a] * mm[1] * mm[1] + def.kd[b] * mm[3] * mm[3]
            let dqa = qvel[vadr[a]], dqb = qvel[vadr[b]]
            let ta = kdA * (mi[0] * dqa + mi[1] * dqb), tb = kdB * (mi[2] * dqa + mi[3] * dqb)
            ctrl[act[a]] = def.kp[a] * (target[a] - qpos[qadr[a]]) - (mi[0] * ta + mi[2] * tb)
            ctrl[act[b]] = def.kp[b] * (target[b] - qpos[qadr[b]]) - (mi[1] * ta + mi[3] * tb)
        }
        for s in 0..<handQ.count {
            for k in 0..<handQ[s].count {
                ctrl[handA[s][k]] = def.handKp * (handTarget[s][k] - qpos[handQ[s][k]]) - def.handKd * qvel[handV[s][k]]
            }
        }
    }

    /// Each hand's joints, each finger as curled as the person's own. A pinch closes thumb, index and middle on each other, as a grip does.
    func handPose(side: Int, closed: Double, curls: [Double]?) -> [Double] {
        guard def.handJoints.count == 20 else {
            // another hand: every finger's joints towards a fist by how closed the hand is. Each finger as the person's own needs a map of its own (below, for the five-finger Dex5).
            return def.handClosedLeft.map { $0 * max(closed, (curls?.reduce(0, +) ?? 0) / 5) }
        }
        var grip = def.handClosedLeft
        if side == 1 { grip[def.handMirrorIndex] = -grip[def.handMirrorIndex] }
        var out = [Double](repeating: 0, count: 20)
        for i in 0..<5 {
            let curl = curls?[i] ?? closed
            let amount = i <= 2 ? max(curl, closed) : curl
            for k in 0..<4 { out[4 * i + k] = grip[4 * i + k] * amount }
        }
        return out
    }
}

/// GR00T-WholeBodyControl's two networks, on any robot that has the G1's 29 motors: g1.py's _groot_step.
final class GrootLocomotion: Locomotion {
    private let balance: Policy, walk: Policy
    private let lo: SIMD3<Double>, hi: SIMD3<Double>
    private var action = [Float](repeating: 0, count: Policy.outputSize)
    private var history = [Float](repeating: 0, count: Policy.inputSize)
    private var fresh = true
    private(set) var walking = false

    init(_ def: RobotDefinition, _ folder: URL) throws {
        balance = try Policy(contentsOf: folder.appendingPathComponent(def.locomotion.balance ?? ""))
        walk = try Policy(contentsOf: folder.appendingPathComponent(def.locomotion.walk ?? ""))
        let l = def.locomotion.cmdLo ?? [0, 0, 0], h = def.locomotion.cmdHi ?? [0, 0, 0]
        lo = SIMD3(l[0], l[1], l[2])
        hi = SIMD3(h[0], h[1], h[2])
    }

    func reset() {
        action = [Float](repeating: 0, count: Policy.outputSize)
        fresh = true
    }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        var rot = [mjtNum](repeating: 0, count: 9)
        mju_quat2Mat(&rot, qpos + r.rootQ + 3)
        let clipped = simd_clamp(r.cmd, lo, hi)
        var o = [Float](repeating: 0, count: Policy.frameSize)
        o[0] = Float(clipped.x * 2); o[1] = Float(clipped.y * 2); o[2] = Float(clipped.z * 0.25)
        o[3] = Float(r.height)
        for i in 0..<3 { o[7 + i] = Float(qvel[r.rootV + 3 + i] * 0.25) }
        o[10] = Float(-rot[6]); o[11] = Float(-rot[7]); o[12] = Float(-rot[8])     // rot.T @ (0, 0, -1): minus the third row
        for i in 0..<29 {
            o[13 + i] = Float(qpos[r.qadr[i]] - r.def.defaultQ[i])
            o[42 + i] = Float(qvel[r.vadr[i]] * 0.05)
        }
        for i in 0..<15 { o[71 + i] = action[i] }
        if fresh {
            history = [Float](repeating: 0, count: Policy.inputSize)
        } else {
            history.withUnsafeMutableBufferPointer { h in
                _ = memmove(h.baseAddress!, h.baseAddress! + Policy.frameSize, (Policy.inputSize - Policy.frameSize) * MemoryLayout<Float>.size)
            }
        }
        fresh = false
        history.replaceSubrange((Policy.inputSize - Policy.frameSize)..<Policy.inputSize, with: o)
        walking = simd_length(clipped) >= 0.05
        let net = walking ? walk : balance
        history.withUnsafeBufferPointer { h in
            action.withUnsafeMutableBufferPointer { a in net.run(h.baseAddress!, a.baseAddress!) }
        }
        r.target = r.def.defaultQ
        for i in 0..<15 { r.target[i] = r.def.defaultQ[i] + Double(action[i]) * 0.25 }
    }
}

/// Unitree's R1 arm-SDK locomotion ("816"): legs and waist only, the arms are ours. r1.py's _frame and policy_step: gyro, gravity, command, q - default and dq in Isaac's order, last action; ten frames.
final class ArmSdkLocomotion: Locomotion {
    private let net: MLP
    private let memory: Int, frameSize: Int, nd: Int
    private let aidx: [Int], defaultIsaac: [Double], scaleIsaac: [Double], dof: [Int], actIdx: [Int], cmdScale: [Double]
    private var last: [Float]
    private var history: [Float]
    private var output: [Float]
    private var command = SIMD3<Float>(0, 0, 0)
    private var fresh = true
    private(set) var walking = false

    init(_ def: RobotDefinition, _ folder: URL) throws {
        let s = def.locomotion
        net = try MLP(contentsOf: folder.appendingPathComponent(s.policy ?? ""), shapes: s.layers ?? [])
        memory = s.memory ?? 10
        aidx = s.actionIdx ?? []
        nd = aidx.count
        defaultIsaac = s.defaultIsaac ?? []
        scaleIsaac = s.scaleIsaac ?? []
        dof = s.controlDof ?? []
        actIdx = s.controlAct ?? []
        cmdScale = s.cmdScale ?? [0, 0, 0]
        frameSize = 9 + 2 * nd + dof.count
        last = [Float](repeating: 0, count: dof.count)
        history = [Float](repeating: 0, count: memory * frameSize)
        output = [Float](repeating: 0, count: net.outputs)
    }

    func reset() {
        fresh = true
        last = [Float](repeating: 0, count: dof.count)
        command = .zero
    }

    private func frame(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) -> [Float] {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        var rot = [mjtNum](repeating: 0, count: 9)
        mju_quat2Mat(&rot, qpos + r.rootQ + 3)
        var f = [Float](repeating: 0, count: frameSize)
        for i in 0..<3 { f[i] = Float(qvel[r.rootV + 3 + i]) }
        f[3] = Float(-rot[6]); f[4] = Float(-rot[7]); f[5] = Float(-rot[8])
        f[6] = command.x; f[7] = command.y; f[8] = command.z
        for i in 0..<nd {
            let slot = aidx[i]
            // Python casts the float32 default to double and subtracts, then stores float32
            f[9 + slot] = Float(qpos[r.qadr[i]] - defaultIsaac[slot])
            f[9 + nd + slot] = Float(qvel[r.vadr[i]])
        }
        for k in 0..<last.count { f[9 + 2 * nd + k] = last[k] }
        return f
    }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        if fresh {
            let f0 = frame(r, d)
            for k in 0..<memory { history.replaceSubrange((k * frameSize)..<((k + 1) * frameSize), with: f0) }
            fresh = false
        }
        func shaped(_ v: Double, _ m: Double) -> Float {
            guard v.isFinite, m != 0 else { return 0 }
            return Float(min(max(v / m, -1), 1) * m)
        }
        command = SIMD3(shaped(r.cmd.x, cmdScale[0]), shaped(r.cmd.y, cmdScale[1]), shaped(r.cmd.z, cmdScale[2]))
        walking = simd_length(SIMD3<Double>(Double(command.x), Double(command.y), Double(command.z))) >= 0.05
        let f = frame(r, d)
        history.withUnsafeMutableBufferPointer { h in
            _ = memmove(h.baseAddress!, h.baseAddress! + frameSize, (memory - 1) * frameSize * MemoryLayout<Float>.size)
        }
        history.replaceSubrange(((memory - 1) * frameSize)..<(memory * frameSize), with: f)
        history.withUnsafeBufferPointer { h in
            output.withUnsafeMutableBufferPointer { o in net.run(h.baseAddress!, o.baseAddress!) }
        }
        for k in 0..<last.count { last[k] = output[k] }
        r.target = r.def.defaultQ
        for k in 0..<dof.count { r.target[dof[k]] = defaultIsaac[actIdx[k]] + Double(last[k]) * scaleIsaac[actIdx[k]] }
    }
}

/// unitree_rl_gym's walking policies: their legs only, a gait clock of its own, and a memory. deploy_mujoco.py's observation: gyro, gravity, command, leg positions and speeds, last action, sin and cos of the phase. It always steps.
final class PhaseLSTMLocomotion: Locomotion {
    let net: LSTMPolicy
    private let s: RobotDefinition.LocomotionSpec
    private let legs: Int
    private var action: [Float]
    private var tick = 0
    private var o: [Float]
    private(set) var walking = true
    private let lo: SIMD3<Double>, hi: SIMD3<Double>

    init(_ def: RobotDefinition, _ folder: URL) throws {
        s = def.locomotion
        net = try LSTMPolicy(contentsOf: folder.appendingPathComponent(s.policy ?? ""), inputs: s.lstmInputs ?? 0, hidden: s.lstmHidden ?? 0, layers: s.layers ?? [])
        legs = s.legs ?? 0
        action = [Float](repeating: 0, count: legs)
        o = [Float](repeating: 0, count: s.lstmInputs ?? 0)
        let l = s.cmdLo ?? [0, 0, 0], h = s.cmdHi ?? [0, 0, 0]
        lo = SIMD3(l[0], l[1], l[2])
        hi = SIMD3(h[0], h[1], h[2])
    }

    func reset() {
        net.reset()
        action = [Float](repeating: 0, count: legs)
        tick = 0
    }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        let q = qpos + r.rootQ + 3
        let (w, x, y, z) = (q[0], q[1], q[2], q[3])
        let cmd = simd_clamp(r.cmd, lo, hi)
        let scale = s.cmdScale ?? [1, 1, 1]
        let period = s.phasePeriod ?? 0.8
        let phase = (Double(tick) * Humanoid.stepDt).truncatingRemainder(dividingBy: period) / period
        let ang = s.angVelScale ?? 1, pos = s.dofPosScale ?? 1, vel = s.dofVelScale ?? 1
        for k in 0..<3 { o[k] = Float(qvel[r.rootV + 3 + k] * ang) }
        o[3] = Float(2 * (-z * x + w * y)); o[4] = Float(-2 * (z * y + w * x)); o[5] = Float(1 - 2 * (w * w + z * z))
        o[6] = Float(cmd.x * scale[0]); o[7] = Float(cmd.y * scale[1]); o[8] = Float(cmd.z * scale[2])
        for i in 0..<legs {
            o[9 + i] = Float((qpos[r.qadr[i]] - r.def.defaultQ[i]) * pos)
            o[9 + legs + i] = Float(qvel[r.vadr[i]] * vel)
            o[9 + 2 * legs + i] = action[i]
        }
        o[9 + 3 * legs] = Float(sin(2 * .pi * phase))
        o[10 + 3 * legs] = Float(cos(2 * .pi * phase))
        o.withUnsafeBufferPointer { op in
            action.withUnsafeMutableBufferPointer { a in net.run(op.baseAddress!, a.baseAddress!) }
        }
        r.target = r.def.defaultQ
        let gain = s.actionScale ?? 0.25
        for i in 0..<legs { r.target[i] = r.def.defaultQ[i] + Double(action[i]) * gain }
        tick += 1
    }
}

/// The R1 firmware's gait scheme, as sim/mujoco-web's R1GaitDriver runs it: the AIR's 831 LocomotionArmsdk (legs only, arms free) and 830 Locomotion20Dofs.
/// Frame = gyro, gravity, command, q - default and dq over the policy's joints in obs order, last action; ten frames. Command: dead band, the vel_range,
/// turning cut while it walks (angular coupling), a slew per axis.
final class R1GaitLocomotion: Locomotion {
    private let net: MLP
    private let memory: Int, nd: Int, na: Int, frameSize: Int
    private let perm: [Int], actIdx: [Int], motorOf: [Int], def: [Double], scale: Double, vr: [Double], vxLimit: Double, coupling: Double, deadband: Double, acc: [Double]
    private var history: [Float]
    private var last: [Float]
    private var output: [Float]
    private var cmd = SIMD3<Double>(0, 0, 0)
    private var fresh = true
    private(set) var walking = false

    init(_ d: RobotDefinition, _ folder: URL, spec: RobotDefinition.LocomotionSpec? = nil) throws {
        let s = spec ?? d.locomotion
        net = try MLP(contentsOf: folder.appendingPathComponent(s.policy ?? ""), shapes: s.layers ?? [])
        memory = s.memory ?? 10
        perm = s.obsIdx ?? []
        actIdx = s.gaitActIdx ?? []
        motorOf = s.policyMotor ?? []
        def = s.defaultPolicy ?? []
        scale = s.actionScale ?? 0.25
        vr = s.velRange ?? [-1, 1, -1, 1, -1, 1]
        vxLimit = s.vxLimit ?? 1
        coupling = s.coupling ?? 0
        deadband = s.deadband ?? 0
        acc = s.acc ?? [1e9, 1e9, 1e9, 1e9, 1e9, 1e9]
        nd = perm.count
        na = actIdx.count
        frameSize = 9 + 2 * nd + na
        history = [Float](repeating: 0, count: memory * frameSize)
        last = [Float](repeating: 0, count: na)
        output = [Float](repeating: 0, count: net.outputs)
    }

    func reset() {
        fresh = true
        last = [Float](repeating: 0, count: na)
        cmd = .zero
    }

    /// m/s and rad/s in, through the firmware's stick path.
    private func command(_ want: SIMD3<Double>) {
        let m = [vxLimit, max(abs(vr[2]), abs(vr[3])), max(abs(vr[4]), abs(vr[5]))]
        func db(_ v: Double) -> Double { abs(v) >= deadband ? v : 0 }
        let sx = db(min(max(want.x / m[0], -1), 1)), sy = db(min(max(want.y / m[1], -1), 1)), sw = db(min(max(want.z / m[2], -1), 1))
        let vx = sx >= 0 ? vxLimit * sx : abs(sx) * vr[0]
        let vy = sy >= 0 ? vr[3] * sy : abs(sy) * vr[2]
        let k = 1 - coupling * min((vx * vx + vy * vy).squareRoot() / (vxLimit * vxLimit + vr[3] * vr[3]).squareRoot(), 1)
        let wz = sw >= 0 ? sw * vr[5] * k : abs(sw) * vr[4] * k
        func ramp(_ n: Double, _ o: Double, _ up: Double, _ dn: Double) -> Double {
            let lim = abs(n) > abs(o) ? up : dn, d = n - o
            return o + (d <= 0 ? max(d, -lim) : min(d, lim))
        }
        cmd = SIMD3(ramp(vx, cmd.x, acc[0], acc[1]), ramp(vy, cmd.y, acc[2], acc[3]), ramp(wz, cmd.z, acc[4], acc[5]))
    }

    private func frame(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) -> [Float] {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        var rot = [mjtNum](repeating: 0, count: 9)
        mju_quat2Mat(&rot, qpos + r.rootQ + 3)
        var f = [Float](repeating: 0, count: frameSize)
        for i in 0..<3 { f[i] = Float(qvel[r.rootV + 3 + i]) }
        f[3] = Float(-rot[6]); f[4] = Float(-rot[7]); f[5] = Float(-rot[8])
        f[6] = Float(cmd.x); f[7] = Float(cmd.y); f[8] = Float(cmd.z)
        for k in 0..<nd {
            let p = perm[k], m = motorOf[p]
            f[9 + k] = Float(qpos[r.qadr[m]] - def[p])
            f[9 + nd + k] = Float(qvel[r.vadr[m]])
        }
        for k in 0..<na { f[9 + 2 * nd + k] = last[k] }
        return f
    }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        if fresh {
            let f0 = frame(r, d)
            for k in 0..<memory { history.replaceSubrange((k * frameSize)..<((k + 1) * frameSize), with: f0) }
            fresh = false
        }
        command(r.cmd)
        walking = simd_length(cmd) >= 0.05
        let f = frame(r, d)
        history.withUnsafeMutableBufferPointer { h in
            _ = memmove(h.baseAddress!, h.baseAddress! + frameSize, (memory - 1) * frameSize * MemoryLayout<Float>.size)
        }
        history.replaceSubrange(((memory - 1) * frameSize)..<(memory * frameSize), with: f)
        history.withUnsafeBufferPointer { h in
            output.withUnsafeMutableBufferPointer { o in net.run(h.baseAddress!, o.baseAddress!) }
        }
        for k in 0..<na { last[k] = output[k] }
        r.target = r.def.defaultQ
        for p in 0..<nd { r.target[motorOf[p]] = def[p] }
        for k in 0..<na { let p = actIdx[k]; r.target[motorOf[p]] = def[p] + Double(last[k]) * scale }
    }
}

/// booster_gym's deployed policy for the T1: a plain network, a smoothed command, a gait clock that stops when the command is zero. deploy/utils/policy.py.
final class GaitMLPLocomotion: Locomotion {
    private let net: MLP
    private let first: Int, legs: Int, frequency: Double, velScale: Double, gain: Double
    private let lo: SIMD3<Double>, hi: SIMD3<Double>
    private var action: [Float]
    private var raw: [Float]
    private var o = [Float](repeating: 0, count: 47)
    private var smoothed = SIMD3<Double>(0, 0, 0)
    private var now = 0.0
    private(set) var walking = false

    init(_ def: RobotDefinition, _ folder: URL) throws {
        let s = def.locomotion
        net = try MLP(contentsOf: folder.appendingPathComponent(s.policy ?? ""), shapes: s.layers ?? [])
        first = s.firstLeg ?? 0
        legs = s.legs ?? 0
        frequency = s.gaitFrequency ?? 1
        velScale = s.dofVelScale ?? 1
        gain = s.actionScale ?? 1
        action = [Float](repeating: 0, count: legs)
        raw = action
        let l = s.cmdLo ?? [0, 0, 0], h = s.cmdHi ?? [0, 0, 0]
        lo = SIMD3(l[0], l[1], l[2])
        hi = SIMD3(h[0], h[1], h[2])
    }

    func reset() {
        action = [Float](repeating: 0, count: legs)
        smoothed = .zero
        now = 0
    }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        let qpos = d.pointee.qpos!, qvel = d.pointee.qvel!
        let q = qpos + r.rootQ + 3
        let (w, x, y, z) = (q[0], q[1], q[2], q[3])
        let dt = Humanoid.stepDt
        smoothed += simd_clamp(simd_clamp(r.cmd, lo, hi) - smoothed, V3(repeating: -dt), V3(repeating: dt))
        let moving = simd_length(smoothed) >= 1e-5
        let f = moving ? frequency : 0
        let process = (now * f).truncatingRemainder(dividingBy: 1)
        let on = f > 1e-8
        o[0] = Float(2 * (-z * x + w * y)); o[1] = Float(-2 * (z * y + w * x)); o[2] = Float(1 - 2 * (w * w + z * z))
        for k in 0..<3 { o[3 + k] = Float(qvel[r.rootV + 3 + k]) }
        o[6] = on ? Float(smoothed.x) : 0; o[7] = on ? Float(smoothed.y) : 0; o[8] = on ? Float(smoothed.z) : 0
        o[9] = on ? Float(cos(2 * .pi * process)) : 0
        o[10] = on ? Float(sin(2 * .pi * process)) : 0
        for i in 0..<legs {
            o[11 + i] = Float(qpos[r.qadr[first + i]] - r.def.defaultQ[first + i])
            o[23 + i] = Float(qvel[r.vadr[first + i]] * velScale)
            o[35 + i] = action[i]
        }
        o.withUnsafeBufferPointer { op in
            raw.withUnsafeMutableBufferPointer { a in net.run(op.baseAddress!, a.baseAddress!) }
        }
        for i in 0..<legs { action[i] = min(max(raw[i], -1), 1) }
        r.target = r.def.defaultQ
        for i in 0..<legs { r.target[first + i] = r.def.defaultQ[first + i] + Double(action[i]) * gain }
        walking = moving
        now += dt
    }
}

/// No balance at all: the robot is a puppet moved through its poses, for a robot nobody has a policy for. Never offered as anything else: `RobotDefinition.balance` says "mime" and the menu says so.
final class MimeLocomotion: Locomotion {
    private let def: RobotDefinition
    private var phase = 0.0
    private(set) var walking = false

    init(_ def: RobotDefinition) { self.def = def }

    func reset() { phase = 0; walking = false }

    func step(_ r: Humanoid, _ d: UnsafeMutablePointer<mjData>) {
        walking = simd_length(r.cmd) > 0.03
    }
}
