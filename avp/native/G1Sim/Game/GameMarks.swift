import Foundation
import RealityKit
import simd
#if canImport(UIKit)
import UIKit
#else
import AppKit
#endif

/// What the game draws in the world: a beacon on the next thing to pick up, a glow where it goes, a tag over it with the chore, the clock and the score,
/// confetti when a chore passes, a red ring when it fails, a ripple where something was dropped. Spatial sounds come from the same places.
///
/// Everything is a child of the world's root (RobotView.root, MuJoCo's frame, z up), so the room safety's fade and its switching the world off apply to all of it:
/// nothing here sets an opacity on the root or shows anything outside it. New effects only start while the world is fully shown (`visible`).
@MainActor
final class GameMarks {
    let root = Entity()
    private let beacon = Entity()
    private let halo: ModelEntity
    private let column: ModelEntity
    private let goal = Entity()
    private var goalBoxes: [ModelEntity] = []
    private let tag = Entity()
    private var tagText: ModelEntity?
    private var tagBack: ModelEntity?
    private var tagString = ""
    private var bits: [(e: ModelEntity, v: SIMD3<Float>, spin: SIMD3<Float>, life: Float)] = []
    private var rings: [(e: ModelEntity, age: Float, life: Float, grow: Float)] = []
    private var pulse: Float = 0
    private var sounds: [GameSound: AudioBufferResource] = [:]
    /// Off on the Mac, where nothing listens.
    var soundOn = true

    static let teal = PlatformColor(red: 0.20, green: 0.85, blue: 0.80, alpha: 1)
    static let gold = PlatformColor(red: 1.0, green: 0.80, blue: 0.25, alpha: 1)
    static let red = PlatformColor(red: 0.95, green: 0.25, blue: 0.22, alpha: 1)

    init() {
        root.name = "game"
        halo = ModelEntity(mesh: Self.ring(inner: 0.09, outer: 0.115), materials: [Self.glow(Self.teal, 0.9)])
        column = ModelEntity(mesh: .generateBox(size: SIMD3(0.012, 0.012, 0.45)), materials: [Self.glow(Self.teal, 0.55)])
        column.position = SIMD3(0, 0, 0.32)
        beacon.addChild(halo)
        beacon.addChild(column)
        beacon.isEnabled = false
        goal.isEnabled = false
        tag.isEnabled = false
        root.addChild(beacon)
        root.addChild(goal)
        root.addChild(tag)
    }

    /// Under the world's root, once per world.
    func attach(to world: Entity) {
        if root.parent !== world { world.addChild(root) }
    }

    func loadSounds() {
        for s in GameSound.allCases where sounds[s] == nil {
            if let b = s.buffer, let r = try? AudioBufferResource(buffer: b, configuration: .init()) { sounds[s] = r }
        }
    }

    // MARK: what's next

    /// The thing to take hold of (its position now), and where it goes. nil: nothing to point at.
    func point(at body: SIMD3<Float>?, held: Bool, regions: [TaskRegion], overGoal: Bool) {
        if let p = body, !held {
            beacon.isEnabled = true
            beacon.position = SIMD3(p.x, p.y, p.z + 0.02)
        } else {
            beacon.isEnabled = false
        }
        if goalBoxes.count != regions.count {
            for b in goalBoxes { b.removeFromParent() }
            goalBoxes = regions.map { r in
                let e = ModelEntity(mesh: .generateBox(size: SIMD3(Float(r.half[0]) * 2, Float(r.half[1]) * 2, Float(r.half[2]) * 2)), materials: [Self.glow(Self.teal, 0.18)])
                e.position = SIMD3(Float(r.center[0]), Float(r.center[1]), Float(r.center[2]))
                goal.addChild(e)
                return e
            }
        }
        goal.isEnabled = !regions.isEmpty
        let c = overGoal ? PlatformColor(red: 0.35, green: 0.95, blue: 0.45, alpha: 1) : Self.teal
        for b in goalBoxes { b.model?.materials = [Self.glow(c, overGoal ? 0.32 : 0.16 + 0.08 * pulse)] }
    }

    func clearPointing() {
        beacon.isEnabled = false
        goal.isEnabled = false
        for b in goalBoxes { b.removeFromParent() }
        goalBoxes = []
    }

    /// The tag over the chore: two short lines, turned to face the person. viewer: the person's eye in the world's frame.
    func showTag(_ lines: [String], at p: SIMD3<Float>, viewer: SIMD3<Float>?) {
        let s = lines.joined(separator: "\n")
        if s != tagString {
            tagString = s
            tagText?.removeFromParent()
            tagBack?.removeFromParent()
            let font = MeshResource.Font.systemFont(ofSize: 0.045, weight: .semibold)
            let mesh = MeshResource.generateText(s, extrusionDepth: 0.002, font: font, containerFrame: .zero, alignment: .center, lineBreakMode: .byWordWrapping)
            let text = ModelEntity(mesh: mesh, materials: [UnlitMaterial(color: .white)])
            let b = mesh.bounds
            text.position = SIMD3(-b.center.x, -b.center.y, 0.004)
            let back = ModelEntity(mesh: .generatePlane(width: b.extents.x + 0.06, height: b.extents.y + 0.04, cornerRadius: 0.02),
                                   materials: [Self.glow(PlatformColor(red: 0.05, green: 0.08, blue: 0.10, alpha: 1), 0.72)])
            tag.addChild(back)
            tag.addChild(text)
            tagText = text
            tagBack = back
        }
        tag.isEnabled = true
        tag.position = p
        // face the viewer, upright in the world: the text's +z towards them, its +y along the world's z
        var f = viewer.map { $0 - p } ?? SIMD3(0, -1, 0)
        f.z = 0
        if simd_length(f) < 1e-3 { f = SIMD3(0, -1, 0) }
        f = simd_normalize(f)
        let up = SIMD3<Float>(0, 0, 1), right = simd_cross(up, f)
        tag.orientation = simd_quatf(float3x3(right, up, f))
    }

    func hideTag() { tag.isEnabled = false }

    // MARK: moments

    /// Confetti from a point: a chore's done.
    func burst(at p: SIMD3<Float>, count: Int = 56) {
        let colours = [Self.teal, Self.gold, PlatformColor(red: 0.95, green: 0.45, blue: 0.65, alpha: 1), PlatformColor.white]
        var rng = SystemRandomNumberGenerator()
        for i in 0..<count {
            let size = Float.random(in: 0.012...0.022, using: &rng)
            let e = ModelEntity(mesh: .generateBox(size: SIMD3(size, size * 0.4, size)), materials: [UnlitMaterial(color: colours[i % colours.count])])
            e.position = p
            let a = Float.random(in: 0..<(2 * .pi), using: &rng), up = Float.random(in: 1.4...2.6, using: &rng), out = Float.random(in: 0.3...1.1, using: &rng)
            root.addChild(e)
            bits.append((e, SIMD3(cos(a) * out, sin(a) * out, up), SIMD3.random(in: -9...9, using: &rng), 1.4))
        }
        ring(at: p, colour: Self.gold, life: 0.8, grow: 2.2)
        play(.done, at: p)
    }

    /// A chore that failed: a red ring on the floor round the robot, and two falling notes.
    func fail(at p: SIMD3<Float>) {
        ring(at: SIMD3(p.x, p.y, 0.02), colour: Self.red, life: 1.2, grow: 3)
        ring(at: SIMD3(p.x, p.y, 0.02), colour: Self.red, life: 1.6, grow: 4.5)
        play(.fail, at: p)
    }

    /// Something fell where it shouldn't have.
    func dropped(at p: SIMD3<Float>) {
        ring(at: SIMD3(p.x, p.y, p.z + 0.01), colour: PlatformColor(red: 1, green: 0.55, blue: 0.2, alpha: 1), life: 0.9, grow: 3)
        play(.drop, at: p)
    }

    /// A short visual knock where the hand is, as a stand-in for a haptic: the headset has none.
    func nudge(at p: SIMD3<Float>, colour: PlatformColor? = nil) {
        ring(at: p, colour: colour ?? Self.teal, life: 0.35, grow: 1.6)
    }

    func play(_ s: GameSound, at p: SIMD3<Float>) {
        guard soundOn, let r = sounds[s] else { return }
        let e = Entity()
        e.position = p
        e.components.set(SpatialAudioComponent(gain: -4))
        root.addChild(e)
        let c = e.playAudio(r)
        c.completionHandler = { [weak e] in e?.removeFromParent() }
    }

    private func ring(at p: SIMD3<Float>, colour: PlatformColor, life: Float, grow: Float) {
        let e = ModelEntity(mesh: Self.ring(inner: 0.1, outer: 0.13), materials: [Self.glow(colour, 0.85)])
        e.position = p
        root.addChild(e)
        rings.append((e, 0, life, grow))
    }

    /// Each display frame.
    func update(dt: Float) {
        pulse = 0.5 + 0.5 * sin(Float(CACurrentMediaTime()) * 4)
        halo.scale = SIMD3(repeating: 1 + 0.18 * pulse)
        bits = bits.compactMap { b in
            var b = b
            b.life -= dt
            guard b.life > 0 else { b.e.removeFromParent(); return nil }
            b.v.z -= 4.5 * dt
            b.e.position += b.v * dt
            if b.e.position.z < 0.01 { b.e.position.z = 0.01; b.v *= 0.3 }
            b.e.orientation = simd_quatf(angle: simd_length(b.spin) * dt, axis: simd_normalize(b.spin)) * b.e.orientation
            if b.life < 0.4 { b.e.scale = SIMD3(repeating: b.life / 0.4) }
            return b
        }
        rings = rings.compactMap { r in
            var r = r
            r.age += dt
            guard r.age < r.life else { r.e.removeFromParent(); return nil }
            let k = r.age / r.life
            r.e.scale = SIMD3(repeating: 1 + r.grow * k)
            r.e.components.set(OpacityComponent(opacity: 1 - k))
            return r
        }
    }

    /// Advance the moving bits by a fixed time, for a still picture on the Mac.
    func advance(seconds: Float, step: Float = 1 / 60) {
        var t: Float = 0
        while t < seconds { update(dt: step); t += step }
    }

    func clearAll() {
        clearPointing()
        hideTag()
        for b in bits { b.e.removeFromParent() }
        for r in rings { r.e.removeFromParent() }
        bits = []
        rings = []
    }

    // MARK: making

    private static func glow(_ c: PlatformColor, _ alpha: Float) -> UnlitMaterial {
        var m = UnlitMaterial(color: c)
        m.blending = .transparent(opacity: .init(floatLiteral: alpha))
        return m
    }

    /// A flat ring in the world's floor plane (z up), both faces.
    private static func ring(inner: Float, outer: Float, segments: Int = 48) -> MeshResource {
        var pos: [SIMD3<Float>] = [], idx: [UInt32] = []
        for i in 0...segments {
            let a = Float(i) / Float(segments) * 2 * .pi
            pos.append(SIMD3(cos(a) * inner, sin(a) * inner, 0))
            pos.append(SIMD3(cos(a) * outer, sin(a) * outer, 0))
        }
        for i in 0..<segments {
            let a = UInt32(2 * i), b = a + 1, c = a + 2, d = a + 3
            idx += [a, b, d, a, d, c]       // up
            idx += [a, d, b, a, c, d]       // down
        }
        var desc = MeshDescriptor(name: "ring")
        desc.positions = MeshBuffers.Positions(pos)
        desc.primitives = .triangles(idx)
        return (try? MeshResource.generate(from: [desc])) ?? .generateSphere(radius: outer)
    }
}
