import Foundation
import RealityKit
import simd

/// Everything drawn for a world and a robot, under one root: the code the app runs and the code the Mac's offscreen renders run, so a picture from the Mac is of this and not of a stand-in.
@MainActor
final class WorldStage {
    private(set) var view = RobotView()
    /// The world's own look: HouseBuilder's, with its light. nil in Your Room, where the real room is the scene.
    private(set) var built: HouseBuilder.Built?
    private(set) var plan: Plan?
    private(set) var header: HouseHeader?
    /// What the safety fades: everything. Takes the OpacityComponent. Fixed for the space's life: a robot swapped in goes under it.
    let root = Entity()
    private(set) var houseShown = true
    private(set) var robotShown = true

    init() { root.addChild(view.root) }

    /// model: the simulation's, for which body is which and what its movables are. Read only here, before its thread starts or from its immutable parts.
    func load(library: AssetLibrary, world: String, robot: String, sim: WorldSim) async throws {
        if world != AssetLibrary.yourRoomID, built == nil {
            let folder = library.worldFolder(world)
            let asset = try await Task.detached(priority: .userInitiated) { try HouseAsset.load(folder.appendingPathComponent("visual.g1h")) }.value
            let house = try await HouseBuilder.build(asset)
            // HouseBuilder's axes (x east, y up, z = -north) under MuJoCo's world (z up, y north): a quarter turn about x.
            house.root.orientation = simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0))
            view.root.addChild(house.root)
            built = house
            plan = asset.header.plan
            header = asset.header
        }
        try await loadMoving(library: library, world: world, robot: robot, sim: sim)
    }

    /// Another robot in the same world, the house kept: a new view for the robot and the things that move, under the same root, with the house moved across.
    func swapRobot(library: AssetLibrary, world: String, robot: String, sim: WorldSim) async throws {
        let old = view
        let fresh = RobotView()
        if let built { fresh.root.addChild(built.root) }
        fresh.root.transform = old.root.transform
        fresh.root.isEnabled = old.root.isEnabled
        view = fresh
        try await loadMoving(library: library, world: world, robot: robot, sim: sim)
        fresh.root.isEnabled = old.root.isEnabled       // RobotView.load leaves a new view off until it's placed: this one already is
        old.root.removeFromParent()
        root.addChild(fresh.root)
        showHouse(houseShown)
        showRobot(robotShown)
    }

    /// The house's own look off or on, the robot and its things left as they are. Off, they're lit as anything in the real room is.
    func showHouse(_ on: Bool) {
        houseShown = on
        guard let built else { return }
        let lights = Set(built.probes.map { ObjectIdentifier($0.entity) } + [ObjectIdentifier(built.light)])
        for c in built.visual.children where c.name != "ibl" && !lights.contains(ObjectIdentifier(c)) { c.isEnabled = on }
        built.outdoors.isEnabled = on
        built.targets.isEnabled = on
        view.useWorldLight(on)
    }

    /// No robot: a tour of the house. Its simulation runs on, unseen and standing still.
    func showRobot(_ on: Bool) {
        robotShown = on
        view.showRobot(on)
    }

    private func loadMoving(library: AssetLibrary, world: String, robot: String, sim: WorldSim) async throws {
        let bodyIndex: (String) -> Int? = { name in
            let i = Int(mj_name2id(sim.m, Int32(mjOBJ_BODY.rawValue), name))
            return i >= 0 ? i : nil
        }
        if let house = built {
            let folder = library.worldFolder(world)
            if let light = house.visual.children.first(where: { $0.name == "ibl" }) {
                view.lightReceiver = ImageBasedLightReceiverComponent(imageBasedLight: light)
            }
            if !house.probes.isEmpty { view.probeNear = { house.probe(near: $0) } }
            let propsFile = folder.appendingPathComponent("props.g1h")
            if FileManager.default.fileExists(atPath: propsFile.path) {
                let props = try await Task.detached(priority: .userInitiated) { try HouseAsset.load(propsFile) }.value
                try await view.addProps(props, bodyIndex: bodyIndex)
            } else {
                addColliders(sim, movables: sim.worldInfo?.movables ?? [])
            }
        }
        try await view.load(robot: library.robotFolder(robot), bodyIndex: bodyIndex)
        view.anchorBody = sim.robot.pelvis
        // What grounds it: a wide soft pool under the body and a tight dark one under each foot.
        await view.addContactShadow(body: sim.robot.pelvis, size: 1.0, opacity: 0.42, robot: true)
        for foot in ["left_ankle_roll_link", "right_ankle_roll_link", "left_ankle_link", "right_ankle_link"] {
            if let b = bodyIndex(foot) { await view.addContactShadow(body: b, size: 0.42, opacity: 0.6, robot: true) }
        }
        for name in sim.worldInfo?.movables ?? [] {
            if let b = bodyIndex(name) { await view.addContactShadow(body: b, size: 0.5, opacity: 0.3) }
        }
    }

    /// Which marks a task puts in the world, nil for none.
    func showTask(_ task: WorldTask?, sim: WorldSim) {
        guard let task else {
            view.showTask(regions: [], bodies: [])
            return
        }
        let regions = task.regions.map { r in
            (center: SIMD3(Float(r.center[0]), Float(r.center[1]), Float(r.center[2])), half: SIMD3(Float(r.half[0]), Float(r.half[1]), Float(r.half[2])))
        }
        let bodies = task.needs.compactMap { name -> Int? in
            let i = Int(mj_name2id(sim.m, Int32(mjOBJ_BODY.rawValue), name))
            return i >= 0 ? i : nil
        }
        view.showTask(regions: regions, bodies: bodies)
    }

    private func addColliders(_ sim: WorldSim, movables: [String]) {
        let m = sim.m
        for name in movables {
            let b = mj_name2id(m, Int32(mjOBJ_BODY.rawValue), name)
            guard b >= 0 else { continue }
            for g in 0..<Int(m.pointee.ngeom) where m.pointee.geom_bodyid[g] == b {
                let s = m.pointee.geom_size + 3 * g, p = m.pointee.geom_pos + 3 * g, q = m.pointee.geom_quat + 4 * g, c = m.pointee.geom_rgba + 4 * g
                let mat = Int(m.pointee.geom_matid[g])
                let rgba: [Float] = mat >= 0 ? (0..<4).map { m.pointee.mat_rgba[4 * mat + $0] } : (0..<4).map { c[$0] }
                view.addCollider(body: Int(b), type: Int(m.pointee.geom_type[g]), size: SIMD3(Float(s[0]), Float(s[1]), Float(s[2])), pos: SIMD3(Float(p[0]), Float(p[1]), Float(p[2])),
                                 quat: simd_quatf(ix: Float(q[1]), iy: Float(q[2]), iz: Float(q[3]), r: Float(q[0])), rgba: rgba)
            }
        }
    }
}
