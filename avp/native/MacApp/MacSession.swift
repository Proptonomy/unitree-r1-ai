import QuartzCore
import RealityKit
import simd
import SwiftUI

/// One open world on the Mac, as RoomSession is on the headset, without ARKit, immersion or the room safety (there's no real room around a Mac to keep
/// anyone safe in). Each display frame: copy the latest poses, place the world, move the camera to the person's eyes, run the game, fold the panel.
@MainActor
final class MacSession {
    let stage = WorldStage()
    let person = MacPerson()
    let camera: PerspectiveCamera = {
        let c = PerspectiveCamera()
        c.camera.fieldOfViewInDegrees = 70
        c.camera.near = 0.05
        c.camera.far = 120
        return c
    }()
    /// Everything in the person's room: the stage, the camera, the hands.
    let root = Entity()
    /// Where the person's hands are: a ring for the one the pointer moves, a dot for the other.
    private let handMarks: [ModelEntity] = (0..<2).map { _ in
        let e = ModelEntity(mesh: .generateSphere(radius: 0.012), materials: [UnlitMaterial(color: .white)])
        e.isEnabled = false
        return e
    }
    /// Your Room on a Mac: there's no real room, so a plain floor stands in for it.
    private let plainFloor: ModelEntity = {
        var m = PhysicallyBasedMaterial()
        m.baseColor = .init(tint: PlatformColor(white: 0.78, alpha: 1))
        m.roughness = 0.9
        let e = ModelEntity(mesh: .generatePlane(width: 30, depth: 30), materials: [m])
        e.isEnabled = false
        return e
    }()

    /// Invisible boxes on what a hand can grip, moved with their bodies each frame, so the pointer can land on them (the headset's hands need none).
    private var grabTargets: [(body: Int, entity: Entity)] = []
    /// What the pointer is on, for the hand line: a movable's name, "table", or nil.
    private(set) var pointing: String?
    /// When a step was last refused, and why: the hand line says so for a moment.
    private(set) var blockedAt = -10.0
    /// Where the wrist goes for the palm to be over a thing: back along the fingers, and up.
    var palmBack = 0.07, palmUp = 0.04
    private(set) var loop: SimLoop?
    private(set) var sim: WorldSim?
    private var clear: Clearance?
    private var appliedVersion = -1
    private var shownTask: String?
    private var lookedFor: String?
    private var lookAtAfter: (String, Double, RoomFrame)?
    private var lastFrame = CACurrentMediaTime()
    private var inWorld = false
    private var pendingTask: String?
    private var switching = false
    /// When the world last moved under the person (a jump, a reset, a task's start): the window dips to black for a moment, as the headset fades.
    private(set) var movedAt = -10.0

    init() {
        root.addChild(stage.root)
        root.addChild(camera)
        for h in handMarks { root.addChild(h) }
        root.addChild(plainFloor)
    }

    func open(model: AppModel) async throws {
        guard let library = model.library else { throw NSError(domain: "RobotWorld", code: 1, userInfo: [NSLocalizedDescriptionKey: "G1Assets is missing from the app"]) }
        model.loading = true
        defer { model.loading = false }
        inWorld = model.inWorld
        let world = model.currentWorld
        let worldID = model.worldID, robotID = model.physicsRobot
        let tour = model.tour
        if tour { model.copyArms = false; model.walk = .stay; model.viewChoice = .behind; model.touch = false }
        let clear = worldID == AssetLibrary.yourRoomID ? nil : try? Clearance(data: Data(contentsOf: library.worldFolder(worldID).appendingPathComponent("physics/clearance.bin")))
        self.clear = clear
        let sim = try await Task.detached(priority: .userInitiated) { () -> WorldSim in
            guard let url = library.model(robot: robotID, world: worldID) else {
                throw NSError(domain: "RobotWorld", code: 2, userInfo: [NSLocalizedDescriptionKey: "\(robotID) hasn't been built for this world"])
            }
            let s = try WorldSim(model: url, robotFolder: library.robotFolder(robotID), world: world, clearance: clear)
            s.setFootFriction(1.2)
            s.armAccelLimit = WorldSim.gentleArmAccel
            if tour { s.ahead = 0 }
            return s
        }.value
        try await stage.load(library: library, world: worldID, robot: robotID, sim: sim)
        stage.showRobot(!tour)
        stage.showHouse(model.houseOn)
        plainFloor.isEnabled = !inWorld
        attachGame(model: model, sim: sim, world: world)
        makeGrabTargets(sim: sim)
        person.place(x: 0, z: 0, yaw: 0)
        let person = self.person
        let loop = model.makeLoop(sim: sim, input: { person.input() })
        loop.person = "desktop_stand_in"      // keyboard and mouse, a made-up hand: avp/training/export.py leaves these out
        self.loop = loop
        self.sim = sim
        loop.start()
        if let g = model.pendingGame {
            model.pendingGame = nil
            model.game.begin(g, now: CACurrentMediaTime())
        }
        if !model.game.active { pendingTask = model.currentTask?.id }
    }

    /// Another robot, or none, the world kept: as RoomSession.switchRobot.
    func switchRobot(to robotID: String, model: AppModel) async {
        guard let library = model.library, let old = sim, !switching, robotID != model.robotID else { return }
        switching = true
        defer { switching = false }
        let worldID = model.worldID, world = model.currentWorld, clear = self.clear
        let physics = robotID == AppModel.noRobot ? "g1" : robotID
        let b = old.basePosition(), yaw = old.robot.yaw(old.d)
        let floor = world?.floors.map(\.z).filter { $0 <= b.z - 0.3 }.max() ?? 0
        model.loading = true
        defer { model.loading = false }
        model.endLoop()
        loop = nil
        do {
            let fresh = try await Task.detached(priority: .userInitiated) { () -> WorldSim in
                guard let url = library.model(robot: physics, world: worldID) else {
                    throw NSError(domain: "RobotWorld", code: 2, userInfo: [NSLocalizedDescriptionKey: "\(physics) hasn't been built for this world"])
                }
                let s = try WorldSim(model: url, robotFolder: library.robotFolder(physics), world: world, clearance: clear)
                s.setFootFriction(1.2)
                s.armAccelLimit = WorldSim.gentleArmAccel
                s.stand(x: b.x, y: b.y, yaw: yaw, floor: floor)
                s.settle(seconds: 0.5)
                if physics != robotID { s.ahead = 0 }
                return s
            }.value
            try await stage.swapRobot(library: library, world: worldID, robot: physics, sim: fresh)
            model.robotID = robotID
            if model.tour { model.copyArms = false; model.walk = .stay; model.viewChoice = .behind; model.touch = false }
            stage.showRobot(!model.tour)
            attachGame(model: model, sim: fresh, world: world)
            makeGrabTargets(sim: fresh)
            let person = self.person
            let loop = model.makeLoop(sim: fresh, input: { person.input() })
            loop.person = "desktop_stand_in"      // keyboard and mouse, a made-up hand: avp/training/export.py leaves these out
            self.loop = loop
            sim = fresh
            shownTask = nil
            appliedVersion = -1
            loop.start()
        } catch {
            model.problem = "Couldn't switch: \(error.localizedDescription)"
            let person = self.person
            let loop = model.makeLoop(sim: old, input: { person.input() })
            self.loop = loop
            loop.start()
        }
    }

    private func attachGame(model: AppModel, sim: WorldSim, world: WorldInfo?) {
        model.game.attach(world: stage.view.root, info: world) { n in
            let i = Int(mj_name2id(sim.m, Int32(mjOBJ_BODY.rawValue), n))
            return i >= 0 ? i : nil
        }
    }

    /// One box per movable, from MuJoCo's own bounding boxes of its geoms, under the robot view's root (MuJoCo's frame).
    private func makeGrabTargets(sim: WorldSim) {
        for t in grabTargets { t.entity.removeFromParent() }
        grabTargets = []
        let m = sim.m
        for name in sim.worldInfo?.movables ?? [] {
            let b = Int(mj_name2id(m, Int32(mjOBJ_BODY.rawValue), name))
            guard b >= 0 else { continue }
            let holder = Entity()
            holder.name = "grab:" + name
            var shapes: [ShapeResource] = []
            for g in 0..<Int(m.pointee.ngeom) where Int(m.pointee.geom_bodyid[g]) == b {
                let a = m.pointee.geom_aabb + 6 * g, p = m.pointee.geom_pos + 3 * g, q = m.pointee.geom_quat + 4 * g
                let half = SIMD3(Float(a[3]), Float(a[4]), Float(a[5]))
                let rot = simd_quatf(ix: Float(q[1]), iy: Float(q[2]), iz: Float(q[3]), r: Float(q[0]))
                let at = SIMD3(Float(p[0]), Float(p[1]), Float(p[2])) + rot.act(SIMD3(Float(a[0]), Float(a[1]), Float(a[2])))
                shapes.append(ShapeResource.generateBox(size: max(half * 2, SIMD3(repeating: 0.02))).offsetBy(rotation: rot, translation: at))
            }
            guard !shapes.isEmpty else { continue }
            holder.components.set(CollisionComponent(shapes: shapes, isStatic: false))
            stage.view.root.addChild(holder)
            grabTargets.append((b, holder))
        }
    }

    private func moveGrabTargets() {
        let poses = stage.view.poses
        for t in grabTargets where poses.count >= 7 * (t.body + 1) {
            let i = 7 * t.body
            t.entity.position = SIMD3(poses[i], poses[i + 1], poses[i + 2])
            t.entity.orientation = simd_quatf(ix: poses[i + 4], iy: poses[i + 5], iz: poses[i + 6], r: poses[i + 3])
        }
    }

    /// Being the robot, the hand goes to what's under the pointer, when that's within an arm's reach of the eyes: a thing it can grip, or a surface.
    /// Returns where the wrist should be and how far along the ray the spot is, or nil to leave it at the reach plane.
    func handOnSurface(ray: V3, model: AppModel) -> (wrist: V3, along: Double)? {
        pointing = nil
        guard model.viewChoice == .inside, let scene = root.scene else { return nil }
        let q = person.orientation
        let dir = simd_normalize(q.act(simd_normalize(ray)))
        let c = person.cameraPosition
        let origin = SIMD3<Float>(Float(c.x), Float(c.y), Float(c.z))
        let hits = scene.raycast(origin: origin, direction: SIMD3(Float(dir.x), Float(dir.y), Float(dir.z)), length: Float(MacPerson.reachFar + 0.1), query: .all, relativeTo: nil)
        // a movable first, if the ray meets one at all; otherwise the nearest surface
        let grab = hits.filter { $0.entity.name.hasPrefix("grab:") }.min { $0.distance < $1.distance }
        guard let hit = grab ?? hits.min(by: { $0.distance < $1.distance }) else { return nil }
        let name = hit.entity.name
        pointing = name.hasPrefix("grab:") ? String(name.dropFirst(5)).replacingOccurrences(of: "_", with: " ") : nil
        if grab != nil {
            // on a thing it can grip: the palm over the spot, so a pinch closes on it (grabbable is the palm's gap to it, under 11 cm), not the wrist
            // 6 cm short of it with the palm past the edge of that range
            let p = SIMD3<Double>(Double(hit.position.x), Double(hit.position.y), Double(hit.position.z))
            return (p - MacPerson.reachDirection(dir) * palmBack + V3(0, palmUp, 0), Double(hit.distance))
        }
        let d = max(Double(hit.distance) - 0.06, MacPerson.reachNear)
        return (c + dir * d, d)
    }

    func setHouse(_ on: Bool, model: AppModel) {
        model.houseOn = on
        stage.showHouse(on)
        plainFloor.isEnabled = !on || !inWorld
        if !on, model.viewChoice == .inside { model.viewChoice = .behind }
    }

    /// Go to… on the panel: the robot stands there and the world moves so the person is with it.
    func jump(x: Double, y: Double, yaw: Double?, floor: Double = 0) {
        loop?.controls.change { $0.jump = (x, y, yaw ?? .nan, floor) }
    }

    /// A double click: what's under the pointer, as a pinch on the floor is on the headset. In a world, go there (or send the robot, in Tap to send).
    func tapped(ray: V3, model: AppModel) {
        let q = person.orientation
        let dir = q.act(simd_normalize(ray))
        let c = person.cameraPosition
        let origin = SIMD3<Float>(Float(c.x), Float(c.y), Float(c.z))
        let hits = root.scene?.raycast(origin: origin, direction: SIMD3(Float(dir.x), Float(dir.y), Float(dir.z)), length: 40, query: .nearest, relativeTo: nil) ?? []
        if !inWorld || !model.houseOn {
            // Your Room's plain floor: y = 0 where the ray meets it
            guard dir.y < -0.01, model.walk == .send else { return }
            let t = -Double(origin.y) / dir.y
            model.send { $0.sendTo = V3(Double(origin.x) + dir.x * t, 0, Double(origin.z) + dir.z * t) }
            return
        }
        guard let hit = hits.first else { return }
        let entity = hit.entity, p = hit.position
        guard ["floor", "tread", "blocker"].contains(entity.name), let plan = stage.plan, let frame = loop?.currentFrame.frame else {
            if entity.name == "wall" { model.note = "That's a wall. Double-click the floor." }
            return
        }
        if model.walk == .send {
            model.send { $0.sendTo = V3(Double(p.x), Double(p.y), Double(p.z)) }
            return
        }
        let target = frame.fromARKit(V3(Double(p.x), Double(p.y), Double(p.z)))
        let head = frame.fromARKit(person.eyePosition)
        switch plan.decide(from: SIMD2(Float(head.x), Float(head.y)), target: SIMD2(Float(target.x), Float(target.y))) {
        case .go(let spot, let height):
            jump(x: Double(spot.x), y: Double(spot.y), yaw: nil, floor: Double(height))
            model.note = nil
        case .refused(let why):
            switch why {
            case .outside: model.note = "That's outside."
            case .throughWall: model.note = "There's a wall in the way."
            case .wall: model.note = "That's a wall."
            case .furniture: model.note = "No room to stand there."
            }
        }
    }

    func close() {
        loop = nil
        sim = nil
    }

    /// May the person step from a to b (ARKit's frame)? Not into a wall or furniture, by the robot's own clearance map: within 4 cm of anything, only away
    /// from it. 12 cm kept them a step short of a table, and the G1's arm short of what was on it. Being the robot, it's where its body
    /// would be (their eyes are a hand ahead of its pelvis, over the table's edge already); watching, their own.
    func mayStep(from a: V3, to b: V3) -> Bool {
        guard inWorld, let clear, let frame = loop?.currentFrame.frame else { return true }
        func m(_ p: V3) -> SIMD2<Double> { let q = frame.fromARKit(V3(p.x, 1.0, p.z)); return SIMD2(q.x, q.y) }
        // being the robot, the eyes lead its pelvis by about 25 cm: check where its body would be
        let back = insideNow ? -person.flatForward * 0.25 : V3(0, 0, 0)
        let from = m(a + back), to = m(b + back)
        let there = clear.at(to)
        let ok = there >= 0.04 || there > clear.at(from)
        if !ok { blockedAt = CACurrentMediaTime() }
        return ok
    }
    private var insideNow = false

    /// Watching, the person stands a set distance behind the robot, which after a jump, a task's start or a new robot can be inside a wall or outside the
    /// house, looking in through a window. On the headset the person is wherever they really are; here they're moved towards the robot onto clear floor.
    private func keepPersonInside(frame: RoomFrame) {
        guard inWorld, let clear, let pelvis = sim?.robot.pelvis, stage.view.poses.count >= 7 * (pelvis + 1) else { return }
        let robot = SIMD2(Double(stage.view.poses[7 * pelvis]), Double(stage.view.poses[7 * pelvis + 1]))
        func m(_ p: V3) -> SIMD2<Double> { let q = frame.fromARKit(V3(p.x, 1.0, p.z)); return SIMD2(q.x, q.y) }
        let at = person.eyePosition
        let here = m(at)
        let out = here - robot
        let n = simd_length(out)
        guard n > 0.3 else { return }
        // from the robot outwards: the last clear spot before anything solid (a wall, or the outside's edge) on the way to them
        var lastClear = 0.0, blocked = false
        var d = 0.25
        while d <= n {
            if clear.at(robot + out / n * d) < 0.03 { blocked = true; break }
            lastClear = d
            d += 0.05
        }
        guard blocked, lastClear < n - 0.05 else { return }
        let f = max(lastClear - 0.15, 0.25) / n        // of the way from the robot to them
        let robotAR = frame.toARKit.rotation * V3(robot.x, robot.y, 0) + frame.toARKit.position
        let to = V3(robotAR.x, at.y, robotAR.z) + (at - V3(robotAR.x, at.y, robotAR.z)) * f
        person.place(x: to.x, z: to.z, yaw: person.yaw)
    }

    /// Holding something, the person may lead the robot's heading by at most `lead` radians (its walker starts turning at 25 degrees, 0.44 rad): being the robot, the hand's target is in the world, so a person
    /// turning on the spot swung it sideways past a body that hadn't turned yet, and the pillow slipped out in the first 0.4 rad of a turn whatever the speed.
    /// Returns how much of `step` (radians, + to the left) to take; the robot catches up and the rest follows on the next frames.
    func turnAllowed(_ step: Double, lead: Double = 0.5) -> Double {
        guard step != 0, let frame = loop?.currentFrame.frame, let pelvis = sim?.robot.pelvis, stage.view.poses.count >= 7 * (pelvis + 1) else { return step }
        let i = 7 * pelvis, p = stage.view.poses
        let w = Double(p[i + 3]), x = Double(p[i + 4]), y = Double(p[i + 5]), z = Double(p[i + 6])
        let robotYaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        let a = frame.fromARKit(person.eyePosition), b = frame.fromARKit(person.eyePosition + person.flatForward)
        let personYaw = atan2(b.y - a.y, b.x - a.x)
        let now = wrapAngle(personYaw - robotYaw)
        let then = now + step
        if abs(then) <= lead || abs(then) < abs(now) { return step }
        let room = lead - abs(now)
        return room > 0 ? (step > 0 ? room : -room) : 0
    }

    /// Each display frame.
    func frame(model: AppModel) {
        FrameRate.shared.frame()
        let now = CACurrentMediaTime()
        let dt = Float(min(now - lastFrame, 0.1))
        lastFrame = now
        // the camera at the person's eyes, the hands where they are
        let q = person.orientation
        insideNow = model.viewChoice == .inside
        let watching = model.viewChoice == .behind && !(model.tour && inWorld)
        var back = watching ? 1.1 : 0, up = watching ? 0.3 : 0
        if back > 0, let scene = root.scene {
            // not through the wall behind them: stop short of whatever's there
            let eye = SIMD3<Float>(Float(person.x), Float(person.eye), Float(person.z))
            let want = person.eyePosition - person.flatForward * back + V3(0, up, 0)
            let to = SIMD3<Float>(Float(want.x), Float(want.y), Float(want.z))
            let length = simd_length(to - eye)
            if let hit = scene.raycast(origin: eye, direction: simd_normalize(to - eye), length: length + 0.2, query: .nearest, relativeTo: nil).first {
                let k = max(0, Double(hit.distance) - 0.2) / Double(length)
                back *= k; up *= k
            }
        }
        if back > 0, inWorld, let clear, let frame = loop?.currentFrame.frame {
            // and not through a window: glass has no collision shape, but the clearance map's walls are whole
            let eye = person.eyePosition
            var ok = 0.0
            var d = 0.05
            while d <= back {
                let p = frame.fromARKit(eye - person.flatForward * d)
                if clear.at(SIMD2(p.x, p.y)) < 0.02 { break }
                ok = d
                d += 0.05
            }
            let k = max(ok - 0.1, 0) / back
            back *= k; up *= k
        }
        person.cameraBack = back
        person.cameraUp = up
        let c = person.cameraPosition
        camera.position = SIMD3(Float(c.x), Float(c.y), Float(c.z))
        camera.orientation = simd_quatf(ix: Float(q.imag.x), iy: Float(q.imag.y), iz: Float(q.imag.z), r: Float(q.real))
        camera.camera.near = model.viewChoice == .inside ? 0.16 : 0.05      // inside, its own head would fill the view
        for side in 0..<2 {
            let mark = handMarks[side]
            if let w = person.wrist(side) {
                mark.isEnabled = true
                mark.position = SIMD3(Float(w.x), Float(w.y), Float(w.z))
                let active = side == person.active
                mark.scale = SIMD3(repeating: active ? 1 : 0.6)
                let color: PlatformColor = active && person.pinching ? PlatformColor(red: 0.95, green: 0.55, blue: 0.2, alpha: 1) : PlatformColor(white: 1, alpha: 1)
                mark.model?.materials = [UnlitMaterial(color: color)]
            } else {
                mark.isEnabled = false
            }
        }
        guard let loop, let sim else { return }
        stage.view.update(from: loop)
        moveGrabTargets()
        let running = model.stats.taskPhase == .running ? model.stats.taskID : nil
        if running != shownTask {
            shownTask = running
            stage.showTask(running.flatMap { id in model.currentWorld?.tasks.first { $0.id == id } }, sim: sim)
        }
        stage.view.showTaskDots(model.stats.holding.allSatisfy { $0 == nil })
        let (roomFrame, version) = loop.currentFrame
        if let roomFrame, version != appliedVersion {
            if appliedVersion >= 0 { movedAt = now }
            appliedVersion = version
            stage.view.apply(frame: roomFrame, floorY: 0)
            if model.viewChoice == .behind { keepPersonInside(frame: roomFrame) }
        }
        stage.root.isEnabled = roomFrame != nil
        model.opacity = 1
        if let task = pendingTask, roomFrame != nil {
            pendingTask = nil
            loop.controls.change { $0.startTask = task }
        }
        // The tutorial's last step is pressing Show My Room, and a Mac has no room to show: it would wait for ever. Skipped, as its own Skip would.
        if model.game.tutorial?.step == .showRoom { model.game.skipTutorialStep(now: now) }
        if inWorld, model.game.active || model.game.lastRecord != nil {
            let h = person.eyePosition
            let viewer = roomFrame.map { f -> SIMD3<Float> in let p = f.fromARKit(h); return SIMD3(Float(p.x), Float(p.y), Float(p.z)) }
            for c in model.game.frame(GameSignals(stats: model.stats, tally: model.game.tally.snapshot.tally, opacity: 1), poses: stage.view.poses, viewer: viewer,
                                      wantsRoom: false, now: now, dt: dt, world: stage.view.root) {
                switch c {
                case .startTask(let id): loop.controls.change { $0.startTask = id }
                case .stopTask: loop.controls.change { $0.stopTask = true }
                }
            }
        }
        // The headset folds the panel as a task's clock starts, so it isn't in front of the work. Here it's beside the world, so it stays open.
        // A task starting: look down at its first thing. Being the robot, the eyes are over the counter's edge and a sponge on it is under the chin,
        // out of view; a person in the headset would just look down. Pitch only, so the robot doesn't turn.
        if running != lookedFor {
            lookedFor = running
            if let id = running, let task = model.currentWorld?.tasks.first(where: { $0.id == id }), let thing = task.needs.first, let f = roomFrame {
                lookAtAfter = (thing, now + 0.6, f)       // after the task's own reset has stood the robot at its spawn
            }
        }
        if let (thing, at, _) = lookAtAfter, now >= at, let f = loop.currentFrame.frame {
            lookAtAfter = nil
            let m = SimTaskState(sim).position(thing)
            let w = f.toARKit.rotation * m + f.toARKit.position
            let c = person.cameraPosition
            let flat = simd_length(SIMD2(w.x - c.x, w.z - c.z))
            let want = atan2(w.y - c.y, max(flat, 0.05)) + 0.12      // a little below the middle of the view
            person.turn(yaw: 0, pitch: want - person.pitch)
        }
    }
}
