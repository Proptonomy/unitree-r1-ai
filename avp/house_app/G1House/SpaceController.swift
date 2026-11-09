import Foundation
import QuartzCore
import RealityKit
import simd

/// One open immersive space: each frame, read the sensors, ask `SafetyController` how much of the house may show, and apply it. All on the main actor, on RealityKit's own update.
@MainActor
final class SpaceController {
    let sensors = RoomSensors()
    private let model: HouseModel
    private var built: HouseBuilder.Built?
    private var panel: Entity?
    private var plan: Plan?
    private var safety = SafetyController()
    private var teleport = TeleportFade()
    private var follow = LazyFollow()
    private var rig = Rig()
    private var pending: Rig?
    private var placed = false
    private var floorY: Float = 0
    private var standingHeight: Float = 0
    private var head: SIMD3<Float>?
    private var forward: SIMD3<Float>?
    private var lastPublish: Double = 0
    private var lastLog: Double = 0
    private var lastReason: RoomReason = .none
    private var lastHoldPinch: Double = -100
    private var opacitySet: Float = -1

    init(model: HouseModel) {
        self.model = model
    }

    func attach(_ built: HouseBuilder.Built, plan: Plan, panel: Entity?) {
        self.built = built
        self.plan = plan
        self.panel = panel
        // Somewhere it can be seen until there's a head to follow, which matters when there never is one: it says why.
        panel?.position = SIMD3(0, 1.2, -0.8)
        // Nothing else is in view until the room has been looked round, so the panel is, too.
        follow.drop = 0.08
        DiagLog.shared.say("house built, \(built.drawCalls) draw calls, panel \(panel == nil ? "MISSING" : "ok")")
        // Hidden until the first frame says otherwise.
        built.visual.components.set(OpacityComponent(opacity: 0))
        built.root.isEnabled = false
    }

    /// While the space is open. A plain main-actor loop, like AVPCapture's drawing, which has run on the headset. Runs at about the display's rate.
    func run() async {
        var last = CACurrentMediaTime()
        while !Task.isCancelled {
            let now = CACurrentMediaTime()
            frame(now: now, dt: Float(min(now - last, 0.1)))
            last = now
            try? await Task.sleep(for: .milliseconds(10))
        }
    }

    private func frame(now: Double, dt: Float) {
        let sample = sensors.sample(now: now)
        head = sample.head
        forward = sample.forward

        // Before the house is placed: the best guess, from the head if it must be. After: the same floor, however low the head goes.
        let floor = placed ? FloorEstimate.refined(current: floorY, planes: sample.floors) : FloorEstimate.floorY(planes: sample.floors, head: sample.head?.y)
        let grid = sample.grid
        let low = BodyBand.low(floorY: floor)
        let high = BodyBand.high(head: sample.head?.y ?? floor + 1.8)
        // poseTime is now: the pose comes from a query for this moment, and queryDeviceAnchor returning nil, or not tracked, is the failure signal.
        let input = SafetyInput(now: now, sensorsRunning: sample.running, permissionDenied: sample.denied, sensorsFailed: sample.failed,
                                userWantsRoom: model.wantsRoom, watchRoom: model.watchRoom, tracked: sample.tracked, head: sample.head, headForward: sample.forward, poseTime: now,
                                clearance: { grid.clearance(at: $0, low: low, high: high) },
                                knownGround: { grid.knownFraction(at: $0, below: high) },
                                scannedArea: grid.seenArea)
        let out = safety.step(input)

        guard let built else { return }
        place(sample: sample, floor: floor)
        let fade = teleport.step(now: now)
        if fade.moveNow, let pending {
            rig = pending
            self.pending = nil
        }
        apply(rig, opacity: out.opacity * fade.multiplier, hidden: out.hidden, to: built)
        followPanel(dt: dt)
        if now - lastPublish > 0.2 {
            lastPublish = now
            publish(out, sample: sample)
            logState(out, sample: sample, input: input, now: now)
        }
    }

    /// Once the room's been seen, the house arrives with the person standing in the hall, looking down its length whichever way they face. Before that it has nowhere to be.
    private func place(sample: RoomSensors.Sample, floor: Float) {
        guard let head = sample.head, let forward = sample.forward, let start = model.startPlace else { return }
        if !placed && safety.scanned {
            rig = Rig.placing(head: head, forward: forward, floorY: floor, on: Rig.housePoint(planX: start.x, planY: start.y), planYaw: start.yaw)
            floorY = floor
            placed = true
            follow.drop = LazyFollow().drop
            DiagLog.shared.say("placed: floor \(floor) rig yaw \(rig.yaw) at \(rig.translation)")
        } else if placed && abs(floor - floorY) > 0.02 {
            // ARKit found the floor, or a better one.
            rig = rig.refloored(oldFloor: floorY, newFloor: floor)
            if let p = pending { pending = p.refloored(oldFloor: floorY, newFloor: floor) }
            floorY = floor
        }
    }

    private func apply(_ rig: Rig, opacity: Float, hidden: Bool, to built: HouseBuilder.Built) {
        // Off, not nearly off: no hint of the house over something real, and no pinching a floor nobody can see.
        let off = hidden || !placed || opacity <= 0.001
        if built.root.isEnabled == off { built.root.isEnabled = !off }
        built.targets.isEnabled = !off && opacity > 0.25
        guard !off else { return }
        built.root.position = rig.translation
        built.root.orientation = rig.rotation
        if abs(opacity - opacitySet) > 0.002 || (opacity >= 1 && opacitySet < 1) {
            built.visual.components.set(OpacityComponent(opacity: opacity))
            opacitySet = opacity
        }
    }

    private func followPanel(dt: Float) {
        guard let panel, let head, let forward else { return }
        // In front of any wall of the house: a panel behind one can't be seen or pinched, and it holds Show My Room.
        if placed, let plan {
            let at = Rig.plan(rig.house(fromWorld: head))
            var direction = rig.rotation.inverse.act(SIMD3(forward.x, 0, forward.z))
            direction.y = 0
            if simd_length(direction) > 0.05 {
                direction = simd_normalize(direction)
                let clear = plan.clearDistance(from: at, along: Rig.plan(direction), limit: 0.62)
                follow.distance = max(0.32, clear - 0.04)
            }
        }
        let p = follow.step(head: head, forward: forward, dt: dt)
        panel.position = p
        let to = head - p
        // Turn to face the head, and tilt back since it's below the eye.
        let yaw = atan2(to.x, to.z)
        let tilt = -atan2(to.y, simd_length(SIMD2(to.x, to.z)))
        panel.orientation = simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: tilt, axis: SIMD3(1, 0, 0))
    }

    /// The numbers behind the decision: on the panel while something's wrong, and in the log.
    private func logState(_ out: SafetyOutput, sample: RoomSensors.Sample, input: SafetyInput, now: Double) {
        var line = "opacity \(f(out.opacity)) target \(f(out.target)) \(out.reason) | placed \(placed) dirs \(safety.directionsSeen) area \(f(sample.grid.seenArea)) cells \(sample.grid.seenCells)"
        if let head = sample.head {
            let level = SIMD2(head.x, head.z)
            let clear = input.clearance(level), known = input.knownGround(level)
            let sectors = sample.grid.nearestBySector(at: level, low: BodyBand.low(floorY: floorY), high: BodyBand.high(head: head.y))
            let nearest = sectors.compactMap { $0 }.min { $0.distance < $1.distance }
            if let nearest, let forward = sample.forward {
                model.whatIsClose = String(format: "%.2f m %@, %.2f to %.2f m above the floor", nearest.distance, Direction.words(offset: nearest.offset, forward: forward), nearest.lowest - floorY, nearest.highest - floorY)
            } else {
                model.whatIsClose = ""
            }
            line += " | sectors " + sectors.map { n in n.map { String(format: "%.2f@%.2f-%.2f", $0.distance, $0.lowest - floorY, $0.highest - floorY) } ?? "-" }.joined(separator: " ")
            line += " | clear \(f(clear)) known \(f(known)) speed \(f(safety.speed)) head \(f(head.x)),\(f(head.y)),\(f(head.z)) floor \(f(floorY))"
            model.readout = "clear \(f(clear)) m · ground seen \(Int(known * 100))% · speed \(f(safety.speed)) · head \(f(head.y)) m · floor \(f(floorY)) · shown \(Int(out.opacity * 100))%"
        } else {
            line += " | no head"
            model.readout = "no head pose yet · \(sensors.providerStates)"
        }
        line += " | tracked \(sample.tracked) running \(sample.running) \(sensors.providerStates)"
        // Every 0.2 s while it changes would be a lot of file for a long walk: once a second is enough to read.
        if now - lastLog > 1 || out.reason != lastReason {
            lastLog = now
            lastReason = out.reason
            DiagLog.shared.say(line)
        }
    }

    private func f(_ v: Float) -> String { v.isFinite ? String(format: "%.2f", v) : "\(v)" }

    private func publish(_ out: SafetyOutput, sample: RoomSensors.Sample) {
        model.opacity = out.opacity
        model.reason = out.reason
        model.failure = sample.failure
        model.directionsSeen = safety.directionsSeen
        model.directionsNeeded = safety.config.scanDirections
        model.areaSeen = sample.grid.seenArea
        model.areaNeeded = safety.config.scanArea
        model.speed = safety.speed
        if let head, placed, let plan {
            let at = Rig.plan(rig.house(fromWorld: head))
            model.currentRoom = plan.room(at: at)
        }
        model.standingHeight = standingHeight
    }

    func jump(to place: HouseHeader.Place) {
        guard let head, let forward, placed, let plan else { return }
        let height = plan.floorHeight(at: SIMD2(place.x, place.y))
        pending = Rig.placing(head: head, forward: forward, floorY: floorY, on: Rig.housePoint(planX: place.x, planY: place.y, height: height), planYaw: place.yaw)
        standingHeight = height
        model.note = nil
        teleport.begin(now: CACurrentMediaTime())
    }

    /// A pinch on something in the house.
    func pinch(on name: String, at worldPoint: SIMD3<Float>) {
        DiagLog.shared.say("pinch on \(name) at \(worldPoint)")
        guard let head, placed, let plan else { return }
        // The end of a held pinch also ends as a tap: that one's already been spent on Show My Room.
        if CACurrentMediaTime() - lastHoldPinch < 2 { return }
        switch name {
        case "wall":
            model.note = "That's a wall. Look at the floor and pinch."
            return
        case "floor", "tread", "blocker":
            break
        default:
            return     // the ceiling, or the panel itself: a pinch on a button isn't a jump
        }
        let point = rig.house(fromWorld: worldPoint)
        let from = Rig.plan(rig.house(fromWorld: head))
        switch plan.decide(from: from, target: Rig.plan(point)) {
        case .go(let spot, let height):
            pending = rig.moved(head: head, floorY: floorY, on: Rig.housePoint(planX: spot.x, planY: spot.y, height: height))
            standingHeight = height
            model.note = nil
            teleport.begin(now: CACurrentMediaTime())
        case .refused(.throughWall):
            model.note = "There's a wall in the way. Use Rooms, or go through a door."
        case .refused(.outside):
            model.note = "That's outside the house."
        case .refused(.wall):
            model.note = "That's a wall. Look at the floor and pinch."
        case .refused(.furniture):
            model.note = "Nowhere to stand there."
        }
    }

    /// A pinch held for a second, on anything: the way to see the room when the panel can't be found.
    func holdPinch() {
        lastHoldPinch = CACurrentMediaTime()
        model.wantsRoom = true
    }
}
