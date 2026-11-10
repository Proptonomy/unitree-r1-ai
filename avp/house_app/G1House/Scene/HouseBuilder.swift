import CoreGraphics
import Foundation
import ImageIO
import RealityKit
#if canImport(G1HouseLogic)
@testable import G1HouseLogic
#endif
#if canImport(UIKit)
import UIKit
typealias PlatformColor = UIColor
#else
import AppKit
typealias PlatformColor = NSColor
#endif

/// The house as entities: the code the app runs, and the code the Mac's offscreen preview runs, so a picture from the Mac is of this and not of a stand-in.
extension Optional {
    func asyncMap<T>(_ f: (Wrapped) async throws -> T) async rethrows -> T? {
        guard let w = self else { return nil }
        return try await f(w)
    }
}

/// The room's light, in one place, tuned by eye on the Mac's preview: passthrough and the headset's displays will read differently.
enum Look {
    /// Measured on the Mac's renderer: at 1, an emissive texture shows to the pixel as the same texture unlit.
    static let bakedEmissive: Float = 1
    static let imageExponent: Float = 1.15
    static let lampLumens: Float = 5200
    static let lampReach: Float = 6.5
    static let specular: Float = 0.25
}

@MainActor
enum HouseBuilder {
    struct Built {
        /// Moved as one by the rig: it holds everything below.
        let root: Entity
        /// What fades. Takes the OpacityComponent.
        let visual: Entity
        /// What a pinch lands on: floor, walls, furniture, treads. Named by kind.
        let targets: Entity
        /// The sky and what's out of the windows: under `visual`, and hidden as soon as a fade starts (`fade`), or you see the fields through the walls and not your room.
        let outdoors: Entity
        /// The image-based light, for anything else in the same room.
        let light: Entity
        /// A baked world's light per room, in the house's axes: `probe(near:)` for what moves. Empty without them; `light` stands in.
        var probes: [(entity: Entity, at: SIMD3<Float>)] = []

        /// The light of the room nearest a point in the house's axes.
        func probe(near p: SIMD3<Float>) -> Entity {
            probes.min { simd_distance_squared($0.at, p) < simd_distance_squared($1.at, p) }?.entity ?? light
        }
        var drawCalls: Int
    }

    /// How much of the world shows, for anything that fades it: what's fading it leaves the real room to show through, not the view outside. opacity on `entity`, the world's root in whichever app.
    static func fade(_ built: Built, entity: Entity, opacity: Float) {
        entity.components.set(OpacityComponent(opacity: opacity))
        built.outdoors.isEnabled = opacity >= 0.98
    }

    /// Warm room light from the ceiling, dimmer bouncing off the floor: without this the house would be lit by an estimate of the person's real room.
    static func environmentImage(width: Int = 256, height: Int = 128) -> CGImage? {
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            let v = Float(y) / Float(height - 1)     // 0 straight up, 1 straight down
            let up = (1 - v * 2)
            // ceiling lamp glow above, walls in the middle, floor bounce below
            let topGlow = pow(max(0, up), 3) * 1.0
            let walls: Float = 0.62
            let floorBounce = pow(max(0, -up), 1.5) * -0.22
            let level = max(0, min(1, walls + topGlow * 0.38 + floorBounce))
            for x in 0..<width {
                let i = (y * width + x) * 4
                pixels[i] = UInt8(255 * level)
                pixels[i + 1] = UInt8(255 * level * 0.93)
                pixels[i + 2] = UInt8(255 * level * 0.84)
            }
        }
        let space = CGColorSpace(name: CGColorSpace.sRGB)!
        let image = pixels.withUnsafeMutableBytes { raw -> CGImage? in
            let ctx = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: space,
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            return ctx?.makeImage()
        }
        return image
    }

    /// Planks or tiles, made here: nothing copied from anywhere. One tile of it covers `repeatMetres` of floor.
    static func floorImage(tiled: Bool, base: [Float], size: Int = 512) -> CGImage? {
        var pixels = [UInt8](repeating: 255, count: size * size * 4)
        var seed: UInt32 = 7
        func random() -> Float {
            seed = seed &* 1664525 &+ 1013904223
            return Float(seed >> 8) / Float(1 << 24)
        }
        let rows = tiled ? 4 : 16
        var shade = [Float](repeating: 0, count: rows * 4)
        for i in shade.indices { shade[i] = random() }
        for y in 0..<size {
            let fy = Float(y) / Float(size) * Float(rows)
            let row = Int(fy)
            for x in 0..<size {
                let fx = Float(x) / Float(size)
                // planks are long: one and a bit per image, shifted row by row. Tiles: a square grid.
                let shift = tiled ? 0 : Float((row * 7) % 16) / 16
                let run = tiled ? fx * 4 : (fx + shift).truncatingRemainder(dividingBy: 1)
                let piece = tiled ? Int(run) % 4 : row % 4
                let t = run - run.rounded(.down)
                let u = fy - fy.rounded(.down)
                var level: Float = tiled ? 1 - 0.03 * shade[row * 4 + piece] : 0.88 + 0.2 * shade[row * 4 + piece]
                if !tiled {
                    // grain along the plank
                    let grain = sin(fx * 90 + shade[row * 4 + piece] * 40) * 0.5 + sin(fx * 271 + Float(row) * 3) * 0.3
                    level += grain * 0.022
                }
                let edge = min(min(t, 1 - t) * Float(size) / (tiled ? 4 : 1), min(u, 1 - u) * Float(size) / Float(rows))
                if edge < (tiled ? 2.0 : 0.8) { level *= tiled ? 0.8 : 0.78 }
                let i = (y * size + x) * 4
                pixels[i] = UInt8(max(0, min(255, 255 * base[0] * level)))
                pixels[i + 1] = UInt8(max(0, min(255, 255 * base[1] * level)))
                pixels[i + 2] = UInt8(max(0, min(255, 255 * base[2] * level)))
            }
        }
        let space = CGColorSpace(name: CGColorSpace.sRGB)!
        return pixels.withUnsafeMutableBytes { raw -> CGImage? in
            CGContext(data: raw.baseAddress, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4, space: space,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.makeImage()
        }
    }

    /// A version 2 group: all its diffuse light is in the texture, so the material only has to show it.
    private static func bakedMaterial(_ g: HouseHeader.Group, _ tex: TextureResource, roughness rough: TextureResource?? = nil) -> RealityKit.Material {
        let culling: MaterialParameterTypes.FaceCulling = g.culling == "back" ? .back : .none
        if g.unlit == true {
            var m = UnlitMaterial()
            m.color = .init(tint: .white, texture: .init(tex))
            m.faceCulling = culling
            return m
        }
        var m = PhysicallyBasedMaterial()
        if g.metallic > 0.5 {
            m.baseColor = .init(tint: .white, texture: .init(tex))
            m.metallic = .init(floatLiteral: 1)
        } else {
            m.baseColor = .init(tint: .black)
            m.metallic = .init(floatLiteral: 0)
            m.emissiveColor = .init(texture: .init(tex))     // with a colour too, RealityKit ignores the texture
            m.emissiveIntensity = Look.bakedEmissive
        }
        if let r = rough ?? nil { m.roughness = .init(scale: 1, texture: .init(r)) } else { m.roughness = .init(floatLiteral: g.roughness) }
        m.specular = .init(floatLiteral: g.specular ?? 0.5)
        m.faceCulling = culling
        return m
    }

    private static func colour(_ c: [Float]) -> PlatformColor {
        PlatformColor(red: CGFloat(c[0]), green: CGFloat(c[1]), blue: CGFloat(c[2]), alpha: 1)
    }

    private static func textured(_ image: CGImage?, roughness: Float) async throws -> PhysicallyBasedMaterial {
        var material = PhysicallyBasedMaterial()
        material.roughness = .init(floatLiteral: roughness)
        material.metallic = .init(floatLiteral: 0)
        material.specular = .init(floatLiteral: Look.specular)
        guard let image else { return material }
        let texture = try await TextureResource(image: image, options: .init(semantic: .color))
        material.baseColor = .init(texture: .init(texture))
        return material
    }

    /// keep: which groups to draw. The live robot's own bodies and props are drawn from the simulation, not here.
    static func build(_ asset: HouseAsset, keep: (HouseHeader.Group) -> Bool = { _ in true }) async throws -> Built {
        let root = Entity()
        root.name = "house"
        let visual = Entity()
        visual.name = "visual"
        root.addChild(visual)

        // Light. A single image for everything, and warm lamps for shape: the lamps are what makes one wall differ from the next.
        let light = Entity()
        light.name = "ibl"
        visual.addChild(light)
        var receiver: ImageBasedLightReceiverComponent?
        let baked = asset.header.baked == true
        // Baked: a picture of the room from about its middle, for what reflects. Else a warm gradient standing in for one.
        func decoded(_ i: Int) -> CGImage? {
            guard i < asset.textures.count, let src = CGImageSourceCreateWithData(asset.textures[i] as CFData, nil) else { return nil }
            return CGImageSourceCreateImageAtIndex(src, 0, nil)
        }
        let probeImage = asset.header.probe.flatMap(decoded)
        if let cg = probeImage ?? environmentImage() {
            let environment = try await EnvironmentResource(equirectangular: cg, withName: "warm-room")
            light.components.set(ImageBasedLightComponent(source: .single(environment), intensityExponent: probeImage != nil ? (asset.header.probeExponent ?? 0) : Look.imageExponent))
            receiver = ImageBasedLightReceiverComponent(imageBasedLight: light)
        }
        let outdoors = Entity()
        outdoors.name = "outdoors"
        visual.addChild(outdoors)
        // A probe per room: each part of the house reflects its own room, and what moves can be lit by where it is.
        // One the bake left black (b11_201's hall, two of b11_101's rooms) would light whatever stands there black, a robot included, on the headset too:
        // it's left out, and that room takes the nearest lit room's light.
        func lit(_ cg: CGImage) -> Bool {
            let w = 16, h = 8
            var px = [UInt8](repeating: 0, count: w * h * 4)
            guard let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return true }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            var sum = 0
            for i in stride(from: 0, to: px.count, by: 4) { sum += Int(px[i]) + Int(px[i + 1]) + Int(px[i + 2]) }
            return Double(sum) / Double(w * h * 3) > 4         // of 255: a black picture, not a dim room
        }
        var probes: [(entity: Entity, at: SIMD3<Float>)] = []
        for (k, p) in (asset.header.probes ?? []).enumerated() {
            guard let cg = decoded(p.texture), lit(cg) else { continue }
            let environment = try await EnvironmentResource(equirectangular: cg, withName: "room-\(k)")
            let e = Entity()
            e.name = "ibl-\(k)"
            e.components.set(ImageBasedLightComponent(source: .single(environment), intensityExponent: asset.header.probeExponent ?? 0))
            visual.addChild(e)
            probes.append((e, Rig.housePoint(planX: p.x, planY: p.y, height: 1.25)))
        }
        func receiverFor(_ g: HouseHeader.Group) -> ImageBasedLightReceiverComponent? {
            guard !probes.isEmpty, g.lo.count == 3, g.hi.count == 3 else { return receiver }
            let c = (SIMD3(g.lo[0], g.lo[1], g.lo[2]) + SIMD3(g.hi[0], g.hi[1], g.hi[2])) / 2
            let near = probes.min { simd_distance_squared($0.at, c) < simd_distance_squared($1.at, c) }!
            return ImageBasedLightReceiverComponent(imageBasedLight: near.entity)
        }
        var drawCalls = 0
        var textureResources: [Int: TextureResource] = [:]
        func resource(_ i: Int) async throws -> TextureResource? {
            if let known = textureResources[i] { return known }
            guard let cg = decoded(i) else { return nil }
            let mips = asset.header.textures?[i].mips ?? true
            let made = try await TextureResource(image: cg, options: .init(semantic: .color, mipmapsMode: mips ? .allocateAndGenerateAll : .none))
            textureResources[i] = made
            return made
        }
        for m in asset.meshes where keep(m.group) {
            let g = m.group
            var descriptor = MeshDescriptor(name: g.name)
            descriptor.positions = MeshBuffers.Positions(m.positions)
            descriptor.normals = MeshBuffers.Normals(m.normals)
            descriptor.primitives = .triangles(m.indices)
            let material: RealityKit.Material
            if let i = g.texture, let uvs = m.uvs, let tex = try await resource(i) {
                // Its light is in the texture. Unlit where nothing shines; otherwise what shows through the black is only what it reflects.
                descriptor.textureCoordinates = MeshBuffers.TextureCoordinates(uvs.map { SIMD2($0.x, 1 - $0.y) })
                material = bakedMaterial(g, tex, roughness: try await g.roughnessTexture.asyncMap(resource))
            } else if g.kind == "sky" {
                var unlit = UnlitMaterial(color: colour(g.rgba))
                unlit.faceCulling = .none
                material = unlit
            } else {
            switch g.kind {
            case "floor", "tile":
                let tiled = g.kind == "tile"
                let metres: Float = tiled ? 1.2 : 2.56    // 4 tiles of 30 cm, or 16 planks of 16 cm
                descriptor.textureCoordinates = MeshBuffers.TextureCoordinates(m.positions.map { SIMD2($0.x / metres, $0.z / metres) })
                let base: [Float] = [g.rgba[0], g.rgba[1], g.rgba[2]]
                material = try await textured(floorImage(tiled: tiled, base: base), roughness: tiled ? 0.35 : 0.6)
            default:
                var pbr = PhysicallyBasedMaterial()
                pbr.baseColor = .init(tint: colour(g.rgba))
                pbr.roughness = .init(floatLiteral: max(g.roughness, g.metallic > 0.5 ? 0.25 : 0.55))
                pbr.metallic = .init(floatLiteral: g.metallic)
                pbr.specular = .init(floatLiteral: g.kind == "robot" ? 0.5 : Look.specular)
                let alpha = g.rgba.count > 3 ? g.rgba[3] : 1
                if alpha < 0.99 { pbr.blending = .transparent(opacity: .init(floatLiteral: alpha)) }
                // CAD furniture comes as open shells: seen from behind, a culled panel would be a hole with the real room in it.
                pbr.faceCulling = g.kind == "static" || g.kind == "robot" || g.kind == "prop" || g.kind == "glass" ? .none : .back
                material = pbr
            }
            }
            let mesh = try await MeshResource(from: [descriptor])
            let entity = ModelEntity(mesh: mesh, materials: [material])
            entity.name = g.name
            if let r = receiverFor(g), g.kind != "sky" { entity.components.set(r) }
            if g.kind == "sky" { outdoors.addChild(entity) } else { visual.addChild(entity) }
            drawCalls += 1
        }

        // Lamps: a soft disc on the ceiling and the light it gives.
        let disc = MeshResource.generateCylinder(height: 0.02, radius: 0.14)
        let glow = UnlitMaterial(color: PlatformColor(red: 1.0, green: 0.92, blue: 0.78, alpha: 1))
        let warm = CGColor(red: 1.0, green: 0.84, blue: 0.66, alpha: 1)
        for lamp in asset.header.lamps {
            let at = Rig.housePoint(planX: lamp.x, planY: lamp.y, height: (lamp.z ?? asset.header.wallHeight) - 0.02)
            let e = ModelEntity(mesh: disc, materials: [glow])
            e.name = "lamp-\(lamp.room)"
            e.position = at
            visual.addChild(e)
            drawCalls += 1
            let source = Entity()
            source.name = "light-\(lamp.room)"
            source.position = at - SIMD3(0, 0.12, 0)
            if !baked { source.components.set(PointLightComponent(cgColor: warm, intensity: Look.lampLumens, attenuationRadius: Look.lampReach)) }
            visual.addChild(source)
        }

        let targets = Entity()
        targets.name = "targets"
        root.addChild(targets)
        addTargets(asset.header, to: targets)
        return Built(root: root, visual: visual, targets: targets, outdoors: outdoors, light: light, probes: probes, drawCalls: drawCalls)
    }

    /// What the eyes' pinch lands on. The walls and furniture are there mainly to stop the look going through to the floor behind them.
    private static func addTargets(_ h: HouseHeader, to parent: Entity) {
        func box(_ name: String, x0: Float, x1: Float, y0: Float, y1: Float, low: Float, high: Float) {
            let e = Entity()
            e.name = name
            e.position = SIMD3((x0 + x1) / 2, (low + high) / 2, -(y0 + y1) / 2)
            let size = SIMD3(max(x1 - x0, 0.02), max(high - low, 0.02), max(y1 - y0, 0.02))
            e.components.set(CollisionComponent(shapes: [.generateBox(size: size)], isStatic: true))
            e.components.set(InputTargetComponent())
            parent.addChild(e)
        }
        let f = h.footprint
        box("floor", x0: f[0], x1: f[1], y0: f[2], y1: f[3], low: -0.02, high: 0)
        let hole = h.raised.reduce(into: Rect(x0: .infinity, x1: -.infinity, y0: .infinity, y1: -.infinity)) { r, t in
            r.x0 = min(r.x0, t[0]); r.x1 = max(r.x1, t[1]); r.y0 = min(r.y0, t[2]); r.y1 = max(r.y1, t[3])
        }
        box("ceiling", x0: f[0], x1: f[1], y0: f[2], y1: hole.y0, low: h.wallHeight, high: h.wallHeight + 0.02)
        box("ceiling", x0: f[0], x1: hole.x0, y0: hole.y0, y1: f[3], low: h.wallHeight, high: h.wallHeight + 0.02)
        for w in h.walls { box("wall", x0: w[0], x1: w[1], y0: w[2], y1: w[3], low: 0, high: h.wallHeight) }
        for b in h.blockers { box("blocker", x0: b[0], x1: b[1], y0: b[2], y1: b[3], low: 0, high: 1.0) }
        for t in h.raised { box("tread", x0: t[0], x1: t[1], y0: t[2], y1: t[3], low: 0, high: t[4]) }
    }
}
