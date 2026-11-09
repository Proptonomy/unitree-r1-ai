// swift-tools-version: 6.0
// Pictures of a world through G1 House's own HouseBuilder and RealityKit, offscreen on the Mac. Logic and Scene are symlinks to the app's folders, compiled as they are, so a picture from here is of what the app draws.
//   swift build --scratch-path ~/.cache/avpworlds-swiftpm -c debug && ~/.cache/avpworlds-swiftpm/debug/world-preview <file.g1h> <views.json> <out dir>
import PackageDescription

let package = Package(
    name: "WorldPreview",
    platforms: [.macOS(.v15)],
    targets: [
        .target(name: "G1HouseLogic", path: "Logic", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(name: "G1HouseScene", dependencies: ["G1HouseLogic"], path: "Scene", exclude: ["RobotScene.swift"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "world-preview", dependencies: ["G1HouseLogic", "G1HouseScene"], path: "render", swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
