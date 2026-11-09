// swift-tools-version: 6.0
// The parts of G1 House that run on a Mac: the logic and its tests, and an offscreen picture of the house through the same RealityKit code as the app.
// The app itself is G1House.xcodeproj, which compiles the same folders. Build into ~/.cache: swift test --scratch-path ~/.cache/g1house-swiftpm
import PackageDescription

let package = Package(
    name: "G1HouseLogic",
    platforms: [.macOS(.v15)],
    targets: [
        .target(name: "G1HouseLogic", path: "G1House/Logic", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(name: "G1HouseScene", dependencies: ["G1HouseLogic"], path: "G1House/Scene", exclude: ["RobotScene.swift"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "house-preview", dependencies: ["G1HouseLogic", "G1HouseScene"], path: "preview", swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "LogicTests", dependencies: ["G1HouseLogic"], path: "Tests", swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
