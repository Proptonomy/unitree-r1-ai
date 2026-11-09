// swift-tools-version: 6.1
import PackageDescription

let package = Package(
    name: "SplatWorld",
    platforms: [.macOS(.v15), .visionOS("26.0")],
    products: [
        .library(name: "SplatWorldCore", targets: ["SplatWorldCore"]),
        .executable(name: "splatworld-check", targets: ["splatworld-check"]),
    ],
    dependencies: [
        // MIT. Pinned to one commit: see avp/splats/NOTICE.
        .package(url: "https://github.com/scier/MetalSplatter.git", revision: "464eb37c55d90d7362a79120fdf8b50d4ae03296"),
    ],
    targets: [
        .target(name: "SplatWorldCore",
                dependencies: [.product(name: "MetalSplatter", package: "MetalSplatter"), .product(name: "SplatIO", package: "MetalSplatter")],
                swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "splatworld-check", dependencies: ["SplatWorldCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
