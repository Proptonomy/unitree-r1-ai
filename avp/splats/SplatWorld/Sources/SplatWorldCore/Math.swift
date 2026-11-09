import simd

/// MuJoCo's world (z up) to the headset's (y up, -z ahead), with `spawn` under the person's feet and `yaw` (MuJoCo, radians) straight ahead.
public func headsetFromWorld(spawnX: Float, spawnY: Float, yaw: Float) -> simd_float4x4 {
    let toYUp = simd_float4x4(columns: (SIMD4(1, 0, 0, 0), SIMD4(0, 0, -1, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 0, 1)))
    // In MuJoCo's world the person looks along +x at yaw 0; in the headset's, ahead is -z, which toYUp makes +y. So turn by 90 degrees less than the yaw.
    let turn = -(yaw - .pi / 2)
    let c = cos(turn), s = sin(turn)
    let rotate = simd_float4x4(columns: (SIMD4(c, s, 0, 0), SIMD4(-s, c, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(0, 0, 0, 1)))
    let move = simd_float4x4(columns: (SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(-spawnX, -spawnY, 0, 1)))
    return toYUp * rotate * move
}

/// A right-handed view matrix for an eye at `eye` in MuJoCo's world, looking along yaw and pitch (radians), z up.
public func viewFromWorld(eye: SIMD3<Float>, yaw: Float, pitch: Float) -> simd_float4x4 {
    let forward = SIMD3(cos(pitch) * cos(yaw), cos(pitch) * sin(yaw), sin(pitch))
    let right = normalize(cross(forward, SIMD3<Float>(0, 0, 1)))
    let up = cross(right, forward)
    let cameraFromWorld = simd_float3x3(columns: (right, up, -forward)).transpose
    let t = -(cameraFromWorld * eye)
    return simd_float4x4(columns: (SIMD4(cameraFromWorld.columns.0, 0), SIMD4(cameraFromWorld.columns.1, 0), SIMD4(cameraFromWorld.columns.2, 0), SIMD4(t, 1)))
}

/// Infinite-far reversed-z, as the headset's own projections are, and what MetalSplatter's pass clears depth for (0 is far).
public func reversedZProjection(fovY: Float, aspect: Float, near: Float) -> simd_float4x4 {
    let ys = 1 / tan(fovY / 2)
    return simd_float4x4(columns: (SIMD4(ys / aspect, 0, 0, 0), SIMD4(0, ys, 0, 0), SIMD4(0, 0, 0, -1), SIMD4(0, 0, near, 0)))
}
