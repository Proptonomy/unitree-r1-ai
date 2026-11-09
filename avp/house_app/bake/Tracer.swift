import Foundation
import Metal

/// A path tracer on the Mac's GPU for one job: how much light reaches a point, or what's seen along a ray. Metal ray tracing over the world's triangles, with the sky and sun and lamps as light.
struct LightRig {
    var sunDir = SIMD3<Float>(0.5, 0.6, 0.4)
    var sunE = SIMD3<Float>(3.3, 3.12, 2.85) * 2.2      // irradiance on a surface facing it: a 38 degree sun, about 5200 K
    var sunAngle: Float = 0.012                          // radians of jitter: a soft edge to the patch on the floor
    var skyScale: Float = 1
    var lamps: [(p: SIMD3<Float>, power: SIMD3<Float>)] = []
}

private let shaderSource = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Params {
    uint count; uint spp; uint seed; uint bounces;
    packed_float3 sunDir; float sunAngle;
    packed_float3 sunE; float skyScale;
    uint lampCount; uint radianceMode; float aoDistance; float pad1;
};
struct Sample { packed_float3 p; packed_float3 n; };
struct Lamp { packed_float3 p; packed_float3 power; };

static inline float3 tangentOf(float3 n) {
    float3 a = abs(n.x) > 0.5 ? float3(0, 1, 0) : float3(1, 0, 0);
    return normalize(cross(n, a));
}
static inline uint pcg(thread uint &s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
static inline float rnd(thread uint &s) { return float(pcg(s)) / 4294967296.0; }
static inline float3 cosine(float3 n, thread uint &s) {
    float r = sqrt(rnd(s)), a = 6.2831853 * rnd(s);
    float3 t = tangentOf(n), b = cross(n, t);
    return normalize(t * r * cos(a) + b * r * sin(a) + n * sqrt(max(0.0, 1.0 - r * r)));
}
// A clear afternoon: y is up. Radiance.
static inline float3 sky(float3 d, constant Params &P) {
    float y = d.y;
    if (y < 0) {
        return mix(float3(0.42, 0.42, 0.36), float3(0.20, 0.23, 0.14), saturate(-y * 5.0)) * 1.2 * P.skyScale;
    }
    float t = pow(saturate(y), 0.45);
    float3 c = mix(float3(1.30, 1.40, 1.55), float3(0.36, 0.58, 1.08), t);     // a clear northern sky: pale at the horizon, deep blue overhead
    float s = saturate(dot(d, normalize(float3(P.sunDir))));
    c += float3(1.0, 0.85, 0.65) * pow(s, 12.0) * 0.5;
    return c * P.skyScale;
}
static inline float3 jitterDir(float3 d, float angle, thread uint &s) {
    float3 t = tangentOf(d), b = cross(d, t);
    float r = angle * sqrt(rnd(s)), a = 6.2831853 * rnd(s);
    return normalize(d + t * r * cos(a) + b * r * sin(a));
}
#if 0
static inline bool blocked(float3 o, float3 d, float maxT, primitive_acceleration_structure as, thread intersector<triangle_data> &it) {
    ray r(o, d, 0.0, maxT);
    it.accept_any_intersection(true);
    auto h = it.intersect(r, as);
    it.accept_any_intersection(false);
    return h.type != intersection_type::none;
}
#endif
// Direct light at a point with normal n: the sun, and one lamp chosen at random.
static inline float3 direct(float3 x, float3 n, constant Params &P, device const Lamp *lamps, thread uint &s, primitive_acceleration_structure as, thread intersector<triangle_data> &it) {
    float3 e = 0;
    float3 sd = jitterDir(normalize(float3(P.sunDir)), P.sunAngle, s);
    float c = dot(n, sd);
    if (c > 0) {
        ray r(x + n * 0.002, sd, 0.0, 200.0);
        it.accept_any_intersection(true);
        auto h = it.intersect(r, as);
        it.accept_any_intersection(false);
        if (h.type == intersection_type::none) e += float3(P.sunE) * c;
    }
    if (P.lampCount > 0) {
        uint k = min(pcg(s) % P.lampCount, P.lampCount - 1);
        // a soft disc on the ceiling, facing down
        float a = 6.2831853 * rnd(s), rr = 0.16 * sqrt(rnd(s));
        float3 lp = float3(lamps[k].p) + float3(rr * cos(a), 0, rr * sin(a));
        float3 to = lp - x;
        // A ceiling light is a diffuser, not a point: nothing within half a metre of it gets the inverse square's spike. Without this a door reveal beside a lamp went white.
        float d2 = max(dot(to, to), 0.02) + 0.25;
        float d = sqrt(max(dot(to, to), 0.02));
        to /= d;
        float cs = dot(n, to), cl = max(-(-to.y), 0.0);
        cl = saturate(to.y);   // lit side is below it
        if (cs > 0 && cl > 0) {
            ray r(x + n * 0.002, to, 0.0, d - 0.03);
            it.accept_any_intersection(true);
            auto h = it.intersect(r, as);
            it.accept_any_intersection(false);
            if (h.type == intersection_type::none) e += float3(lamps[k].power) * float(P.lampCount) * cs * cl / (3.14159 * d2);
        }
    }
    return e;
}

kernel void bake(uint id [[thread_position_in_grid]],
                 constant Params &P [[buffer(0)]],
                 device const Sample *S [[buffer(1)]],
                 device float4 *out [[buffer(2)]],
                 device const packed_float3 *V [[buffer(3)]],
                 device const uint *I [[buffer(4)]],
                 device const packed_float3 *A [[buffer(5)]],
                 device const Lamp *lamps [[buffer(6)]],
                 primitive_acceleration_structure as [[buffer(7)]]) {
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    uint rng = (id * 1973u) ^ (P.seed * 9277u) ^ 0x9E3779B9u;
    pcg(rng);
    float3 p = float3(S[id].p), n = float3(S[id].n);
    float3 sum = 0;
    float back = 0;
    if (P.radianceMode == 2) {
        // ambient occlusion: how much of the near hemisphere is closed off, weighted by how near. x: the share.
        float occ = 0;
        for (uint i = 0; i < P.spp; i++) {
            float3 d = cosine(n, rng);
            ray r(p + n * 0.003, d, 0.0, P.aoDistance);
            auto h = it.intersect(r, as);
            if (h.type != intersection_type::none) occ += 1.0 - h.distance / P.aoDistance;
        }
        out[id] += float4(occ, 0, 0, 0);
        return;
    }
    for (uint i = 0; i < P.spp; i++) {
        float3 d, x = p + n * 0.003, acc = 0, T = 1;
        if (P.radianceMode != 0) {
            d = n;
            x = p;
        } else {
            d = cosine(n, rng);
            acc = 0;
        }
        for (uint b = 0; b < P.bounces; b++) {
            ray r(x, d, 0.0, 200.0);
            auto h = it.intersect(r, as);
            if (h.type == intersection_type::none) {
                acc += T * sky(d, P);
                break;
            }
            uint t = h.primitive_id;
            float3 a = V[I[3 * t]], e1 = float3(V[I[3 * t + 1]]) - a, e2 = float3(V[I[3 * t + 2]]) - a;
            float3 N = normalize(cross(e1, e2));
            bool facing = dot(N, d) < 0;
            if (!facing) { N = -N; if (b == 0) back += 1; }
            float3 hit = x + d * h.distance;
            float3 alb = float3(A[t]);
            float3 next = hit + N * 0.002;
            acc += T * alb / 3.14159 * direct(hit, N, P, lamps, rng, as, it);
            T *= alb;
            if (b >= 2) {
                float q = clamp(max(T.x, max(T.y, T.z)), 0.05, 1.0);
                if (rnd(rng) > q) break;
                T /= q;
            }
            d = cosine(N, rng);
            x = next;
        }
        if (P.radianceMode != 0) {
            sum += acc;
        } else {
            // irradiance: pi times the mean incoming radiance of cosine samples, and the direct light on the point itself
            sum += acc * 3.14159 + direct(p, n, P, lamps, rng, as, it);
        }
    }
    out[id] += float4(sum, back);
}
"""

final class Tracer {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipeline: MTLComputePipelineState
    let accel: MTLAccelerationStructure
    let vertexBuffer: MTLBuffer, indexBuffer: MTLBuffer, albedoBuffer: MTLBuffer, lampBuffer: MTLBuffer
    let rig: LightRig
    private var seed: UInt32 = 1

    private struct Params {
        var count: UInt32, spp: UInt32, seed: UInt32, bounces: UInt32
        var sx: Float, sy: Float, sz: Float, sunAngle: Float
        var ex: Float, ey: Float, ez: Float, skyScale: Float
        var lampCount: UInt32, radianceMode: UInt32, aoDistance: Float = 0.3, pad1: Float = 0
    }

    /// vertices and indices: everything that blocks light. albedo: linear rgb per triangle.
    init(vertices: [SIMD3<Float>], indices: [UInt32], albedo: [SIMD3<Float>], rig: LightRig) throws {
        guard let d = MTLCreateSystemDefaultDevice(), d.supportsRaytracing else { throw NSError(domain: "bake", code: 1, userInfo: [NSLocalizedDescriptionKey: "no ray tracing on this GPU"]) }
        device = d
        queue = d.makeCommandQueue()!
        self.rig = rig
        let lib = try d.makeLibrary(source: shaderSource, options: nil)
        pipeline = try d.makeComputePipelineState(function: lib.makeFunction(name: "bake")!)
        func packed(_ a: [SIMD3<Float>]) -> [Float] { a.flatMap { [$0.x, $0.y, $0.z] } }
        vertexBuffer = packed(vertices).withUnsafeBytes { d.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        indexBuffer = indices.withUnsafeBytes { d.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        albedoBuffer = packed(albedo).withUnsafeBytes { d.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let lampFloats = rig.lamps.flatMap { [$0.p.x, $0.p.y, $0.p.z, $0.power.x, $0.power.y, $0.power.z] }
        lampBuffer = (lampFloats.isEmpty ? [Float](repeating: 0, count: 6) : lampFloats).withUnsafeBytes { d.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }

        let geo = MTLAccelerationStructureTriangleGeometryDescriptor()
        geo.vertexBuffer = vertexBuffer
        geo.vertexStride = 12
        geo.vertexFormat = .float3
        geo.indexBuffer = indexBuffer
        geo.indexType = .uint32
        geo.triangleCount = indices.count / 3
        geo.opaque = true
        let desc = MTLPrimitiveAccelerationStructureDescriptor()
        desc.geometryDescriptors = [geo]
        let sizes = d.accelerationStructureSizes(descriptor: desc)
        let structure = d.makeAccelerationStructure(size: sizes.accelerationStructureSize)!
        let scratch = d.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate)!
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeAccelerationStructureCommandEncoder()!
        enc.build(accelerationStructure: structure, descriptor: desc, scratchBuffer: scratch, scratchBufferOffset: 0)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw e }
        accel = structure
    }

    /// samples: (point, normal). Each result: rgb (irradiance; or radiance in radianceMode, the normal then being the ray's direction) and the share of first bounces that hit a back face, which says the point is inside something.
    /// Ambient occlusion within `distance`: 0 open, 1 closed right up against it. Per sample.
    func occlusion(_ samples: [(p: SIMD3<Float>, n: SIMD3<Float>)], spp: Int = 256, distance: Float = 0.3) -> [Float] {
        trace(samples, spp: spp, mode: 2, aoDistance: distance).map { $0.rgb.x }
    }

    func trace(_ samples: [(p: SIMD3<Float>, n: SIMD3<Float>)], spp: Int, bounces: Int = 6, radianceMode: Bool = false) -> [(rgb: SIMD3<Float>, back: Float)] {
        trace(samples, spp: spp, bounces: bounces, mode: radianceMode ? 1 : 0, aoDistance: 0.3)
    }

    private func trace(_ samples: [(p: SIMD3<Float>, n: SIMD3<Float>)], spp: Int, bounces: Int = 6, mode: UInt32, aoDistance: Float) -> [(rgb: SIMD3<Float>, back: Float)] {
        guard !samples.isEmpty else { return [] }
        let raw = samples.flatMap { [$0.p.x, $0.p.y, $0.p.z, $0.n.x, $0.n.y, $0.n.z] }
        let sampleBuffer = raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let outBuffer = device.makeBuffer(length: samples.count * 16, options: .storageModeShared)!
        memset(outBuffer.contents(), 0, outBuffer.length)
        let perPass = 32
        let passes = max(1, spp / perPass)
        let batch = 200_000
        for _ in 0..<passes {
            let cb = queue.makeCommandBuffer()!
            var start = 0
            while start < samples.count {
                let n = min(batch, samples.count - start)
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pipeline)
                var params = Params(count: UInt32(n), spp: UInt32(perPass), seed: seed, bounces: UInt32(bounces),
                                    sx: rig.sunDir.x, sy: rig.sunDir.y, sz: rig.sunDir.z, sunAngle: rig.sunAngle,
                                    ex: rig.sunE.x, ey: rig.sunE.y, ez: rig.sunE.z, skyScale: rig.skyScale,
                                    lampCount: UInt32(rig.lamps.count), radianceMode: mode, aoDistance: aoDistance)
                seed &+= 1
                enc.setBytes(&params, length: MemoryLayout<Params>.size, index: 0)
                enc.setBuffer(sampleBuffer, offset: start * 24, index: 1)
                enc.setBuffer(outBuffer, offset: start * 16, index: 2)
                enc.setBuffer(vertexBuffer, offset: 0, index: 3)
                enc.setBuffer(indexBuffer, offset: 0, index: 4)
                enc.setBuffer(albedoBuffer, offset: 0, index: 5)
                enc.setBuffer(lampBuffer, offset: 0, index: 6)
                enc.setAccelerationStructure(accel, bufferIndex: 7)
                enc.useResource(accel, usage: .read)
                enc.useResource(vertexBuffer, usage: .read)
                enc.useResource(indexBuffer, usage: .read)
                enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(pipeline.maxTotalThreadsPerThreadgroup, 64), height: 1, depth: 1))
                enc.endEncoding()
                start += n
            }
            cb.commit()
            cb.waitUntilCompleted()
            if let e = cb.error { fatalError("GPU: \(e)") }
        }
        let p = outBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: samples.count)
        let total = Float(passes * perPass)
        return (0..<samples.count).map { i in
            let v = p[i]
            return (SIMD3(v.x, v.y, v.z) / total, v.w / total)
        }
    }
}
