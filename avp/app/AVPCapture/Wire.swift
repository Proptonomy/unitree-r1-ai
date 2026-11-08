import Foundation
import simd

/// The wire and file format: little-endian packets. `avp/mac/wire.py` is the other half; keep them in step.
///
///   header (20 bytes): magic "AVP1", kind u8, source u8, side u8, tracked u8, seq u32, t f64
///   hand (760 bytes):  joint tracked mask u32, then 27 joints of px py pz qx qy qz qw (f32), in world (ARKit) frame
///   head (28 bytes):   px py pz qx qy qz qw (f32)
///   marker (28 bytes): the same, for a printed marker; side is its number
///   json:              UTF-8 status, hello or command
///   ping, pong:        the Mac sends ping with its clock in t; pong echoes it as f64 and carries the headset's in t
enum Kind: UInt8 { case hand = 1, head = 2, status = 3, hello = 4, ping = 5, pong = 6, command = 7, marker = 8 }

/// Every packet says where it came from, so a test stream can never be mistaken for a person.
enum Source: UInt8 { case arkit = 0, synthetic = 1 }

let headerSize = 20
let jointCount = 27

struct Header {
    var kind: Kind
    var source: Source = .arkit
    var side: UInt8 = 255        // 0 left, 1 right
    var tracked: UInt8 = 0
    var seq: UInt32 = 0
    var t: Double = 0
}

func encode(_ h: Header, payload: Data = Data()) -> Data {
    var out = Data(capacity: headerSize + payload.count)
    out.append(contentsOf: Array("AVP1".utf8))
    out.append(h.kind.rawValue)
    out.append(h.source.rawValue)
    out.append(h.side)
    out.append(h.tracked)
    withUnsafeBytes(of: h.seq.littleEndian) { out.append(contentsOf: $0) }
    withUnsafeBytes(of: h.t.bitPattern.littleEndian) { out.append(contentsOf: $0) }
    out.append(payload)
    return out
}

func decodeHeader(_ d: Data) -> (kind: UInt8, t: Double)? {
    guard d.count >= headerSize, d.prefix(4).elementsEqual(Array("AVP1".utf8)) else { return nil }
    let bits = d.subdata(in: (d.startIndex + 12)..<(d.startIndex + 20)).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    return (d[d.startIndex + 4], Double(bitPattern: UInt64(littleEndian: bits)))
}

/// position + quaternion (x y z w) from a rigid transform
func pose7(_ m: simd_float4x4) -> [Float] {
    let q = simd_quatf(m)
    return [m.columns.3.x, m.columns.3.y, m.columns.3.z, q.imag.x, q.imag.y, q.imag.z, q.real]
}

func floatData(_ v: [Float]) -> Data {
    var out = Data(capacity: v.count * 4)
    for f in v { withUnsafeBytes(of: f.bitPattern.littleEndian) { out.append(contentsOf: $0) } }
    return out
}
