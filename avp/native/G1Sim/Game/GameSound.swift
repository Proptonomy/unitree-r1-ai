import AVFoundation
import Foundation

/// The game's sounds, synthesised here from sine partials and shaped noise: no recorded or downloaded audio, so there's no licence to track.
/// Mono 48 kHz float. The app plays them as spatial sources at the thing they're about (GameMarks); the Mac check writes them as WAVs to listen to.
enum GameSound: String, CaseIterable {
    case start          // a chore begins: two rising notes
    case pickup         // a soft pop
    case drop           // a low thud
    case done           // a chore passes: a bright arpeggio
    case fail           // time's up or it fell: two falling notes
    case tick           // each of the last ten seconds
    case shiftOver      // the shift is over: a longer chord
    case step           // a tutorial step passed

    static let rate = 48_000.0

    /// The samples, -1...1.
    var samples: [Float] {
        switch self {
        case .start: return Self.notes([(659.3, 0, 0.12), (987.8, 0.11, 0.22)], gain: 0.35)
        case .pickup: return Self.pop(from: 520, to: 880, seconds: 0.09, gain: 0.4)
        case .drop: return Self.thud(seconds: 0.35, gain: 0.7)
        case .done: return Self.notes([(523.3, 0, 0.5), (659.3, 0.08, 0.45), (784.0, 0.16, 0.4), (1046.5, 0.24, 0.6)], gain: 0.28)
        case .fail: return Self.notes([(392.0, 0, 0.25), (311.1, 0.22, 0.45)], gain: 0.3, bright: 0.05)
        case .tick: return Self.notes([(1318.5, 0, 0.05)], gain: 0.18)
        case .shiftOver: return Self.notes([(392.0, 0, 1.2), (523.3, 0.12, 1.1), (659.3, 0.24, 1.0), (784.0, 0.36, 1.2), (1046.5, 0.5, 1.0)], gain: 0.22)
        case .step: return Self.notes([(880.0, 0, 0.12), (1174.7, 0.09, 0.2)], gain: 0.25)
        }
    }

    var buffer: AVAudioPCMBuffer? {
        let s = samples
        guard let format = AVAudioFormat(standardFormatWithSampleRate: Self.rate, channels: 1),
              let b = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(s.count)) else { return nil }
        b.frameLength = AVAudioFrameCount(s.count)
        s.withUnsafeBufferPointer { src in b.floatChannelData![0].update(from: src.baseAddress!, count: s.count) }
        return b
    }

    /// Notes: (Hz, start s, length s). Each a sine with a little second and third harmonic, a 5 ms attack and an exponential tail.
    private static func notes(_ list: [(Double, Double, Double)], gain: Float, bright: Double = 0.25) -> [Float] {
        let end = list.map { $0.1 + $0.2 }.max() ?? 0
        var out = [Float](repeating: 0, count: Int((end + 0.05) * rate))
        for (hz, at, len) in list {
            let first = Int(at * rate), n = Int(len * rate)
            for i in 0..<n where first + i < out.count {
                let t = Double(i) / rate
                let env = min(1, t / 0.005) * exp(-4.5 * t / len)
                let w = 2 * Double.pi * hz * t
                out[first + i] += Float(env * (sin(w) + bright * sin(2 * w) + bright * 0.4 * sin(3 * w)))
            }
        }
        return normalised(out, gain)
    }

    private static func pop(from: Double, to: Double, seconds: Double, gain: Float) -> [Float] {
        let n = Int(seconds * rate)
        var phase = 0.0
        return normalised((0..<n).map { i in
            let t = Double(i) / Double(n)
            phase += 2 * .pi * (from + (to - from) * t) / rate
            return Float(sin(phase) * min(1, t * 40) * pow(1 - t, 2))
        }, gain)
    }

    /// A falling sine under filtered noise, from a fixed seed so it's the same every time.
    private static func thud(seconds: Double, gain: Float) -> [Float] {
        let n = Int(seconds * rate)
        var seed: UInt32 = 0x2545F491, lp = 0.0, phase = 0.0
        return normalised((0..<n).map { i in
            let t = Double(i) / rate
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5
            let noise = Double(seed) / Double(UInt32.max) * 2 - 1
            lp += 0.08 * (noise - lp)
            phase += 2 * .pi * (110 - 60 * t / seconds) / rate
            return Float((sin(phase) * 0.8 + lp * 1.5) * min(1, t / 0.002) * exp(-9 * t))
        }, gain)
    }

    private static func normalised(_ x: [Float], _ gain: Float) -> [Float] {
        let peak = x.map(abs).max() ?? 0
        guard peak > 0 else { return x }
        return x.map { $0 / peak * gain }
    }

    /// For listening on the Mac.
    func writeWAV(to url: URL) throws {
        guard let b = buffer else { throw NSError(domain: "GameSound", code: 1) }
        let f = try AVAudioFile(forWriting: url, settings: b.format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        try f.write(from: b)
    }
}
