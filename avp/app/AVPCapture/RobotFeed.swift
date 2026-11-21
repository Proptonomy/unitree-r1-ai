#if os(visionOS)
import Foundation
import Observation
import SwiftUI
import UIKit

/// Pulls low-latency robot camera frames and live telemetry from r1_teleop.py's local relay while the capture space is open.
@MainActor
@Observable
final class RobotFeed {
    var frame: UIImage?
    var fps: Double = 0
    var backend: String = ""
    var mode: String = ""
    var battery: Int?
    var tiltDeg: Double?
    var armsActive = false
    var walkActive = false
    var lastFrameAt: Date?
    var relayHost: String = ""
    var relayPort: Int = 0

    private var loopTask: Task<Void, Never>?
    private let session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 0.65
        cfg.timeoutIntervalForResource = 0.85
        cfg.urlCache = nil
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: cfg)
    }()

    var available: Bool { !relayHost.isEmpty && relayPort > 0 }

    func configure(host: String, port: Int, meta: [String: Any]) {
        if !host.isEmpty { relayHost = host }
        relayPort = port
        applyTelemetry(meta)
    }

    func applyTelemetry(_ obj: [String: Any]) {
        if let b = obj["backend"] as? String { backend = b }
        if let m = obj["mode"] as? String { mode = m }
        if let bat = obj["battery"] as? Int { battery = bat }
        else if let batD = obj["battery"] as? Double, batD.isFinite { battery = Int(batD.rounded()) }
        if let tilt = obj["tilt_deg"] as? Double, tilt.isFinite { tiltDeg = tilt }
        if let a = obj["arms_active"] as? Bool { armsActive = a }
        if let w = obj["walk_active"] as? Bool { walkActive = w }
    }

    func start() {
        guard loopTask == nil else { return }
        loopTask = Task { [weak self] in
            var framesInSec = 0
            var secStart = CACurrentMediaTime()
            while !Task.isCancelled {
                guard let self else { return }
                let now = CACurrentMediaTime()
                if now - secStart >= 1.0 {
                    self.fps = Double(framesInSec) / (now - secStart)
                    framesInSec = 0
                    secStart = now
                }
                guard self.available,
                      let url = URL(string: "http://\(self.relayHost):\(self.relayPort)/frame.jpg") else {
                    try? await Task.sleep(for: .milliseconds(250))
                    continue
                }
                let t0 = CACurrentMediaTime()
                if let (data, resp) = try? await self.session.data(from: url),
                   let http = resp as? HTTPURLResponse, http.statusCode == 200,
                   let img = UIImage(data: data) {
                    self.frame = img
                    self.lastFrameAt = Date()
                    framesInSec += 1
                    if let hdr = http.value(forHTTPHeaderField: "X-Robot-Mode") { self.mode = hdr }
                    if let hdr = http.value(forHTTPHeaderField: "X-Robot-Backend") { self.backend = hdr }
                    if let hdr = http.value(forHTTPHeaderField: "X-Robot-Battery"), let b = Int(hdr) { self.battery = b }
                    if let hdr = http.value(forHTTPHeaderField: "X-Robot-Tilt"), let td = Double(hdr) { self.tiltDeg = td }
                }
                let elapsed = CACurrentMediaTime() - t0
                let waitMs = max(15, Int(((1.0 / 15.0) - elapsed) * 1000))
                try? await Task.sleep(for: .milliseconds(waitMs))
            }
        }
    }

    func stop() {
        loopTask?.cancel()
        loopTask = nil
        fps = 0
    }
}
#endif
