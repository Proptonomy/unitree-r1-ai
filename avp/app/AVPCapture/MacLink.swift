import Foundation
import Network

/// The UDP link to the Mac: finds it by Bonjour (`_avpcapture._udp`) or a typed address, says hello once a second,
/// answers pings, and hands commands to `onCommand`. UDP on purpose: a lost hand packet is one late hand, never a
/// stalled stream. The lossless copy is on the headset (TakeRecorder).
final class MacLink: @unchecked Sendable {
    static let serviceType = "_avpcapture._udp"
    private let queue = DispatchQueue(label: "avp.link")
    private var browser: NWBrowser?
    private var connection: NWConnection?
    private var lastHeard = Date.distantPast
    private var timer: DispatchSourceTimer?
    private var seq: UInt32 = 0
    private var manualHost: String?
    private var endpointName = ""
    private var connectedAt = Date.distantPast
    private var nextResult = 0

    var onCommand: (@Sendable ([String: Any]) -> Void)?
    var onState: (@Sendable (_ connected: Bool, _ name: String) -> Void)?
    var helloInfo: (@Sendable () -> [String: Any])?

    func start(manualHost: String?) {
        queue.async { [self] in
            self.manualHost = manualHost?.trimmingCharacters(in: .whitespaces).nilIfEmpty
            connection?.cancel(); connection = nil
            browser?.cancel(); browser = nil
            if let host = self.manualHost {
                let parts = host.split(separator: ":")
                let port = parts.count > 1 ? UInt16(parts[1]) ?? 5444 : 5444
                connect(to: .hostPort(host: NWEndpoint.Host(String(parts[0])), port: NWEndpoint.Port(rawValue: port)!), name: host)
            } else {
                browse()
            }
            guard timer == nil else { return }
            let t = DispatchSource.makeTimerSource(queue: queue)
            t.schedule(deadline: .now(), repeating: 1.0)
            t.setEventHandler { [weak self] in self?.tick() }
            t.resume()
            timer = t
        }
    }

    private func browse() {
        let b = NWBrowser(for: .bonjour(type: Self.serviceType, domain: nil), using: .udp)
        b.browseResultsChangedHandler = { [weak self] results, _ in
            guard let self, self.connection == nil, let first = results.first else { return }
            var name = "mac"
            if case let .service(n, _, _, _) = first.endpoint { name = n }
            self.connect(to: first.endpoint, name: name)
        }
        b.start(queue: queue)
        browser = b
    }

    private func connect(to endpoint: NWEndpoint, name: String) {
        endpointName = name
        connectedAt = Date()
        let c = NWConnection(to: endpoint, using: .udp)
        c.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .failed, .cancelled:
                self.queue.async { if self.connection === c { self.connection = nil } }
            default: break
            }
        }
        c.start(queue: queue)
        connection = c
        receive(on: c)
        sendHello()
    }

    private func receive(on c: NWConnection) {
        c.receiveMessage { [weak self] data, _, _, error in
            guard let self else { return }
            if let data { self.handle(data, on: c) }
            if error == nil { self.receive(on: c) }
        }
    }

    private func handle(_ data: Data, on c: NWConnection) {
        guard let h = decodeHeader(data) else { return }
        lastHeard = Date()
        switch Kind(rawValue: h.kind) {
        case .ping:
            let now = CACurrentMediaTimeSeconds()
            var payload = Data()
            withUnsafeBytes(of: h.t.bitPattern.littleEndian) { payload.append(contentsOf: $0) }
            c.send(content: encode(Header(kind: .pong, t: now), payload: payload), completion: .contentProcessed { _ in })
        case .command:
            let body = data.subdata(in: (data.startIndex + headerSize)..<data.endIndex)
            if let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any] { onCommand?(obj) }
        default: break
        }
    }

    private func tick() {
        let alive = Date().timeIntervalSince(lastHeard) < 3
        onState?(connection != nil && alive, endpointName)
        sendHello()
        // UDP has no connection to lose: a Mac that went away, or a stale advertisement, is only silence. After 5 s of it
        // try the next one found. A typed address stays as it is: it was chosen.
        if connection != nil, manualHost == nil, !alive, Date().timeIntervalSince(connectedAt) > 5 {
            connection?.cancel()
            connection = nil
        }
        if connection == nil, manualHost == nil, let results = browser?.browseResults, !results.isEmpty {
            let sorted = results.map(\.endpoint).sorted { "\($0)" < "\($1)" }
            let endpoint = sorted[nextResult % sorted.count]
            nextResult += 1
            var name = "mac"
            if case let .service(n, _, _, _) = endpoint { name = n }
            connect(to: endpoint, name: name)
        }
    }

    private func sendHello() {
        guard let c = connection else { return }
        let body = (try? JSONSerialization.data(withJSONObject: helloInfo?() ?? [:])) ?? Data()
        c.send(content: encode(Header(kind: .hello, t: CACurrentMediaTimeSeconds()), payload: body),
               completion: .contentProcessed { _ in })
    }

    /// Fire and forget from any thread.
    func send(_ data: Data) {
        queue.async { [self] in connection?.send(content: data, completion: .contentProcessed { _ in }) }
    }
}

private extension String { var nilIfEmpty: String? { isEmpty ? nil : self } }
