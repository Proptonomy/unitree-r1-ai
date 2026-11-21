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
    private var resolvedHost = ""
    private var connectedAt = Date.distantPast
    private var nextResult = 0
    private var ready = false
    private var inFlight = 0
    private static let maxInFlight = 256
    /// The receiver listens on IPv4. Bonjour can also resolve to a link-local IPv6 address, and UDP has no handshake to reject it.
    private static var parameters: NWParameters {
        let p = NWParameters.udp
        (p.defaultProtocolStack.internetProtocol as? NWProtocolIP.Options)?.version = .v4
        return p
    }
    private var droppedPackets = 0
    private var lastNote = ""

    var onCommand: (@Sendable ([String: Any]) -> Void)?
    var onRobot: (@Sendable (RobotPicture) -> Void)?
    var onNote: (@Sendable (String) -> Void)?
    var onState: (@Sendable (_ connected: Bool, _ name: String) -> Void)?
    var helloInfo: (@Sendable () -> [String: Any])?

    func start(manualHost: String?) {
        queue.async { [self] in
            self.manualHost = manualHost?.trimmingCharacters(in: .whitespaces).nilIfEmpty
            connection?.cancel(); connection = nil; ready = false
            browser?.cancel(); browser = nil
            if let host = self.manualHost {
                if let typed = typedEndpoint { connect(to: typed, name: host) }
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

    private var typedEndpoint: NWEndpoint? {
        guard let host = manualHost else { return nil }
        let parts = host.split(separator: ":")
        guard let name = parts.first else { return nil }
        let typed = parts.count > 1 ? UInt16(parts[1]) ?? 5444 : 5444
        let port = NWEndpoint.Port(rawValue: typed) ?? NWEndpoint.Port(rawValue: 5444)!     // ":0" is not a port
        return .hostPort(host: NWEndpoint.Host(String(name)), port: port)
    }

    private func browse() {
        let b = NWBrowser(for: .bonjour(type: Self.serviceType, domain: nil), using: Self.parameters)
        b.stateUpdateHandler = { [weak self] state in
            switch state {
            case .waiting(let error), .failed(let error):
                self?.say("Can't look for the Mac (\(error)). Check Settings → Privacy & Security → Local Network, or type its address.")
            default: break
            }
        }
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
        ready = false
        inFlight = 0        // a cancelled connection's sends may never report back: its count must not block this one
        let c = NWConnection(to: endpoint, using: Self.parameters)
        c.stateUpdateHandler = { [weak self] state in      // on `queue`: c.start(queue:) below
            guard let self, self.connection === c else { return }
            switch state {
            case .ready:
                self.ready = true
                if case let .hostPort(host, _) = c.currentPath?.remoteEndpoint {
                    let raw = "\(host)".split(separator: "%").first.map(String.init) ?? ""
                    if !raw.isEmpty { self.resolvedHost = raw }
                } else if let typed = self.manualHost?.split(separator: ":").first {
                    self.resolvedHost = String(typed)
                }
                self.sendHello()
            case .waiting(let error):
                // Local Network refused, or no network. Nothing may queue meanwhile: hands come 180 times a second.
                self.ready = false
                self.say("Can't reach the Mac (\(error)). Check Settings → Privacy & Security → Local Network.")
            case .failed:
                self.ready = false
                self.connection = nil
            case .cancelled:
                self.ready = false
            default: break
            }
        }
        connection = c
        c.start(queue: queue)
        receive(on: c)
    }

    private func say(_ message: String) {
        guard message != lastNote else { return }
        lastNote = message
        onNote?(message)
    }

    private func receive(on c: NWConnection) {
        c.receiveMessage { [weak self] data, _, _, error in
            guard let self else { return }
            if let data { self.handle(data, on: c) }
            self.queue.async {
                guard self.connection === c else { return }
                if error == nil {
                    self.receive(on: c)
                } else {            // the next tick connects again
                    self.ready = false
                    self.connection = nil
                    c.cancel()
                }
            }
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
        case .robot:
            if let picture = decodeRobot(data) { onRobot?(picture) }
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
            ready = false
        }
        if connection == nil, let typed = typedEndpoint {
            connect(to: typed, name: manualHost ?? "")
            return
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
        guard ready, let c = connection else { return }
        let body = (try? JSONSerialization.data(withJSONObject: helloInfo?() ?? [:])) ?? Data()
        c.send(content: encode(Header(kind: .hello, t: CACurrentMediaTimeSeconds()), payload: body),
               completion: .contentProcessed { _ in })
    }

    /// Fire and forget from any thread. Dropped unless the link is up: the lossless copy has it, and a queue would only grow.
    func send(_ data: Data) {
        queue.async { [self] in
            guard ready, inFlight < Self.maxInFlight, let c = connection else { droppedPackets += 1; return }
            inFlight += 1
            c.send(content: data, completion: .contentProcessed { [weak self] _ in      // on `queue`
                if let self, self.connection === c { self.inFlight -= 1 }
            })
        }
    }

    /// Packets that found no link. Not lost from a take: TakeRecorder writes them first.
    var dropped: Int { queue.sync { droppedPackets } }

    /// Resolved IPv4 address of the connected Mac (from Bonjour path or manual host).
    var peerHost: String { queue.sync { resolvedHost } }
}

private extension String { var nilIfEmpty: String? { isEmpty ? nil : self } }
