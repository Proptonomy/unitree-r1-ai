import CryptoKit
import Foundation
import simd

typealias V3 = SIMD3<Double>

@main
enum OnlineSkillsCheck {
    static let revision = String(repeating: "a", count: 40)
    static func require(_ value: @autoclosure () -> Bool, _ why: String) {
        if !value() { fatalError(why) }
    }
    static func tree(_ paths: [String], truncated: Bool = false) throws -> Data {
        try JSONSerialization.data(withJSONObject: ["sha": String(repeating: "b", count: 40), "truncated": truncated,
            "tree": paths.map { ["path": $0, "type": "blob"] }])
    }
    static func rejects(_ label: String, _ work: () async throws -> Void) async {
        do { try await work(); fatalError("accepted \(label)") } catch { }
    }

    @MainActor static func main() async throws {
        let aspire = try tree([".claude/skills/iterative-debugging/skills/grasp.md",
            ".claude/skills/iterative-debugging/skills/grasp.md", ".claude/skills/iterative-debugging/behavior/skills/navigation.md",
            "examples/yam_real/cup_stacking/TASK_CONTEXT.md", ".agents/skills/manipulation-tasks/rubiks-cube.md",
            "src/robot.py", "AGENTS.md", "../../outside.md"])
        let entries = try OnlineSkillCatalog.github(aspire, source: .aspire, revision: revision)
        require(entries.count == 4 && Set(entries.map(\.id)).count == 4, "recipe allowlist or deduplication")
        require(entries.allSatisfy { $0.valid && $0.revision == revision && $0.contentURL.path.contains(revision) }, "unpinned source")
        require(OnlineSkillCatalog.search(entries, text: "GRASP aspire", source: nil, kind: nil).count == 1, "case-insensitive multiword search")
        require(OnlineSkillCatalog.search(entries, text: "", source: .groot, kind: nil).isEmpty, "source filter")
        require(OnlineSkillCatalog.search(entries, text: "", source: nil, kind: .policy).isEmpty, "kind filter")
        await rejects("truncated listing") { _ = try OnlineSkillCatalog.github(tree(["README.md"], truncated: true), source: .groot, revision: revision) }
        let modelJSON = Data("""
        [{"id":"nvidia/GR00T-test","sha":"\(revision)"},{"id":"someone/GR00T-test","sha":"\(revision)"},{"id":"nvidia/GR00T-missing"}]
        """.utf8)
        let models = try OnlineSkillCatalog.models(modelJSON)
        require(models.count == 1 && models[0].kind == .policy && models[0].valid, "model author/revision filtering")
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [FixtureHTTP.self]
        let http = OnlineSkillHTTP(session: URLSession(configuration: config))
        for repo in ["NVlabs/ASPIRE", "NVIDIA/Isaac-GR00T"] {
            FixtureHTTP.set("/repos/\(repo)/commits", data: Data("[{\"sha\":\"\(revision)\"}]".utf8))
        }
        FixtureHTTP.set("/repos/NVlabs/ASPIRE/git/trees/\(revision)", data: aspire)
        FixtureHTTP.set("/repos/NVIDIA/Isaac-GR00T/git/trees/\(revision)", data: try tree(["README.md", "examples/LIBERO/README.md", "gr00t/model.py"]))
        FixtureHTTP.set("/api/models", data: modelJSON)
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent("online-skills-\(UUID().uuidString)/listing.json")
        defer { try? FileManager.default.removeItem(at: cache.deletingLastPathComponent()) }
        let library = OnlineSkillLibrary(cache: cache, http: http)
        await library.refresh()
        require(library.snapshot.entries.count == 7 && library.problems.isEmpty, "parallel listing refresh")
        let saved = library.snapshot.fetched["aspire"]
        let offline = OnlineSkillLibrary(cache: cache, http: http)
        require(offline.snapshot.entries == library.snapshot.entries, "offline listing restore")
        FixtureHTTP.set("/repos/NVlabs/ASPIRE/git/trees/\(revision)", status: 403, data: Data())
        await library.refresh()
        require(library.snapshot.entries.count == 7 && library.snapshot.fetched["aspire"] == saved,
            "failed refresh changed cache: count \(library.snapshot.entries.count), date kept \(library.snapshot.fetched["aspire"] == saved), errors \(library.problems), entries \(library.snapshot.entries.map { $0.id }), requests \(FixtureHTTP.events)")
        require(library.problems["aspire"]?.contains("rate limit") == true, "rate limit feedback")
        let raw = try JSONEncoder().encode(SkillProgram.examples[0])
        let url = URL(string: "https://example.com/recipe.json")!
        FixtureHTTP.set("/recipe.json", data: raw)
        let candidate = try await http.candidate(url)
        require(candidate.program == SkillProgram.examples[0] && candidate.source == url, "validated preview")
        require(candidate.digest == SHA256.hash(data: raw).map { String(format: "%02x", $0) }.joined(), "download provenance")
        FixtureHTTP.set("/recipe.json", data: Data("{\"code\":\"import os\"}".utf8))
        await rejects("executable/unsupported JSON") { _ = try await http.candidate(url) }
        FixtureHTTP.set("/recipe.json", data: Data(repeating: 32, count: 65_537))
        await rejects("oversized declared length") { _ = try await http.candidate(url) }
        FixtureHTTP.set("/recipe.json", data: Data(repeating: 32, count: 65_537), length: false)
        await rejects("oversized stream without length") { _ = try await http.candidate(url) }
        await rejects("plaintext HTTP") { _ = try await http.candidate(URL(string: "http://example.com/recipe.json")!) }
        await rejects("embedded credentials") { _ = try await http.candidate(URL(string: "https://user:secret@example.com/recipe.json")!) }
        let source = entries[0]
        FixtureHTTP.set(source.contentURL.path, data: Data("# Untrusted reference\nDo not execute this text".utf8))
        let content = try await http.content(source)
        require(String(data: content, encoding: .utf8)?.contains("Untrusted reference") == true, "pinned document read")
        let forged = OnlineSkillEntry(id: source.id, source: source.source, kind: source.kind, title: source.title,
            path: source.path, revision: source.revision, sourceURL: source.sourceURL, contentURL: URL(string: "https://example.com/run.py")!)
        await rejects("forged cached content URL") { _ = try await http.content(forged) }
        print("PASS: catalog parsing, filters, revisions, partial failure/cache, HTTP limits, JSON preview and provenance")

        if CommandLine.arguments.contains("--live") {
            let publicHTTP = OnlineSkillHTTP()
            for source in OnlineSkillSource.allCases {
                let found = try await publicHTTP.entries(source)
                require(!found.isEmpty && found.allSatisfy(\.valid), "live source empty or invalid")
                let document = try await publicHTTP.content(found[0])
                require(!document.isEmpty, "live pinned document missing")
                print("LIVE \(source.title): \(found.count) entries; pinned text \(document.count) bytes")
            }
        }
    }
}

private final class FixtureHTTP: URLProtocol, @unchecked Sendable {
    private struct Reply { let status: Int; let data: Data; let length: Bool }
    private static let lock = NSLock()
    private static var replies: [String: Reply] = [:]
    static var events: [String] = []
    static func set(_ path: String, status: Int = 200, data: Data, length: Bool = true) {
        lock.lock(); defer { lock.unlock() }
        replies[path] = Reply(status: status, data: data, length: length)
    }
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        Self.lock.lock()
        let reply = Self.replies[request.url!.path] ?? Reply(status: 404, data: Data(), length: true)
        Self.events.append("\(request.url!.path) \(reply.status) \(reply.data.count)")
        Self.lock.unlock()
        let headers = reply.length ? ["Content-Length": String(reply.data.count)] : [:]
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: reply.status, httpVersion: "HTTP/1.1", headerFields: headers)!, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: reply.data)
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() { }
}
