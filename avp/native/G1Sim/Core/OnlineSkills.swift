import CryptoKit
import Foundation
import Observation

enum OnlineSkillSource: String, Codable, CaseIterable, Identifiable, Sendable {
    case aspire, groot, models
    var id: String { rawValue }
    var title: String {
        switch self {
        case .aspire: return "ASPIRE"
        case .groot: return "Isaac-GR00T"
        case .models: return "NVIDIA models"
        }
    }
    var repository: String? {
        switch self {
        case .aspire: return "NVlabs/ASPIRE"
        case .groot: return "NVIDIA/Isaac-GR00T"
        case .models: return nil
        }
    }
}

enum OnlineSkillKind: String, Codable, CaseIterable, Identifiable, Sendable {
    case recipe, integration, policy, playbook
    var id: String { rawValue }
    var title: String {
        switch self {
        case .recipe: return "Recipe · adaptation needed"
        case .integration: return "Integration guide"
        case .policy: return "Policy · GPU and adapter needed"
        case .playbook: return "JSON · validate before import"
        }
    }
    var requirement: String {
        switch self {
        case .recipe: return "Read the strategy and recovery steps. Its perception and robot primitives need adaptation and evaluation in our simulator."
        case .integration: return "Documentation for an upstream robot or benchmark. No policy runtime is connected to Robot World."
        case .policy: return "Model weights are not downloaded. Running this policy needs supported observations/actions, an embodiment adapter and a GPU inference service."
        case .playbook: return "Import validates the bounded version-1 movement format. Play explicitly in a mesh world; import does not start motion or prove task success."
        }
    }
}

struct OnlineSkillEntry: Codable, Hashable, Identifiable, Sendable {
    let id: String
    let source: OnlineSkillSource
    let kind: OnlineSkillKind
    let title: String
    let path: String
    let revision: String
    let sourceURL: URL
    let contentURL: URL

    var searchableText: String { "\(title) \(path) \(source.title) \(kind.title)" }
    static func isRevision(_ value: String) -> Bool {
        value.count == 40 && value.allSatisfy { "0123456789abcdef".contains($0) }
    }
    var valid: Bool {
        guard Self.isRevision(revision), !title.isEmpty, title.count < 400,
              !path.split(separator: "/").contains("..") else { return false }
        if source == .models {
            return kind == .policy && path.hasPrefix("nvidia/GR00T") && path.split(separator: "/").count == 2
                && sourceURL == URL(string: "https://huggingface.co/\(path)/tree/\(revision)")
                && contentURL == URL(string: "https://huggingface.co/\(path)/raw/\(revision)/README.md")
        }
        guard let repo = source.repository else { return false }
        return sourceURL == Self.githubURL(repo, revision, path, raw: false)
            && contentURL == Self.githubURL(repo, revision, path, raw: true)
            && OnlineSkillCatalog.kind(for: path, source: source) == kind
    }

    static func githubURL(_ repo: String, _ revision: String, _ path: String, raw: Bool) -> URL {
        let base = raw ? "https://raw.githubusercontent.com" : "https://github.com"
        return URL(string: base)!.appendingPathComponent(repo)
            .appendingPathComponent(raw ? revision : "blob/\(revision)").appendingPathComponent(path)
    }
}

enum OnlineSkillError: LocalizedError {
    case message(String)
    var errorDescription: String? { if case .message(let value) = self { return value }; return nil }
}

/// Parses public indexes, never executes repository code or agent instructions.
enum OnlineSkillCatalog {
    struct Tree: Decodable {
        struct File: Decodable { let path: String; let type: String }
        let sha: String
        let truncated: Bool
        let tree: [File]
    }
    struct Model: Decodable { let id: String; let sha: String? }
    struct Commit: Decodable { let sha: String }

    static func kind(for path: String, source: OnlineSkillSource) -> OnlineSkillKind? {
        guard !path.hasPrefix("/"), !path.split(separator: "/").contains("..") else { return nil }
        switch source {
        case .aspire:
            let recipe = path.hasPrefix(".claude/skills/iterative-debugging/skills/")
                || path.hasPrefix(".claude/skills/iterative-debugging/behavior/skills/")
                || path.hasPrefix(".agents/skills/manipulation-tasks/")
                || path.hasPrefix("examples/yam_real/")
            return recipe && path.hasSuffix(".md") ? .recipe : nil
        case .groot:
            return path == "README.md" || (path.hasPrefix("examples/") && path.hasSuffix("/README.md")) ? .integration : nil
        case .models: return nil
        }
    }

    static func github(_ data: Data, source: OnlineSkillSource, revision: String) throws -> [OnlineSkillEntry] {
        let tree = try JSONDecoder().decode(Tree.self, from: data)
        guard !tree.truncated, OnlineSkillEntry.isRevision(tree.sha), OnlineSkillEntry.isRevision(revision), let repo = source.repository else {
            throw OnlineSkillError.message("Incomplete repository index. Keeping the previous listing.")
        }
        return unique(tree.tree.compactMap { file in
            guard file.type == "blob", let kind = kind(for: file.path, source: source) else { return nil }
            let name = file.path.split(separator: "/").last.map(String.init) ?? file.path
            let parent = file.path.split(separator: "/").dropLast().last.map(String.init) ?? repo
            let title = ["README.md", "SKILL.md", "TASK_CONTEXT.md"].contains(name) ? parent : (name as NSString).deletingPathExtension
            return OnlineSkillEntry(id: "\(source.rawValue):\(file.path)", source: source, kind: kind,
                title: title.replacingOccurrences(of: "_", with: " ").replacingOccurrences(of: "-", with: " "),
                path: file.path, revision: revision,
                sourceURL: OnlineSkillEntry.githubURL(repo, revision, file.path, raw: false),
                contentURL: OnlineSkillEntry.githubURL(repo, revision, file.path, raw: true))
        })
    }

    static func models(_ data: Data) throws -> [OnlineSkillEntry] {
        unique(try JSONDecoder().decode([Model].self, from: data).compactMap { model in
            guard model.id.hasPrefix("nvidia/GR00T"), model.id.split(separator: "/").count == 2,
                  let sha = model.sha, OnlineSkillEntry.isRevision(sha),
                  let source = URL(string: "https://huggingface.co/\(model.id)/tree/\(sha)"),
                  let content = URL(string: "https://huggingface.co/\(model.id)/raw/\(sha)/README.md") else { return nil }
            return OnlineSkillEntry(id: "models:\(model.id)", source: .models, kind: .policy,
                title: model.id.replacingOccurrences(of: "nvidia/", with: ""), path: model.id,
                revision: sha, sourceURL: source, contentURL: content)
        })
    }

    private static func unique(_ entries: [OnlineSkillEntry]) -> [OnlineSkillEntry] {
        var seen = Set<String>()
        return entries.filter { $0.valid && seen.insert($0.id).inserted }.sorted { $0.path < $1.path }
    }

    static func search(_ entries: [OnlineSkillEntry], text: String, source: OnlineSkillSource?, kind: OnlineSkillKind?) -> [OnlineSkillEntry] {
        let terms = text.split(whereSeparator: \.isWhitespace)
        return entries.filter { entry in
            (source == nil || entry.source == source) && (kind == nil || entry.kind == kind)
                && terms.allSatisfy { entry.searchableText.localizedCaseInsensitiveContains(String($0)) }
        }
    }
}

struct OnlineSkillHTTP {
    let session: URLSession
    init(session: URLSession? = nil) {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 20
        config.timeoutIntervalForResource = 30
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        self.session = session ?? URLSession(configuration: config)
    }

    func data(_ url: URL, limit: Int) async throws -> Data {
        guard Self.publicURL(url) else { throw OnlineSkillError.message("Use a direct HTTPS link without embedded credentials.") }
        var request = URLRequest(url: url)
        request.setValue("RobotWorld-SkillBrowser/1", forHTTPHeaderField: "User-Agent")
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse, let final = response.url, Self.publicURL(final) else { throw OnlineSkillError.message("No secure HTTP response.") }
        guard (200..<300).contains(http.statusCode) else {
            let why = [403, 429].contains(http.statusCode) ? "Access or rate limit" : "HTTP \(http.statusCode)"
            throw OnlineSkillError.message("\(why). Public access only; try Refresh later or open the source.")
        }
        guard response.expectedContentLength <= Int64(limit) else { throw OnlineSkillError.message("This file exceeds the browser's size limit.") }
        var data = Data()
        for try await byte in bytes {
            try Task.checkCancellation()
            guard data.count < limit else { throw OnlineSkillError.message("This file exceeds the browser's size limit.") }
            data.append(byte)
        }
        return data
    }

    func entries(_ source: OnlineSkillSource) async throws -> [OnlineSkillEntry] {
        if let repo = source.repository {
            let commitsURL = URL(string: "https://api.github.com/repos/\(repo)/commits?sha=main&per_page=1")!
            let commits = try JSONDecoder().decode([OnlineSkillCatalog.Commit].self, from: await data(commitsURL, limit: 262_144))
            guard let commit = commits.first, OnlineSkillEntry.isRevision(commit.sha) else { throw OnlineSkillError.message("No valid repository revision returned.") }
            let url = URL(string: "https://api.github.com/repos/\(repo)/git/trees/\(commit.sha)?recursive=1")!
            return try OnlineSkillCatalog.github(await data(url, limit: 4_000_000), source: source, revision: commit.sha)
        }
        let url = URL(string: "https://huggingface.co/api/models?author=nvidia&search=GR00T&limit=100&sort=lastModified&direction=-1&full=true")!
        return try OnlineSkillCatalog.models(await data(url, limit: 2_000_000))
    }

    func content(_ entry: OnlineSkillEntry) async throws -> Data {
        guard entry.valid else { throw OnlineSkillError.message("Invalid source or revision. Refresh the listing.") }
        return try await data(entry.contentURL, limit: entry.kind == .playbook ? 65_536 : 262_144)
    }

    static func publicURL(_ url: URL) -> Bool {
        url.scheme == "https" && url.host != nil && url.user == nil && url.password == nil
    }

    func candidate(_ url: URL) async throws -> OnlineSkillCandidate {
        let data = try await data(url, limit: 65_536)
        let program: SkillProgram
        do { program = try SkillProgram.load(data) }
        catch { throw OnlineSkillError.message("This link is not a compatible version-1 JSON playbook: \(error.localizedDescription)") }
        return OnlineSkillCandidate(program: program, source: url,
            digest: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined())
    }
}

struct OnlineSkillCandidate {
    let program: SkillProgram
    let source: URL
    let digest: String
    var provenance: String { "\(source.absoluteString) · SHA-256 \(digest)" }
}

/// Last successful listing survives offline launches. Partial failures retain
/// each source's previous entries and date; a refresh never imports or plays.
@MainActor @Observable
final class OnlineSkillLibrary {
    private struct FetchResult: Sendable {
        let source: OnlineSkillSource
        let entries: [OnlineSkillEntry]?
        let problem: String?
    }
    struct Snapshot: Codable {
        var entries: [OnlineSkillEntry] = []
        var fetched: [String: Date] = [:]
    }
    private(set) var snapshot = Snapshot()
    private(set) var loading = false
    private(set) var problems: [String: String] = [:]
    private let cache: URL?
    private let http: OnlineSkillHTTP

    init(cache: URL?, http: OnlineSkillHTTP = OnlineSkillHTTP()) {
        self.cache = cache
        self.http = http
        if let cache, let data = try? Data(contentsOf: cache), data.count <= 2_000_000,
           let value = try? JSONDecoder().decode(Snapshot.self, from: data), value.entries.allSatisfy(\.valid),
           Set(value.entries.map(\.id)).count == value.entries.count {
            snapshot = value
        }
    }

    func refresh() async {
        guard !loading else { return }
        loading = true
        defer { loading = false }
        let client = http
        let results = await withTaskGroup(of: FetchResult.self) { group in
            for source in OnlineSkillSource.allCases {
                group.addTask { [source, client] in
                    do { return FetchResult(source: source, entries: try await client.entries(source), problem: nil) }
                    catch { return FetchResult(source: source, entries: nil, problem: error.localizedDescription) }
                }
            }
            var results: [FetchResult] = []
            for await result in group { results.append(result) }
            return results
        }
        guard !Task.isCancelled else { return }
        for result in results {
            let source = result.source
            if let entries = result.entries {
                guard !entries.isEmpty, entries.allSatisfy({ $0.source == source }) else { problems[source.rawValue] = "No valid matching entries returned; previous listing retained."; continue }
                snapshot.entries.removeAll { $0.source == source }
                snapshot.entries.append(contentsOf: entries)
                snapshot.fetched[source.rawValue] = Date()
                problems[source.rawValue] = nil
            } else { problems[source.rawValue] = result.problem ?? "The source could not be loaded." }
        }
        if let cache, let data = try? JSONEncoder().encode(snapshot) {
            do {
                try FileManager.default.createDirectory(at: cache.deletingLastPathComponent(), withIntermediateDirectories: true)
                try data.write(to: cache, options: .atomic)
            } catch { problems["cache"] = "The listing could not be saved for offline use." }
        }
    }

    func content(_ entry: OnlineSkillEntry) async throws -> Data { try await http.content(entry) }
    func candidate(_ url: URL) async throws -> OnlineSkillCandidate { try await http.candidate(url) }
}
