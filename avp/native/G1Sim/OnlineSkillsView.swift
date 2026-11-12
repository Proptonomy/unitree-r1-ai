import SwiftUI

/// Public repository text is displayed as reference material, never instructions
/// to execute. Only validated JSON can enter the native movement player.
struct OnlineSkillsView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var source: OnlineSkillSource?
    @State private var kind: OnlineSkillKind?
    @State private var selected: OnlineSkillEntry?
    @State private var importURL = false

    var body: some View {
        NavigationStack {
            let library = model.onlineSkills
            let entries = OnlineSkillCatalog.search(library.snapshot.entries, text: query, source: source, kind: kind)
            List {
                Section {
                    Text("Browse upstream strategies, integration guides and policy model cards. Compatibility with this robot has not been evaluated.")
                        .font(.callout).foregroundStyle(.secondary)
                    Picker("Source", selection: $source) {
                        Text("All sources").tag(Optional<OnlineSkillSource>.none)
                        ForEach(OnlineSkillSource.allCases) { Text($0.title).tag(Optional($0)) }
                    }
                    Picker("Type", selection: $kind) {
                        Text("All types").tag(Optional<OnlineSkillKind>.none)
                        ForEach([OnlineSkillKind.recipe, .integration, .policy]) { Text($0.title).tag(Optional($0)) }
                    }
                    Button("Import a public JSON link…") { importURL = true }
                }
                Section("\(entries.count) entries") {
                    if library.loading { HStack { ProgressView(); Text("Refreshing public sources…") } }
                    if entries.isEmpty, !library.loading {
                        Text(library.snapshot.entries.isEmpty ? "Tap Refresh to fetch the public listings. An internet connection is needed the first time." : "No matching entries. Try another search or filter.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(entries) { entry in
                        Button { selected = entry } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(entry.title).font(.headline)
                                Text("\(entry.source.title) · \(entry.kind.title)").font(.caption)
                                Text(entry.path).font(.caption2).foregroundStyle(.secondary)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .foregroundStyle(.primary)
                    }
                }
                Section("Listing status") {
                    ForEach(OnlineSkillSource.allCases) { item in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(item.title).font(.callout.weight(.semibold))
                            if let date = library.snapshot.fetched[item.rawValue] {
                                Text("Saved listing: \(date.formatted(date: .abbreviated, time: .shortened))").font(.caption)
                            } else { Text("No saved listing").font(.caption) }
                            if let error = library.problems[item.rawValue] { Text(error).font(.caption).foregroundStyle(.orange) }
                        }
                    }
                    if let error = library.problems["cache"] { Text(error).font(.caption).foregroundStyle(.orange) }
                    Text("Saved listings work offline. Reading source text needs a connection. Only public metadata and text are fetched; no upstream code or model weights run here.")
                        .font(.caption).foregroundStyle(.secondary)
                    Link("GR00T 2 project and release information", destination: URL(string: "https://research.nvidia.com/labs/gear/gr00t-2/")!)
                    Link("Human-1M demonstration explorer", destination: URL(string: "https://huggingface.co/spaces/nvidia/PhysicalAI-Human-1M-Explorer")!)
                }
            }
            .searchable(text: $query, prompt: "Search grasp, transport, G1…")
            .navigationTitle("Online Skills")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Done") { dismiss() } }
                ToolbarItem(placement: .primaryAction) {
                    Button("Refresh", systemImage: "arrow.clockwise") { Task { await library.refresh() } }.disabled(library.loading)
                }
            }
            .navigationDestination(item: $selected) { entry in OnlineSkillDetail(entry: entry) }
            .sheet(isPresented: $importURL) { OnlineSkillURLImport() }
            .task { if library.snapshot.entries.isEmpty { await library.refresh() } }
        }
        .frame(minWidth: 580, idealWidth: 720, minHeight: 520, idealHeight: 700)
    }
}

private struct OnlineSkillDetail: View {
    @Environment(AppModel.self) private var model
    let entry: OnlineSkillEntry
    @State private var text = ""
    @State private var problem: String?
    @State private var loading = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text(entry.kind.title).font(.headline)
                Text(entry.kind.requirement)
                Text("Robot World compatibility: untested. Check upstream prerequisites, embodiment and licence before adapting.")
                    .font(.callout).foregroundStyle(.secondary)
                Text("\(entry.source.title) · \(entry.path)\nRevision: \(entry.revision)").font(.caption.monospaced()).textSelection(.enabled)
                Link("Open source, demos and licence", destination: entry.sourceURL)
                if loading { ProgressView("Loading source text…") }
                if let problem {
                    Text(problem).foregroundStyle(.orange)
                    Button("Retry") { Task { await load() } }
                }
                // Verbatim text preserves code examples and relative links without
                // executing commands or treating upstream agent prompts as app rules.
                Text(verbatim: text).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }.padding(22)
        }
        .navigationTitle(entry.title)
        .task(id: entry.id) { await load() }
    }

    private func load() async {
        loading = true
        problem = nil
        defer { loading = false }
        do {
            let data = try await model.onlineSkills.content(entry)
            guard let decoded = String(data: data, encoding: .utf8) else { throw OnlineSkillError.message("The source is not UTF-8 text.") }
            text = decoded
        } catch is CancellationError { }
        catch { problem = error.localizedDescription }
    }
}

private struct OnlineSkillURLImport: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var address = ""
    @State private var candidate: OnlineSkillCandidate?
    @State private var problem: String?
    @State private var loading = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Direct JSON link") {
                    TextField("https://…/playbook.json", text: $address)
                        .autocorrectionDisabled().textFieldStyle(.roundedBorder)
                        .onChange(of: address) { candidate = nil; problem = nil }
                    Text("Public HTTPS links only. For our private repository, use Import JSON from Files. The browser does not store GitHub credentials.")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("Fetch and preview") { Task { await preview() } }.disabled(loading || address.isEmpty)
                    if loading { ProgressView() }
                    if let problem { Text(problem).foregroundStyle(.red) }
                }
                if let candidate {
                    Section("\(candidate.program.name) · \(candidate.program.seconds, specifier: "%.1f") seconds") {
                        Text("\(candidate.program.steps.count) steps. Valid movement format; task success has not been evaluated.")
                        Text(candidate.provenance).font(.caption.monospaced()).textSelection(.enabled)
                        ForEach(Array(candidate.program.steps.enumerated()), id: \.offset) { index, step in
                            Text("\(index + 1). \(step.label) · \(step.seconds, specifier: "%.2f") s\(step.delta.map { " · \($0) m" } ?? "")")
                        }
                        Button("Import into Watch a skill") {
                            model.addImportedSkill(candidate.program, provenance: candidate.provenance)
                            dismiss()
                        }.buttonStyle(.borderedProminent)
                        Text("Import does not start playback. Close Online Skills, choose a mesh world and robot, then Play explicitly.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .navigationTitle("Import Online Playbook")
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } } }
        }
        .frame(minWidth: 540, idealWidth: 660, minHeight: 460, idealHeight: 640)
    }

    private func preview() async {
        guard let url = URL(string: address.trimmingCharacters(in: .whitespacesAndNewlines)) else { problem = "Enter a direct HTTPS JSON link."; return }
        let requested = address
        loading = true
        candidate = nil
        problem = nil
        defer { loading = false }
        do {
            let result = try await model.onlineSkills.candidate(url)
            guard address == requested else { return }
            candidate = result
        } catch { if address == requested { problem = error.localizedDescription } }
    }
}
