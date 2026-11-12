# Online Skills in Robot World

Open **Watch a skill → Online Skills…** in the menu or the world's control panel.
The browser runs in the Vision Pro app and in its shared Mac preview. Simulation
continues to work offline; opening this optional browser enables public network reads.

## Browse and inspect

The first visit fetches three public listings. **Refresh** fetches them again.
Search matches every word against an entry's title, source, type and path;
source/type filters can narrow the results.

| Source | Listing | What the app supports |
|---|---|---|
| [ASPIRE](https://github.com/NVlabs/ASPIRE) | Manipulation recipes, grasp/transport strategies, navigation/search skills and real-demo task contexts in selected recipe directories | Read the recipe and open upstream demos; adaptation to our primitives is required |
| [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | Root README and integration-example READMEs | Read upstream setup, embodiment and evaluation guidance |
| [NVIDIA on Hugging Face](https://huggingface.co/nvidia) | Up to 100 recently modified `nvidia/GR00T*` model entries | Read model cards and open their source; weights are not downloaded or executed |

Each entry shows its source, path, exact revision and compatibility category.
GitHub listings resolve the current main commit before enumerating its tree;
GitHub text and Hugging Face model cards are fetched at the recorded revision.
Repository instructions and code examples are displayed verbatim as reference
text. They are never executed or treated as app instructions.

The browser also links to the [GR00T 2 release page](https://research.nvidia.com/labs/gear/gr00t-2/)
and [Human-1M demonstration explorer](https://huggingface.co/spaces/nvidia/PhysicalAI-Human-1M-Explorer).

**No upstream recipe or policy is marked as validated for G1/R1 AIR.** Reading a
strategy does not convert its perception, gripper, navigation or recovery tools
to ours. A GR00T policy needs a compatible observation/action contract, embodiment
adapter and GPU inference service. That runtime integration is outside this change.

## Import a compatible online playbook

1. Choose **Import a public JSON link…**.
2. Paste a direct HTTPS URL to a version-1 movement playbook, then **Fetch and preview**.
3. Inspect its name, steps, duration, source URL and downloaded content's SHA-256.
4. Choose **Import into Watch a skill**, then close Online Skills with **Done**.
5. Select a robot and mesh world, **Go**, then **Play** explicitly.

The same [bounded movement format](vision-pro-skill-playback.md) applies: at most
64 KB, 100 operations, 900 program ticks at 30 Hz, and a 25 cm delta per move.
Importing never starts playback. Unsupported JSON, scripts, HTML pages, model
weights and oversized downloads are rejected. An editable link's content hash
identifies the exact bytes previewed; later edits to the URL do not alter an
already imported program. Imported programs and provenance remain session-local.
Importing a local file with the same name replaces any previous online provenance.

Our Unitree repository is private. The app does not request or store GitHub/Hugging
Face tokens and does not publish private files. For a playbook in this repository,
transfer its JSON to Files and use the existing **Import JSON…** control. Online
imports require an independently available public link.

## Offline behavior and failures

The app saves the last successful listing per source in its Caches directory.
Source dates are visible under **Listing status**. A source that fails, hits an
API rate/access limit, returns no matching entries, or returns a truncated tree
keeps its previous entries and date while showing the problem. Other successful
sources can still update. The cache is optional and may be removed by the OS.

Only listing metadata is saved; reading source text requires a connection.
There is no background refresh timer. Public GitHub API limits apply; refreshing
the two repositories uses four API requests in total, plus one Hugging Face request.
Requests use an ephemeral session without cookies or a credential store. Index
and text downloads have size limits and timeouts. Fetching a public playbook also
requires HTTPS without credentials embedded in its URL.

## Focused verification

```bash
bash avp/native/checks/online_skills.sh          # deterministic parser, HTTP and cache fixtures
bash avp/native/checks/online_skills.sh --live   # also read public listings and pinned documents
```

The focused check covers path/type filtering, duplicate entries, source/type/text
search, commit-vs-tree revision pinning, partial failures and cache restoration,
HTTP failures, download limits with/without Content-Length, strict playbook
validation and preview provenance. It does not run upstream code or model inference.

The app build and headset availability remain separate from these checks. Updating
this browser does not establish real-device network, room-safety or manipulation
performance. Use the normal [native app installer](../avp/native/README.md) when
the headset is available and Robot World is closed.

Local checkpoint, 2026-11-12: deterministic fixtures and the live API check passed.
The live listing contained 18 ASPIRE recipes/context documents, 11 GR00T guides
and 24 revision-pinned model entries. Counts change as upstream repositories change.
The shared Mac interface loaded all 53 entries, narrowed a `grasp` search to two
recipes, opened the pinned ASPIRE grasp text, and rejected that Markdown document
in the JSON preview. The Mac app and visionOS app built; the visionOS app was
signed and its bundle signature verified. The headset remained unavailable, so
installation and real-headset browsing were not verified.
