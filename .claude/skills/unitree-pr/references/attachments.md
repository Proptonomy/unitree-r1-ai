# GitHub PR screenshot attachments

This is the attachment workflow from Proptonomy's `proptonomy-pr` skill, adapted to use this repository's identity. It was verified with `gh 2.100.0` while repairing Unitree PR #3. Prefer the supported CLI over the fallback upload endpoint.

## Primary: `gh --attach`

Run `gh version` and check `gh pr edit --help` for `--attach` (available in gh 2.99+). Resolve the repository from its checkout, rather than copying Proptonomy's repository name or numeric ID:

```bash
PR_REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
PR_NUMBER=3 # Replace with the PR being updated.
PR_TMPDIR="$(mktemp -d /tmp/unitree-pr.XXXXXX)"
gh pr view "$PR_NUMBER" --repo "$PR_REPO" --json body --jq .body > "$PR_TMPDIR/body.md"
```

Preserve the existing description and validation caveats. Put inspected captures named `desktop.png` and `phone.png` in that temporary directory. Replace broken image references in `body.md` with Markdown references matching the attachment paths:

```markdown
![Desktop: object selected](./desktop.png)

![Phone: Walk to action](./phone.png)
```

Upload and update the body together:

```bash
(
  cd "$PR_TMPDIR" || exit 1
  gh pr edit "$PR_NUMBER" --repo "$PR_REPO" --body-file body.md \
    --attach './desktop.png#Desktop: object selected' \
    --attach './phone.png#Phone: Walk to action'
)
```

The CLI replaces matching local Markdown references in place with attachment URLs. An unmatched attachment is appended to the body. HTML `<img src="...">` references are not rewritten; use the returned attachment URL explicitly if HTML is needed. `gh pr create` and `gh pr comment` also support attachments; for creation outside the checkout pass explicit `--repo`, `--head`, and `--base`.

Up to 50 files can be attached per operation. A partial failure can save successful uploads before exiting nonzero: read the saved body before retrying and upload only missing images. Do not append duplicate screenshots on every retry.

## Fallback when native attachment support is unavailable

The CLI uses an undocumented endpoint that may change. Prefer upgrading an already-installed CLI to a version with `--attach` when practical. Otherwise resolve the repository ID dynamically with:

```bash
gh api "repos/$PR_REPO" --jq .id
```

POST each file's binary bytes to:

```text
https://uploads.github.com/user-attachments/assets?name=<URL-encoded-filename>&content_type=image%2Fpng&repository_id=<this-repository-id>
```

Use the current GitHub OAuth/PAT authorization in memory, `Accept: application/vnd.github+json`, and `Content-Type: application/octet-stream`. Expect HTTP 201 with a JSON `url` field. Never print credentials or put them in URLs, files, PR bodies, or command traces. Replace the old image reference with the returned URL and save the PR body.

Write access is required; read/triage access can return 404. Installation tokens are not supported by this endpoint. Images must be at most 10 MB. An uploaded asset may initially resolve only for the uploader until referenced in rendered GitHub content. Do not widen repository visibility, grant access, or create asset-hosting branches to work around upload failures.

## Verify the saved result

Read back `gh pr view "$PR_NUMBER" --repo "$PR_REPO" --json body --jq .body`. Confirm intended references became `https://github.com/user-attachments/assets/...` URLs, with no remaining local or private raw screenshot URLs and no duplicates.

Private attachments can return 404 to anonymous requests even when they render correctly for repository members. To verify image bytes without browser cookies, request the issue's rendered HTML with the authenticated API:

```bash
gh api -H 'Accept: application/vnd.github.full+json' \
  "repos/$PR_REPO/issues/$PR_NUMBER"
```

Read image `src` attributes from `body_html`, HTML-unescape them, and fetch the resulting signed image URLs without forwarding the GitHub token. Check image content and expected dimensions. Those temporary signed URLs are verification inputs only: keep stable attachment URLs in the PR and do not log signed query strings.

Then open the PR in the authenticated browser and visually inspect the rendered images. Only after both checks should the PR report that its screenshots work.
