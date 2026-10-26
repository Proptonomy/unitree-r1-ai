---
name: unitree-pr
description: Prepare or update pull requests for unitree-r1-ai with isolated changes, scoped validation, and working GitHub screenshot attachments. Use for PR creation, PR readiness, or repairing review images in this repository.
---

# Unitree PR workflow

Adapted from Proptonomy's `proptonomy-pr` skill for this Python bridge and React viewer. Read the repository's `AGENTS.md` first. Follow the user's scoped-validation rules and use truthful authorship attribution.

## Isolate the change

Inspect the branch, worktrees, dirty files, and existing PR before editing. Use a sibling worktree based on current `origin/main` when the shared checkout contains other work. Stage explicit paths; never include another session's changes.

Keep secrets, runtime configuration, dependencies, temporary captures, and review-only screenshots out of Git. Repair a merged PR's description in place; put new source or documentation changes in a new branch and PR.

## Validate at the submission checkpoint

Run the smallest meaningful existing Python tests for changed behavior. For `web/src` changes, run `npm run build` in `web/` and commit the generated viewer bundle. Viewer behavior changes also require the before/after spare-simulator parity checks specified in `AGENTS.md`: never use port 8765 or the real robot for those checks. Report pre-existing failures accurately.

For skill or documentation changes, validate frontmatter, relative links, examples, and `git diff --check`; application suites are unnecessary unless executable behavior changes. Refresh the base at the final checkpoint and reuse still-valid check results. Verify required CI against the submitted SHA.

Keep local tests, CI, merge, deployment, simulator behavior, and physical robot trials as separate claims. PR preparation itself does not authorize robot movement, mode changes, robot uploads, or live service restarts. Preserve existing authorization and stop immediately when the user says pause.

## Write for a reviewer

Open the PR body with a plain-language explanation and a concrete before/after example. Immediately explain the factual cause or missing capability. Then describe the change, relevant checks, and remaining limitations. Documentation PRs should explain the mistake the instructions prevent.

Label simulator, mock, or preview evidence honestly. Never imply simulator validation proves physical balance, clearance, or hardware performance. Preserve relevant failures when updating an existing PR body.

## Capture and attach UI evidence

For visible UI changes, capture the real viewer on an isolated simulator or a faithful rendering of the actual components. Include desktop and phone states; include before/after when changing an existing surface. Exercise the interaction being reviewed and inspect every image for readable controls and STOP visibility where relevant.

Record the actual viewport and device pixel ratio. Use a realistic laptop height including browser chrome (reference: 1366 × 768 total at DPR 2) and phone dimensions (reference: 393 × 852 at DPR 3). Do not call a tall bare viewport a laptop capture. Cover supported themes; the current viewer is dark-only.

Store temporary images outside the worktree. Keep a documentation image in Git only when repository documentation actually uses it. Read [the attachment instructions](references/attachments.md) before uploading or repairing PR images.

Review screenshots must use GitHub attachments at `https://github.com/user-attachments/assets/...`. Private-repository raw URLs, local paths, screenshot-hosting branches, and committing PNGs solely to host a PR image are not acceptable substitutes.

## Finish and verify

Self-review the final diff, commit the explicit path list, push the feature branch, and create or update its PR with the prepared body. Do not open duplicate PRs for the same branch.

Read back the saved PR body and changed-file list. Verify each attachment returns an image and inspect the rendered PR while signed in. An upload command succeeding is not proof the images render. Report the PR state, focused checks, and any remaining gates. Merge or release only within the user's authorized scope.
