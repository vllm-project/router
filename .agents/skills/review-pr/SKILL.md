---
name: review-pr
description: Review vllm-project/router pull requests or local branches for correctness, compatibility, and validation evidence. Use for independent review or re-review and for an advisory PR score when requested.
---

# Review vLLM Router changes

Review the changed behavior and the evidence for it. Use the contributor
[precheck-pr skill](../precheck-pr/SKILL.md) for an author's pre-submit self-check.

## Pin the review inputs

- For a **GitHub PR**, record the target repository, PR number, base SHA, head SHA,
  and the merge base used for the comparison. Collect the complete changed-file
  list and diff, the PR's claims, relevant review threads, and CI for that head.
  Recheck the base and head after collection. Fetch full file versions when the
  API omits or truncates patches.
- For a **local branch or worktree**, identify the target base and record the candidate
  head. Include staged, unstaged, and in-scope untracked changes for a worktree
  review. Record any uncommitted contents so later checks use the same revision.

Use the pinned commit or recorded worktree for source and evidence. Inspect
untrusted heads through the diff, pinned source, and existing CI. Execute their
tests, hooks, or builds only in an authorized isolated environment.

## Trace the changed behavior

1. Match the stated purpose to changed code, tests, documentation, and config.
   Identify the public entrypoints and supported modes the diff can reach.
2. Use [Router review checks](references/router-checks.md) to find the relevant
   contracts and tests. Follow the value or request from entrypoint through
   policy and transport to the caller-visible result or terminal cleanup. Cover
   the applicable fallback, retry, cancellation, and compatibility paths.
   If no row applies, start with the owner of the changed state and its callers.
3. Inspect the smallest test that would fail if the claimed behavior were wrong.
   Check that it reaches the production path and that results match the reviewed
   revision and relevant feature, backend, or deployment. Record whether the
   evidence came from your run, CI, or the author. Keep unavailable checks visible.
4. Look for unnecessary state, copies, and branches within the changed path.
   Report simplifications that improve a concrete behavior or ownership boundary.

## Report findings and evidence

- Lead with introduced issues in severity order. Give the exact file and line,
  reachable trigger, impact, evidence, and smallest useful fix direction.
  When there are no findings, say so and name material validation gaps.
- Keep findings separate from readiness. Summarize matching-head checks and
  review status when available, distinguishing pending, failed, skipped, and
  unknown checks. State any merge conflict separately.
- Before delivering, recheck the remote base and head or the local snapshot.
  If it changed, review the new comparison and revalidate affected evidence,
  or report which snapshot the findings cover and what remains unreviewed.
- When the user requests a score, read the [scoring rubric](references/review-score.md)
  and give the advisory score after findings and validation. Keep the merge
  assessment independent of the score.

Default to reporting in the conversation. GitHub comments, reviews, reviewer
requests, labels, and CI actions require explicit user authorization.
