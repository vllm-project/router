# Contributing to vLLM Router

Before implementing a contribution, complete the human
[contributor intent gate](.agents/skills/precheck-pr/SKILL.md#contributor-intent-gate).
Before opening a PR, run the [precheck-pr skill](.agents/skills/precheck-pr/SKILL.md)
with your coding agent, or follow its questions and evidence checks yourself.
Reuse explicit human answers already supplied; agents must ask for missing
answers and wait. The gate checks whether the outcome needs a PR and requires
actual failure evidence for bug fixes.

For AI-assisted code, tests, or documentation, follow the
[independent review gate](.agents/skills/precheck-pr/SKILL.md#independent-review-gate-for-ai-assisted-changes).
Before opening a PR, updating its head, or marking it ready, obtain an independent
score of at least 80/100 and resolve all blocking findings. Use Router's scoring
rubric and record the review evidence in the PR description.

See [Development](README.md#development) for development and CI guidance.
Use the existing [PR template](.github/PULL_REQUEST_TEMPLATE.md) when submitting.

Keep the change focused and report what you actually validated, including
unavailable checks. The contributor gate does not change independent-review
eligibility, maintainer review, or CI requirements.
