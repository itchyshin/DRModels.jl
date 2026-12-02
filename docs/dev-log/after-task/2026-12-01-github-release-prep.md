# After task: DRModels.jl GitHub release preparation v0.9.0

## 1. Goal

Prepare the merged generalized-prior work for a GitHub Release of DRModels.jl v0.9.0. Do not submit to Julia General.

## 2. Implemented

`Project.toml` declares 0.9.0. `NEWS.md` contains a new 0.9.0 section assembled from 16 merged news fragments and retains the v0.8.2 section. The consumed fragments were removed. `HANDOVER.md` now gives current release status and moves the historical v0.1 roadmap to `HANDOVER-v0.1-roadmap-archive.md`.

One test-only expectation was corrected in `test/test_bridge_bootstrap_tree.jl`: a fit explicitly classified as a variance-boundary fit is not required to have finite Wald standard errors. Boundary classification, diagnostics, and bootstrap assertions remain. No runtime source changed.

Shinichi confirms that `src/prior_table.jl` was independently written from the shared design and API, rather than translated from the GPL-licensed R implementation. The parity fixture generator calls drmTMB through its public API and stores numeric outputs; no GPL source was identified in the candidate. Rose's component audit cleared the licensing and documentation checks; the exact-head evidence refresh and Windows check remain open.

## 3a. Decisions and Rejected Alternatives

Prepare a GitHub Release only; do not submit to Julia General. Retain version 0.9.0, already selected in `Project.toml` and `NEWS.md`. Keep estimator and prior implementation unchanged. Keep the test-only boundary expectation correction because the fixture is explicitly classified as boundary and its Wald Hessian does not support a finite-SE assertion.

## 4. Files Touched

- `Project.toml`, `NEWS.md`, and the 16 consumed files under `news/`.
- `HANDOVER.md` and `HANDOVER-v0.1-roadmap-archive.md`.
- `test/test_bridge_bootstrap_tree.jl`.
- `docs/dev-log/check-log.d/2026-12-01-github-release-prep.md`.
- This report.

The frozen `docs/dev-log/check-log.md` is unchanged.

## 5. Checks Run

- News assembly on Julia 1.12.6: PASS, 16 fragments.
- Version/release-heading consistency, placeholder scan, and `git diff --check`: PASS.
- Current-main Documenter on `be8c52338fdd9734b1547931f3fb8dc517489090`: PASS.
- Candidate Documenter build on the release worktree with Julia 1.12.6: PASS.
- Candidate focused boundary-bootstrap test: PASS, 20/20.
- Candidate full `Pkg.test()` on Julia 1.12.6: PASS, four of four shards exited 0; each shard log ends with `Testing DRModels tests passed`.
- Windows release check: NOT RUN; requires a release-prep PR.
- Rose component audit: PASS for metadata/docs consistency, the boundary-test rationale, and the GPL-to-MIT provenance boundary. Final release verdict remains pending the Windows check and refreshed exact-head artifact binding.

The full-suite run is bound to tree `ce31c3087b3ac760d164a8ce8bb1ba4665ffb24b`, archive SHA-256 `b1ca297bd26154da482948c2f8999d3459e7854c6bfdcb405e222510333ca2d7`. It records Julia 1.12.6, four shards, one thread per shard, and controller exit 0; its metadata has an empty `start_utc` field. Rose compared that archive with current release-prep HEAD `3ccef35e6d6585ab45c739cf60a8551cdd4fa948` (tree `94d5d8c7265c97ef0a152ff0aa96955c249514ee`). Differences are limited to handover and development-log files; `Project.toml`, `NEWS.md`, executable source, and the corrected test file are byte-identical. Individual shard exits and log endings support the test result. An exact-HEAD source archive and SHA-256 sidecar will be created after this evidence update is committed.

## 6. Tests of the Tests

The focused test first reproduced the removed finite-Wald-SE assertion failure on a fit classified as boundary. After correcting that expectation, the focused test passed 20/20, retaining boundary, diagnostic, and bootstrap checks. All four full-suite shards then passed on the exact candidate archive.

## 7a. Issue Ledger

- Release notes and version identity: COMPLETE for candidate v0.9.0.
- Candidate Documenter and Julia 1.12.6 package tests: PASS.
- Windows release CI: OPEN; create the release-prep PR to obtain the platform check.
- GPL-to-MIT provenance: user confirms the Julia prior-table implementation was independently written from shared design/API; final Rose audit still required.
- Tag and GitHub Release: NOT CREATED.
- Julia General submission: OUT OF SCOPE.

## 8. Consistency Audit

`Project.toml` and the `NEWS.md` heading both state 0.9.0. The v0.8.2 notes remain. No estimator, prior, or likelihood implementation changed. One test expectation changed to reflect the fixture's explicit boundary status. The 16 consumed news fragments are represented in the assembled release notes.

## 9. What Did Not Go Smoothly

The release candidate initially appended to the frozen check log. That append was removed and the evidence is now in a per-slice file under `docs/dev-log/check-log.d/`, as required. The initial after-task report described the full test as still running; it has been replaced with the terminal shard receipts and outcome.

## 10. Known Residuals

The run metadata has an empty `start_utc` value, although the run's exact source archive, Julia version, shard receipts, controller exit, and log endings are recorded. Windows release CI and Rose's pre-publish audit remain open. No tag or GitHub Release has been made.

## 11. Team Learning

Record release evidence in per-slice logs from the start. Treat candidate test completion, platform CI, provenance review, and release authorization as separate gates.

### Design and documentation updates

Release notes and current handover are updated. No API, likelihood, formula, or prior design documentation changed.

### GitHub issue maintenance

No issue was opened, closed, or edited.

## 12. Cross-Product Coverage

This work covers DRModels.jl v0.9.0 release notes, version metadata, handover, a boundary-test expectation, and release-preparation records. It does NOT cover changes to runtime model behavior or Julia General readiness. Windows release CI and the final Rose audit are still required before a GitHub tag/release.

Memory receipt: canonical operating contract, efficiency protocol, repository instructions, and after-task protocol were read. Shinichi supplied the prior-table provenance statement during this task. Golden Set: not run; the boundary expectation correction has not been reconciled against an indexed Golden Set.

### Rose verdict

PASS for metadata, documentation consistency, the justified test-only boundary assertion, and licensing provenance. Overall release remains blocked pending the Windows release check and an exact-HEAD archive/receipt sidecar; the full-suite run's blank `start_utc` is retained as a metadata caveat.
