# DRModels.jl Current Handover

## Current release state

DRModels.jl is at version 0.8.2 on `main`. The latest GitHub release is
`v0.8.2`. The generalized-prior work is integrated on current `main`; a
version 0.9.0 GitHub release is being prepared. The release candidate is based
on `be8c52338fdd9734b1547931f3fb8dc517489090`. Its release notes assemble the
merged news fragments while preserving the 0.8.2 history.

The release candidate is based on `be8c52338fdd9734b1547931f3fb8dc517489090`
and declares version 0.9.0. Its four-shard `Pkg.test()` run passed on Julia
1.12.6; all four shard logs end with the package test success message. A
test-only boundary expectation was corrected; no runtime source changed.
Candidate Documentation.jl passed. The Windows release check and final
pre-publish Rose audit remain outstanding, so no tag or GitHub Release exists.
Current evidence is recorded in
[`docs/dev-log/check-log.d/2026-12-01-github-release-prep.md`](docs/dev-log/check-log.d/2026-12-01-github-release-prep.md)
and [`docs/dev-log/after-task/2026-12-01-github-release-prep.md`](docs/dev-log/after-task/2026-12-01-github-release-prep.md).

This repository is MIT-licensed. Shinichi confirms that `src/prior_table.jl`
was written independently from the shared design and API, not translated from
the GPL-licensed R implementation. The inspected parity fixture generator
calls drmTMB through its public API and stores numeric outputs; it does not
vendor GPL source. This records the provenance statement for the current
release review; Rose must still complete the required pre-publish audit.

This work prepares a GitHub Release only. It does not submit the package to
Julia General. The original early-project roadmap is preserved at
[`HANDOVER-v0.1-roadmap-archive.md`](HANDOVER-v0.1-roadmap-archive.md) for
historical context; its version and roadmap statements are not current.
