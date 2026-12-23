# After task: `drm_provenance()` (#1697)

Shannon coordinating. Hopper (R surface) and Rose (claim check). No subagents.

## What changed

Exported `drm_provenance()` with the seven fields documented for drmTMB
(`man/drm_provenance.Rd`): `package_version`, `git_sha`, `git_dirty`,
`build_time`, `source`, `reason`, `queried_at`. Scorecard row
`ft_drm_provenance` (PR #1689). No bake file is shipped, so `source` is
`"unavailable"` and the git fields are `nothing`. The function does not read
`.git`.

## Rose audit

- **Claim.** The Julia name and fields match drmTMB's documented return.
- **Evidence.** `test/test_drm_provenance.jl` pins those seven names and the
  three documented `source` strings, and pins this install to `unavailable`
  with empty git fields. The man page was read; no drmTMB source was copied
  into the repository.
- **Scope.** This does not identify a drmTMB build. `package_version` is
  DRModels.jl's own version. A later bake step can set `source` to `"baked"`
  without changing the field list.
- **Verdict.** The surface gap is closed for the documented list. It is not a
  numeric equality with a drmTMB install's SHA.
