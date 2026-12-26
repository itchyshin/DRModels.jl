- **`drm_provenance()` returns drmTMB's build-identity fields (#1697).**
  The list is `package_version`, `git_sha`, `git_dirty`, `build_time`,
  `source`, `reason`, and `queried_at`. This install does not bake a git
  record, so `source` is `"unavailable"` and the git fields are `nothing`
  rather than a guess from the working tree.
