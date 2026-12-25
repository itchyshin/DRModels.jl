# drm_provenance — the drmTMB build-identity list (man/drm_provenance.Rd).
# The git fields are never read from a live checkout. This install does not
# bake a configure-time record, so `source` is `"unavailable"`.

# ISO-8601 UTC from a Unix second, without a Dates dependency.
# Civil date from days (Howard Hinnant, public-domain algorithm).
function _utc_iso8601(ts::Real = time())
    isfinite(ts) || throw(DomainError(ts, "Unix timestamp must be finite"))
    z = try
        floor(Int, ts)
    catch err
        (err isa InexactError || err isa OverflowError) || rethrow()
        throw(DomainError(ts, "Unix timestamp is outside the supported integer-second range"))
    end
    days, sec = fldmod(z, 86400)
    zdays = days + 719468
    era = div(zdays >= 0 ? zdays : zdays - 146096, 146097)
    doe = zdays - era * 146097
    yoe = div(doe - div(doe, 1460) + div(doe, 36524) - div(doe, 146096), 365)
    y = yoe + era * 400
    doy = doe - (365 * yoe + div(yoe, 4) - div(yoe, 100))
    mp = div(5 * doy + 2, 153)
    d = doy - div(153 * mp + 2, 5) + 1
    m = mp + (mp < 10 ? 3 : -9)
    y += (m <= 2)
    hh, rem = fldmod(sec, 3600)
    mm, ss = fldmod(rem, 60)
    year = y < 0 ? "-" * lpad(-y, 4, "0") : lpad(y, 4, "0")
    return string(year, "-", lpad(m, 2, "0"), "-", lpad(d, 2, "0"), "T",
                  lpad(hh, 2, "0"), ":", lpad(mm, 2, "0"), ":", lpad(ss, 2, "0"), "Z")
end

"""
    drm_provenance()

Build identity of the loaded DRModels.jl, in the same fields as drmTMB's
`drm_provenance()`:

- `package_version` — the installed package version
- `git_sha` — commit baked at build time, or `nothing` (R's `NA`)
- `git_dirty` — whether that tree was dirty, or `nothing`
- `build_time` — ISO-8601 UTC bake time, or `nothing`
- `source` — `"baked"`, `"baked-without-git"`, or `"unavailable"`
- `reason` — why `source` is not `"baked"`, or `nothing`
- `queried_at` — ISO-8601 UTC time of this call

An installed package is not asked for a `.git` directory at call time. This
build does not ship a baked git record, so the git fields are `nothing` and
`source` is `"unavailable"`.

# Example
```julia
prov = drm_provenance()
prov.source            # "unavailable" on an install without a baked record
prov.package_version   # the Project.toml version
```
"""
function drm_provenance()
    return (
        package_version = string(pkgversion(@__MODULE__)),
        git_sha = nothing,
        git_dirty = nothing,
        build_time = nothing,
        source = "unavailable",
        reason = "DRModels.jl does not store a build-time git record with the installed package. package_version is the release, not a commit.",
        queried_at = _utc_iso8601(),
    )
end
