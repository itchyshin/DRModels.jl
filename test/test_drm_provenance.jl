# drm_provenance() field contract from drmTMB man/drm_provenance.Rd
# (package_version, git_sha, git_dirty, build_time, source, reason, queried_at).
# No drmTMB source is vendored. The git fields are not guessed.
using DRModels
using Test

# Names and the three legal `source` values, as documented for drmTMB's
# drm_provenance() return value.
const _DRM_PROVENANCE_FIELDS = (
    :package_version, :git_sha, :git_dirty, :build_time, :source, :reason, :queried_at,
)
const _DRM_PROVENANCE_SOURCES = ("baked", "baked-without-git", "unavailable")

@testset "drm_provenance matches the drmTMB field list (#1697)" begin
    prov = drm_provenance()
    @test keys(prov) == _DRM_PROVENANCE_FIELDS
    @test prov.package_version == string(pkgversion(DRModels))
    @test prov.source in _DRM_PROVENANCE_SOURCES
    # This install ships no baked git record, so the call must not invent one.
    @test prov.source == "unavailable"
    @test prov.git_sha === nothing
    @test prov.git_dirty === nothing
    @test prov.build_time === nothing
    @test prov.reason isa AbstractString && !isempty(prov.reason)
    @test occursin(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", prov.queried_at)
    @test DRModels._utc_iso8601(0) == "1970-01-01T00:00:00Z"
    @test DRModels._utc_iso8601(1735689600) == "2025-01-01T00:00:00Z"
end
