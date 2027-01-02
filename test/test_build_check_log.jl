module _TestBuildCheckLog2038

using Test

# Guards tools/build_check_log.jl and docs/dev-log/check-log.d/ (Refs #2038):
#   1. `julia --startup-file=no tools/build_check_log.jl --check` exits 0 with no
#      malformed entries.
#   2. The default combined view exits 0 with no skipped-entry stderr warnings
#      and includes every row from every check-log.d/ entry file.
#   3. Relative `../check-log/<file>.md` links from check-log.d/ point to
#      existing non-empty files in docs/dev-log/check-log/.

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const SCRIPT = joinpath(REPO_ROOT, "tools", "build_check_log.jl")
const ENTRYDIR = joinpath(REPO_ROOT, "docs", "dev-log", "check-log.d")

function run_build_check_log(args::Vector{String}=String[])
    out = IOBuffer()
    err = IOBuffer()
    cmd = isempty(args) ?
        `$(Base.julia_cmd()) --startup-file=no $SCRIPT` :
        `$(Base.julia_cmd()) --startup-file=no $SCRIPT $args`
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
    return (
        ok = success(proc),
        stdout = String(take!(out)),
        stderr = String(take!(err)),
    )
end

function entry_files()
    files = filter(readdir(ENTRYDIR)) do f
        endswith(f, ".md") && f != "README.md"
    end
    return sort(files)
end

@testset "build_check_log.jl and check-log.d/ integrity" begin
    if !isfile(SCRIPT) || !isdir(ENTRYDIR)
        @info "tools/build_check_log.jl or docs/dev-log/check-log.d not found; skipping"
    else
        @testset "--check reports all entries well-formed" begin
            res = run_build_check_log(["--check"])
            @test res.ok
            @test isempty(strip(res.stderr))
            @test occursin("all ", res.stdout)
            @test occursin("entries well-formed", res.stdout)
        end

        @testset "combined log renders every slice with no skipped lines" begin
            res = run_build_check_log()
            @test res.ok
            @test isempty(strip(res.stderr))
            @test occursin("## Entries since 2026-06-02 (from `check-log.d/`)", res.stdout)

            rendered_lines = Set(strip.(split(res.stdout, '\n')))
            files = entry_files()
            @test !isempty(files)

            missing_entries = String[]
            for f in files
                rows = [strip(l) for l in eachline(joinpath(ENTRYDIR, f)) if !isempty(strip(l))]
                if isempty(rows) || !all(r -> r in rendered_lines, rows)
                    push!(missing_entries, f)
                end
            end
            @test isempty(missing_entries)

            # Spot-check historical slices reconciled for #2038
            for marker in (
                "**unconverged infocrit warn** (#1542/#1543)",
                "Location-only Gaussian REML comparator and boundary hardening",
                "drmTMB catch-up — Wave 1",
                "NB2 at the Poisson limit",
                "Closed-form logdet P in `coevo_marginal_cov` follow-up",
            )
                @test occursin(marker, res.stdout)
            end
        end

        @testset "archived check-log links point to non-empty records" begin
            link_re = r"\(\.\./check-log/([^)]+\.md)\)"
            broken = String[]
            link_count = 0
            for f in entry_files()
                content = read(joinpath(ENTRYDIR, f), String)
                for m in eachmatch(link_re, content)
                    link_count += 1
                    target = normpath(joinpath(ENTRYDIR, "..", "check-log", String(m.captures[1])))
                    if !isfile(target) || filesize(target) == 0
                        push!(broken, "$f -> $(m.captures[1])")
                    end
                end
            end
            @test link_count > 0
            @test isempty(broken)
        end
    end
end

end # module _TestBuildCheckLog2038
