using Test

@testset "check_capability_citations clause-local include resolution" begin
    repo_root = normpath(joinpath(@__DIR__, ".."))
    checker = joinpath(repo_root, "tools", "check_capability_citations.py")
    @test isfile(checker)

    python_exe = Sys.which("python3")
    @test python_exe !== nothing

    function run_checker(workdir::AbstractString)
        out = IOBuffer()
        err = IOBuffer()
        cmd = Cmd(Cmd([python_exe, checker]); dir = workdir)
        ok = success(pipeline(cmd; stdout = out, stderr = err))
        return ok, String(take!(out)) * String(take!(err))
    end

    mktempdir() do tmp
        mkpath(joinpath(tmp, "src"))
        mkpath(joinpath(tmp, "test"))
        mkpath(joinpath(tmp, "docs", "design"))

        write(
            joinpath(tmp, "src", "DRModels.jl"),
            join([
                "module DRModels",
                "include(\"fit_q4_sparse_tmb.jl\")",
                "include(\"chibar.jl\")",
                "include(\"missing_data.jl\")",
                "export chibar_pvalue, lrt_boundary",
                "end",
            ], "\n") * "\n",
        )
        write(joinpath(tmp, "src", "sparse_aug_plsm.jl"), "leaf_nll(x) = x\n")
        write(joinpath(tmp, "test", "runtests.jl"), "# empty\n")

        # Stale clause-local include lines inside a multi-file paragraph (<400 chars)
        write(
            joinpath(tmp, "docs", "design", "capability-status.md"),
            join([
                "`src/chibar.jl` is included (`src/DRModels.jl:2`), exports `chibar_pvalue` (`src/DRModels.jl:5`).",
                "First, `src/missing_data.jl` is included at `src/DRModels.jl:2` (`mixed_family.jl` above),",
                "and `src/sparse_aug_plsm.jl:1` is wired via `src/fit_q4_sparse_tmb.jl` at `src/DRModels.jl:4`.",
            ], "\n") * "\n",
        )

        ok_stale, msg_stale = run_checker(tmp)
        @test !ok_stale
        @test occursin("include(\"chibar.jl\")` is at src/DRModels.jl:3, not 2", msg_stale)
        @test occursin("include(\"missing_data.jl\")` is at src/DRModels.jl:4, not 2", msg_stale)
        @test occursin("include(\"fit_q4_sparse_tmb.jl\")` is at src/DRModels.jl:2, not 4", msg_stale)

        # Corrected include lines pass without false-positiving on the export citation (:5)
        write(
            joinpath(tmp, "docs", "design", "capability-status.md"),
            join([
                "`src/chibar.jl` is included (`src/DRModels.jl:3`), exports `chibar_pvalue` (`src/DRModels.jl:5`).",
                "First, `src/missing_data.jl` is included at `src/DRModels.jl:4` (`mixed_family.jl` above),",
                "and `src/sparse_aug_plsm.jl:1` is wired via `src/fit_q4_sparse_tmb.jl` at `src/DRModels.jl:2`.",
            ], "\n") * "\n",
        )

        ok_clean, msg_clean = run_checker(tmp)
        @test ok_clean
        @test occursin("OK -- 3 citation(s) verified", msg_clean)
    end

    ok_repo, msg_repo = run_checker(repo_root)
    @test ok_repo
end
