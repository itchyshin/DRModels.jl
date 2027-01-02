using Test

@testset "parity-intervals.tsv: relmat non-Gaussian cells" begin
    path = joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "parity-intervals.tsv")
    lines = readlines(path)
    @test length(lines) >= 2
    header = split(lines[1], '\t')
    @test length(header) == 17
    @test header[1] == "cell_id"
    @test header[3] == "method"
    @test header[4] == "status"
    @test header[17] == "drmtmb_code_hash"

    rows = [split(l, '\t'; keepempty = true) for l in lines[2:end] if !isempty(strip(l))]
    @test all(r -> length(r) == 17, rows)

    keys = [(r[1], r[3]) for r in rows]
    @test length(keys) == length(unique(keys))

    valid_statuses = Set([
        "INTERVAL_PASS", "INTERVAL_MISMATCH", "PARAM_COVERAGE_DIFF",
        "INTERVAL_INDETERMINATE", "UNSUPPORTED_BOTH", "UNSUPPORTED_TMB",
        "UNSUPPORTED_JULIA", "FIT_FAILED",
    ])

    for cid in ("relmat_poisson_mean", "relmat_nbinom2_mean", "relmat_gamma_mean")
        cell_rows = [r for r in rows if r[1] == cid]
        @test Set(r[3] for r in cell_rows) == Set(["wald", "profile", "bootstrap"])
        @test length(cell_rows) == 3
        for r in cell_rows
            @test r[4] in valid_statuses
            @test occursin(r"^[0-9a-f]{64}$", r[17])
            @test r[15] == "99"
            @test r[16] == "20260824"
        end
        prof = only([r for r in cell_rows if r[3] == "profile"])
        @test prof[4] == "INTERVAL_PASS"
        @test parse(Float64, prof[7]) <= 1e-4
        wald = only([r for r in cell_rows if r[3] == "wald"])
        @test wald[4] in ("INTERVAL_PASS", "PARAM_COVERAGE_DIFF")
        @test parse(Float64, wald[7]) <= 1e-4
        boot = only([r for r in cell_rows if r[3] == "bootstrap"])
        @test boot[4] in ("INTERVAL_PASS", "INTERVAL_MISMATCH")
        @test occursin("bootstrap_overlap=TRUE", boot[13])
    end
end
