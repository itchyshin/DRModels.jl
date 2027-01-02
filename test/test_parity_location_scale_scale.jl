using Test

@testset "location_scale_scale R-bridge receipts (parity-classc + parity-intervals, #563)" begin
    classc_path = normpath(joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "parity-classc.tsv"))
    @test isfile(classc_path)
    clines = filter(!isempty, readlines(classc_path))
    @test length(clines) >= 19
    cheader = split(clines[1], '\t'; keepempty = true)
    @test length(cheader) == 15

    by_cell = Dict{String, Dict{String, String}}()
    for ln in clines[2:end]
        cols = split(ln, '\t'; keepempty = true)
        @test length(cols) == 15
        rec = Dict(cheader[i] => cols[i] for i in 1:15)
        @test !haskey(by_cell, rec["cell_id"])
        by_cell[rec["cell_id"]] = rec
    end

    for cid in ("gaussian_lss_group_bridge", "gaussian_lss_phylo_bridge")
        @test haskey(by_cell, cid)
        rec = by_cell[cid]
        @test rec["capability_id"] == "location_scale_scale"
        @test rec["status"] == "PARITY_PASS"
        @test parse(Float64, rec["max_abs_coef_diff"]) < 1e-4
        @test parse(Float64, rec["loglik_diff"]) < 1e-4
        @test parse(Float64, rec["max_rel_se_diff"]) < 1e-3
        @test occursin("SE_PASS", rec["note"])
        @test occursin("converged=TRUE/TRUE", rec["note"])
        @test occursin(r"^[0-9a-f]{64}$", rec["drmtmb_code_hash"])
    end

    int_path = normpath(joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "parity-intervals.tsv"))
    @test isfile(int_path)
    ilines = [l for l in readlines(int_path) if !isempty(strip(l))]
    @test length(ilines) >= 48
    iheader = split(ilines[1], '\t'; keepempty = true)
    @test length(iheader) == 17

    irows = [split(l, '\t'; keepempty = true) for l in ilines[2:end]]
    @test all(r -> length(r) == 17, irows)
    ikeys = [(r[1], r[3]) for r in irows]
    @test length(ikeys) == length(unique(ikeys))

    for cid in ("gaussian_lss_group", "gaussian_lss_phylo")
        crows = [r for r in irows if r[1] == cid]
        @test Set(r[3] for r in crows) == Set(["wald", "profile", "bootstrap"])
        @test length(crows) == 3
        for r in crows
            @test occursin(r"^[0-9a-f]{64}$", r[17])
            @test r[15] == "99"
            @test r[16] == "20260824"
        end
        prof = only([r for r in crows if r[3] == "profile"])
        @test prof[4] == "INTERVAL_PASS"
        @test parse(Float64, prof[7]) <= 1e-4
        boot = only([r for r in crows if r[3] == "bootstrap"])
        @test boot[4] in ("INTERVAL_PASS", "INTERVAL_MISMATCH")
        @test occursin("bootstrap_overlap=TRUE", boot[13])
    end
end
