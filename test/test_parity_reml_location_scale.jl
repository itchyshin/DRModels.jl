using Test

@testset "gaussian_reml_location_scale R-bridge interval receipts (parity-intervals, #563)" begin
    int_path = normpath(joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "parity-intervals.tsv"))
    @test isfile(int_path)
    ilines = [l for l in readlines(int_path) if !isempty(strip(l))]
    @test length(ilines) >= 45
    iheader = split(ilines[1], '\t'; keepempty = true)
    @test length(iheader) == 17

    irows = [split(l, '\t'; keepempty = true) for l in ilines[2:end]]
    @test all(r -> length(r) == 17, irows)
    ikeys = [(r[1], r[3]) for r in irows]
    @test length(ikeys) == length(unique(ikeys))

    crows = [r for r in irows if r[1] == "gaussian_reml_location_scale"]
    @test length(crows) == 3
    @test Set(r[3] for r in crows) == Set(["wald", "profile", "bootstrap"])

    for r in crows
        @test r[14] == "0.9.0"
        @test r[15] == "99"
        @test r[16] == "20260824"
        @test occursin(r"^[0-9a-f]{64}$", r[17])
    end

    wald = only([r for r in crows if r[3] == "wald"])
    @test wald[4] == "INTERVAL_PASS"
    @test parse(Int, wald[5]) == 4
    @test parse(Float64, wald[7]) <= 1e-4
    @test occursin("1201", wald[13])
    @test occursin("wald_unavailable", wald[13])

    prof = only([r for r in crows if r[3] == "profile"])
    @test prof[4] == "INTERVAL_PASS"
    @test parse(Int, prof[5]) == 1
    @test parse(Float64, prof[7]) <= 1e-4
    @test occursin("fixef:sigma:z", prof[13])

    boot = only([r for r in crows if r[3] == "bootstrap"])
    @test boot[4] in ("INTERVAL_PASS", "INTERVAL_MISMATCH")
    @test parse(Int, boot[5]) == 1
    @test occursin("fixef:sigma:z", boot[13])
    @test occursin("bootstrap_overlap=TRUE", boot[13])
end
