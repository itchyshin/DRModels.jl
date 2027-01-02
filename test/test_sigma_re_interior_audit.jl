using Test

@testset "2027-01-02 interior sigma-RE follow-up audit" begin
    path = joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "2027-01-02-sigma-re-interior-audit.tsv")
    @test isfile(path)
    lines = readlines(path)
    @test length(lines) == 4
    expected_header = [
        "row_id", "comparison", "status", "r_loglik", "julia_loglik",
        "loglik_diff", "max_abs_coef_diff", "max_rel_se_diff",
        "r_converged", "julia_converged", "drmtmb_sha", "drmjl_sha",
        "drmtmb_code_hash", "note",
    ]
    @test split(lines[1], '\t') == expected_header
    rows = [split(l, '\t'; keepempty = true) for l in lines[2:end] if !isempty(strip(l))]
    @test all(r -> length(r) == length(expected_header), rows)
    by_id = Dict(r[1] => r for r in rows)
    @test length(by_id) == 3
    @test by_id["re_gaussian_mu_sigma_re_interior_laplace"][3] == "PASS"
    @test by_id["gaussian_sigma_random_intercept_interior_laplace"][3] == "PASS"
    @test by_id["gaussian_sigma_random_intercept_interior_bridge_ghq32"][3] == "INTEGRATOR_DIFF"
    @test parse(Float64, by_id["re_gaussian_mu_sigma_re_interior_laplace"][6]) < 1e-8
    @test parse(Float64, by_id["gaussian_sigma_random_intercept_interior_laplace"][6]) < 1e-8
    @test parse(Float64, by_id["gaussian_sigma_random_intercept_interior_bridge_ghq32"][6]) > 0.1
    for r in rows
        @test occursin(r"^[0-9a-f]{64}$", r[13])
        @test r[11] == "b1fdebcab"
        @test r[12] == "87cd914ce"
        @test r[9] == "true"
        @test r[10] == "true"
    end
end
