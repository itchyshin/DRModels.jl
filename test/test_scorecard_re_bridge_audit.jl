using Test

@testset "2027-01-02 scorecard RE and EXISTS_ONLY bridge audit" begin
    path = joinpath(@__DIR__, "..", "docs", "dev-log", "evidence", "2027-01-02-scorecard-re-bridge-audit.tsv")
    @test isfile(path)
    lines = readlines(path)
    @test length(lines) >= 2
    expected_header = [
        "row_id", "source", "status", "r_loglik", "julia_loglik",
        "loglik_diff", "max_abs_coef_diff", "max_rel_se_diff",
        "r_converged", "julia_converged", "drmtmb_sha", "drmjl_sha",
        "drmtmb_code_hash", "note",
    ]
    @test split(lines[1], '\t') == expected_header
    rows = [split(l, '\t'; keepempty = true) for l in lines[2:end] if !isempty(strip(l))]
    @test all(r -> length(r) == length(expected_header), rows)

    ids = [r[1] for r in rows]
    @test length(ids) == length(unique(ids))

    required = Set([
        "re_gaussian_mu_sigma_re",
        "re_student_crossed",
        "gaussian_sigma_random_intercept",
        "ft_family",
        "ft_profile_curve",
        "ft_profile_targets",
        "ft_check_drm",
        "ft_convergence_info",
    ])
    @test issubset(required, Set(ids))

    valid_statuses = Set([
        "PASS", "FAIL_DIFF", "FAIL_CONVERGENCE", "INTEGRATOR_DIFF",
        "UNSUPPORTED_TMB", "UNSUPPORTED_JULIA", "ERROR",
    ])
    for r in rows
        @test r[3] in valid_statuses
        @test occursin(r"^[0-9a-f]{64}$", r[13])
        @test r[11] == "b1fdebcab"
        @test r[12] == "87cd914ce"
    end
end
