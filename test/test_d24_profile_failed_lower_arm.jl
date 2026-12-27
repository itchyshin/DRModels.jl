# test_d24_profile_failed_lower_arm.jl -- D24-F2 (main parity audit, 12 Dec 2026).
#
# A profile interval for a log SD may report the SD-scale boundary `[0, u]` when the lower
# arm reaches the log-SD floor with the profile still inside the likelihood-ratio set
# (#1117, drmTMB `allow_lower_boundary`). A FAILED lower arm is encoded with the same
# `-Inf`, and on main ffe6b6f33 `_rewrite_log_sd_boundary_ci` rewrote it too: a nuisance
# solve that failed far above the floor came back as `lower = 0.0` with
# `lower_endpoint_failed = false`, so `confint` returned an interval no evaluation
# supported. A failed evaluation AT the floor was turned into a boundary the same way.
#
# The objectives below are closed forms in `theta = (mu, log_sd)`, so each arm is known
# exactly and no fit or RNG is involved. `wall` makes the objective non-finite below it,
# which is how a failed nuisance solve reaches the endpoint search.
#
# Red on main ffe6b6f33: the two "wall" cases returned `lower = 0.0`, `scale = :sd`,
# `lower_endpoint_failed = false`.

using DRModels
using Test

@testset "D24-F2 a failed lower SD profile arm is not the boundary 0" begin
    D = DRModels
    half = 1.920729410347062          # qchisq(0.95, 1) / 2
    z = sqrt(2 * half)                 # 1.96: the crossing of a unit-curvature profile
    floor_log_sd = D._PROFILE_SD_LOG_FLOOR
    job = (param = :resd, coef = "g", k = 2)
    theta_hat = [0.0, 0.0]
    se = [1.0, 1.0]
    row_of(nll) = D._profile_row_result(job, nll, nothing, theta_hat, 0.0, half, se, :forward)

    # Unit-curvature profile in log_sd: both arms cross at -/+ 1.96.
    quad(wall) = th -> th[2] < wall ? oftype(th[1], NaN) : 0.5 * th[1]^2 + 0.5 * th[2]^2
    # Profile that never rises by `half` on the way down to the floor (0.001 at SD = 0).
    flat(wall) = th -> th[2] <= wall ? oftype(th[1], NaN) :
                       0.5 * th[1]^2 + 1e-3 * (1 - exp(th[2]))^2

    @testset "interior arms are unchanged" begin
        row, st = row_of(quad(-Inf))
        @test row.scale === :log_sd
        @test row.lower ≈ -z atol = 1e-6
        @test row.upper ≈ z atol = 1e-6
        @test !st.lower_endpoint_failed && !st.upper_endpoint_failed
    end

    @testset "failure above the floor stays a failure" begin
        # The solve fails at log_sd = -1.6 (SD 0.2), before the crossing at -1.96 and
        # sixteen log units above the floor.
        row, st = row_of(quad(-1.2))
        @test row.lower == -Inf
        @test row.lower != 0.0
        @test row.scale === :log_sd
        @test st.lower_endpoint_failed
        @test !st.lower_unbounded
        @test st.lower_nuisance_reason !== :sd_boundary
        @test row.upper ≈ z atol = 1e-6          # the good arm is still reported
        @test !st.upper_endpoint_failed
    end

    @testset "a verified floor is still the boundary [0, u] (#1117)" begin
        row, st = row_of(flat(-Inf))
        @test row.scale === :sd
        @test row.lower == 0.0
        @test row.estimate == 1.0
        @test isfinite(row.upper) && row.upper > 1.0
        @test st.lower_unbounded
        @test !st.lower_endpoint_failed
        @test st.lower_nuisance_reason === :sd_boundary
    end

    @testset "a failed evaluation at the floor is not a verified boundary" begin
        row, st = row_of(flat(floor_log_sd + 1e-9))
        @test row.lower == -Inf
        @test row.scale === :log_sd
        @test st.lower_endpoint_failed
        @test !st.lower_unbounded
    end

    @testset "the rewrite reads the arm status, not only the -Inf" begin
        ok = (evaluations = 1, gradient_evaluations = 0, bracket_expansions = 0,
              root_iterations = 0, unbounded = false, nonmonotone = false,
              endpoint_failed = false, nuisance_method = :lbfgs, nuisance_fallback = false,
              nuisance_reason = :accepted)
        failed = merge(ok, (endpoint_failed = true, nuisance_reason = :nonfinite_objective))
        boundary = merge(ok, (unbounded = true, nuisance_reason = :sd_boundary))
        @test D._rewrite_log_sd_boundary_ci(job, 0.0, -Inf, 1.0, failed, ok) === nothing
        out = D._rewrite_log_sd_boundary_ci(job, 0.0, -Inf, 1.0, boundary, ok)
        @test out !== nothing
        @test out[1].lower == 0.0 && out[1].scale === :sd
        @test !out[2].lower_endpoint_failed
        # Not a log-SD row: never rewritten.
        @test D._rewrite_log_sd_boundary_ci((param = :mu, coef = "x", k = 1), 0.0, -Inf, 1.0,
                                            boundary, ok) === nothing
    end
end
