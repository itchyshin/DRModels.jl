using Test, DRModels

# #1220: a separated BetaBinomial fit must not read :converged (converged rule: separation is
# :degenerate). The ordinal half (#1221) is tested in test_1221_969_boundary_messages.jl.
@testset "separation status BetaBinomial (#1220)" begin
    n = 40; x = collect(range(-2, 2, length = n))
    s = Float64.(x .> 0) .* 10; fl = 10 .- s
    form = bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1))
    # se = true returns the same status with a NaN covariance (test_1220_1221_nonfinite_hessian_fit.jl)
    f = @test_logs (:warn, r"BetaBinomial fixed-effect fit shows") match_mode = :any drm(
        form, BetaBinomial(); data = (; s, fl, x), se = false)
    @test f.geometry === :betabinomial_separation
    @test convergence_status(f) === :degenerate
    @test !is_converged(f)
    @test !check_drm(f).ok

    # control: a well-identified, overdispersed fit is not flagged
    x2 = collect(range(-1, 1, length = 60))
    pr = 1 ./ (1 .+ exp.(-(0.2 .+ 0.8 .* x2 .+ 0.9 .* sin.(7 .* (1:60)))))
    s2 = round.(Int, 20 .* pr); fl2 = 20 .- s2
    g = drm(bf(@formula(cbind(s2, fl2) ~ x2), @formula(sigma ~ 1)), BetaBinomial();
            data = (; s2, fl2, x2))
    @test g.geometry === :ok
    @test convergence_status(g) === :converged

    # zero-weight rows must not block the separation screen
    xz = vcat(x, [-1.5, 1.5]); sz = vcat(s, [5.0, 5.0]); flz = 10 .- sz
    wz = vcat(ones(n), zeros(2))
    fz = drm(bf(@formula(cbind(sz, flz) ~ xz), @formula(sigma ~ 1)), BetaBinomial();
             data = (; sz, flz, xz), weights = wz, se = false)
    @test fz.geometry === :betabinomial_separation
end
