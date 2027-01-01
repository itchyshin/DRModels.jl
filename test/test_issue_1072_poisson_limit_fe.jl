# Plain NB2 fixed effects at the Poisson limit (HSAUR3::bladdercancer).
# Refs #1072 — mu SEs must stay finite and match the Poisson twin; dispersion SE
# is not identified (Inf after vcov_guard, never NaN on the mean block).
using DRModels
using Test

function _bladdercancer_data()
    L = readlines(joinpath(@__DIR__, "fixtures", "bladdercancer_1072", "bladder.csv"))
    rows = [split(l, ",") for l in L[2:end]]
    return (;
        number = parse.(Float64, getindex.(rows, 1)),
        tumorsize = String.(getindex.(rows, 2)),
        time = parse.(Float64, getindex.(rows, 3)),
    )
end

@testset "#1072 bladdercancer: NB2 Poisson-limit mu SEs (refs #1072)" begin
    bl = _bladdercancer_data()
    forms = (@formula(number ~ 1 + tumorsize + time),)
    fit_nb = drm(bf(forms...), NegBinomial2(); data = bl)
    fit_po = drm(bf(forms...), Poisson(); data = bl)

    @test loglik(fit_nb) ≈ loglik(fit_po) atol = 1e-9
    @test coef(fit_nb, :mu) ≈ coef(fit_po, :mu) atol = 1e-9

    se_nb = stderror(fit_nb)
    se_po = stderror(fit_po)
    @test length(se_nb) == 4
    @test all(isfinite, se_nb[1:3])
    @test !any(isnan, se_nb[1:3])
    @test se_nb[1:3] ≈ se_po atol = 1e-3
    @test !isfinite(se_nb[4])   # log-dispersion at the Poisson limit
    @test !any(isnan, fit_nb.vcov[1:3, 1:3])

    # Twin contract (#1072 / drmTMB #1535 / #1554): NB2 at the Poisson limit is
    # `:boundary` (checked before the Hessian), not `:degenerate`; `is_converged` is false.
    @test convergence_status(fit_nb) === :boundary
    @test !is_converged(fit_nb)
    @test check_drm(fit_nb).convergence_status === :boundary
    info = convergence_info(fit_nb)
    @test (name = "sigma", kind = :nb2_poisson_limit) in info.boundary_params
    @test info.pd_hessian === false
    @test sigma(fit_nb) == fit_nb.scales[:sigma]
end

@testset "#1072 NB2 Poisson-limit boundary twin predicates (refs #1072, #1430)" begin
    # 1. Helper predicate: small log(sigma) with large mu (excess sigma^2 * mu >= 1e-3)
    #    is real overdispersion, NOT the Poisson limit.
    X1 = ones(20, 1)
    @test !DRModels._nb2_poisson_limit_undetermined(X1, fill(-8.5, 20), fill(21.0, 20))
    # Same log(sigma) with moderate mu (excess < 1e-3) IS at the Poisson limit.
    @test DRModels._nb2_poisson_limit_undetermined(X1, fill(-8.5, 20), fill(2.0, 20))
    # 2. sigma ~ group where one group is at the Poisson limit leaves that group's
    #    sigma column undetermined -> boundary.
    Xgrp = vcat(hcat(ones(10), zeros(10)), hcat(ones(10), ones(10)))
    eta_sig_grp = vcat(fill(-1.0, 10), fill(-12.0, 10))
    eta_mu_grp = fill(1.0, 20)
    @test DRModels._nb2_poisson_limit_undetermined(Xgrp, eta_sig_grp, eta_mu_grp)
    # 3. Continuous sigma predictor with only a few rows at the limit still determines
    #    all columns -> NOT boundary.
    Xcont = hcat(ones(20), collect(range(-1.0, 1.0; length = 20)))
    eta_sig_cont = vcat(fill(-12.0, 3), fill(-1.0, 17))
    @test !DRModels._nb2_poisson_limit_undetermined(Xcont, eta_sig_cont, eta_mu_grp)
    # 4. Rank-deficient fixed-effect design stays :degenerate even at the Poisson limit.
    bl = _bladdercancer_data()
    bl_alias = (; number = bl.number, tumorsize = bl.tumorsize, time = bl.time, time2 = 2.0 .* bl.time)
    fit_alias = drm(bf(@formula(number ~ 1 + tumorsize + time + time2)), NegBinomial2(); data = bl_alias)
    @test convergence_status(fit_alias) === :degenerate
    @test !is_converged(fit_alias)
    @test !any(p -> p.kind === :nb2_poisson_limit, convergence_info(fit_alias).boundary_params)
end
