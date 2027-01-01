# #2025: structured bivariate Gaussian q=2 REML fits (`phylo` and `relmat`) use
# the restricted objective for convergence qualification, stored objective value,
# gradient/Hessian stationarity, and `objective_at`.
module Test2025BivRemlConvergence

using DRModels
using Test
using LinearAlgebra

const _FIXTURE_DIR = joinpath(@__DIR__, "fixtures", "aireml_drmtmb")

function _read_table(filename::AbstractString)
    lines = filter(!isempty, readlines(joinpath(_FIXTURE_DIR, filename)))
    header = Symbol.(strip.(split(lines[1], ",")))
    rows = [split(line, ",") for line in @view lines[2:end]]
    cols = map(eachindex(header)) do j
        raw = [String(strip(r[j])) for r in rows]
        vals = all(x -> tryparse(Float64, x) !== nothing, raw) ? parse.(Float64, raw) : raw
        header[j] => vals
    end
    return (; cols...)
end

function _read_matrix(filename::AbstractString)
    lines = filter(!isempty, readlines(joinpath(_FIXTURE_DIR, filename)))
    levels = String.(strip.(split(lines[1], ",")))
    M = Matrix{Float64}(undef, length(lines) - 1, length(levels))
    for (i, line) in enumerate(@view lines[2:end])
        vals = split(line, ",")
        for j in eachindex(vals)
            M[i, j] = parse(Float64, strip(vals[j]))
        end
    end
    return levels, M
end

function _ref_loglik(ref, kind::AbstractString, seed::Int)
    idx = findfirst(i -> ref.kind[i] == kind && ref.q[i] == 2.0 &&
                         ref.seed[i] == Float64(seed) && ref.quantity[i] == "loglik",
                    eachindex(ref.kind))
    idx === nothing && error("missing reference loglik for ($kind, q=2, seed=$seed)")
    return Float64(ref.value[idx])
end

function _check_reml_converged(fit::DrmFit, ref_ll::Float64)
    @test estimation_method(fit) === :REML
    @test fit.converged
    @test is_converged(fit)
    @test converged(fit)
    @test convergence_status(fit) === :converged

    info = convergence_info(fit)
    @test info.converged === true
    @test info.convergence_status === :converged
    @test info.pd_hessian === true
    @test isfinite(info.max_gradient) && info.max_gradient <= 1e-3

    @test fit.nll isa DRModels._Q2REMLObjective
    @test loglik(fit) == reml_loglik(fit)
    @test isfinite(reml_loglik(fit))
    @test isfinite(ml_loglik(fit))
    @test abs(reml_loglik(fit) - ml_loglik(fit)) > 1e-3
    @test isapprox(reml_loglik(fit), ref_ll; atol = 1e-3)

    # The stored and fitting objectives match `-reml_loglik(fit)`, not `-ml_loglik(fit)`.
    @test isapprox(fit.nll(fit.theta), -reml_loglik(fit); rtol = 1e-10)
    @test isapprox(DRModels._fitting_objective_value(fit), -reml_loglik(fit); rtol = 1e-10)
    @test abs(DRModels._fitting_objective_value(fit) + ml_loglik(fit)) > 1e-3

    # Restricted score and restricted covariance agree on stationarity.
    g = gradient(fit)
    se = stderror(fit)
    @test all(isfinite, g)
    @test all(isfinite, se) && all(>(0), se)
    @test maximum(abs.(vcov(fit) * g) ./ se) < 1e-3

    ck = check_drm(fit)
    @test ck.convergence_status === :converged
    @test ck.converged === true
    @test ck.vcov_complete === true
    @test ck.vcov_posdef === true
    @test ck.ok === true

    # `objective_at` matches `-reml_loglik(fit)` at the estimate and returns `Inf`
    # (never throws) when extreme variance parameters make `D` singular or non-finite.
    s1 = coef(fit, :sigma1)[1]
    @test isapprox(objective_at(fit; at = Dict("fixef:sigma1:(Intercept)" => s1)),
                   -reml_loglik(fit); rtol = 1e-10)
    for far in (-400.0, 400.0)
        @test objective_at(fit; at = Dict("fixef:sigma1:(Intercept)" => far)) == Inf
        θ_far = copy(fit.theta)
        θ_far[first(last(only(filter(b -> first(b) === :sigma1, fit.blocks))))] = far
        @test fit.nll(θ_far) == Inf
    end
    val_small = objective_at(fit; at = Dict("fixef:sigma1:(Intercept)" => -40.0))
    @test !isnan(val_small) && val_small > -reml_loglik(fit)
end

@testset "#2025 structured bivariate Gaussian REML convergence (phylo and relmat)" begin
    ref = _read_table("drmtmb_reference.csv")
    tree_nwk = String(strip(read(joinpath(_FIXTURE_DIR, "tree.nwk"), String)))
    levels, K = _read_matrix("K.csv")

    phylo_form = bf(
        mu1 = @formula(y1 ~ x + phylo(1 | id)),
        mu2 = @formula(y2 ~ x + phylo(1 | id)),
    )
    relmat_form = bf(
        mu1 = @formula(y1 ~ x + relmat(1 | id)),
        mu2 = @formula(y2 ~ x + relmat(1 | id)),
    )

    @testset "phylo REML (seeds 1 and 2, :auto and :lbfgs)" begin
        for seed in (1, 2)
            dat = _read_table("phylo_q2_s$(seed).csv")
            ref_ll = _ref_loglik(ref, "phylo", seed)
            fit_auto = drm(phylo_form, Gaussian(); data = dat, tree = tree_nwk, method = :REML)
            _check_reml_converged(fit_auto, ref_ll)
            if seed == 1
                fit_lbfgs = drm(phylo_form, Gaussian(); data = dat, tree = tree_nwk,
                                method = :REML, algorithm = :lbfgs)
                _check_reml_converged(fit_lbfgs, ref_ll)
                @test isapprox(reml_loglik(fit_auto), reml_loglik(fit_lbfgs); atol = 1e-5)
            end
        end
    end

    @testset "relmat REML with supplied K (seeds 1 and 2, :auto and :lbfgs)" begin
        for seed in (1, 2)
            raw = _read_table("relmat_q2_s$(seed).csv")
            dat = merge(raw, (; id = Int.(indexin(raw.id, levels))))
            ref_ll = _ref_loglik(ref, "relmat", seed)
            fit_auto = drm(relmat_form, Gaussian(); data = dat, K = K, method = :REML)
            _check_reml_converged(fit_auto, ref_ll)
            if seed == 1
                fit_lbfgs = drm(relmat_form, Gaussian(); data = dat, K = K,
                                method = :REML, algorithm = :lbfgs)
                _check_reml_converged(fit_lbfgs, ref_ll)
                @test isapprox(reml_loglik(fit_auto), reml_loglik(fit_lbfgs); atol = 1e-5)
            end
        end
    end

    @testset "ML control remains aligned with ML loglik" begin
        dat_p = _read_table("phylo_q2_s1.csv")
        fit_p_ml = drm(phylo_form, Gaussian(); data = dat_p, tree = tree_nwk, method = :ML)
        @test estimation_method(fit_p_ml) === :ML
        @test fit_p_ml.converged && convergence_status(fit_p_ml) === :converged
        @test isapprox(fit_p_ml.nll(fit_p_ml.theta), -loglik(fit_p_ml); rtol = 1e-10)
        @test isapprox(DRModels._fitting_objective_value(fit_p_ml), -loglik(fit_p_ml); rtol = 1e-10)

        raw_r = _read_table("relmat_q2_s1.csv")
        dat_r = merge(raw_r, (; id = Int.(indexin(raw_r.id, levels))))
        fit_r_ml = drm(relmat_form, Gaussian(); data = dat_r, K = K, method = :ML)
        @test estimation_method(fit_r_ml) === :ML
        @test fit_r_ml.converged && convergence_status(fit_r_ml) === :converged
        @test isapprox(fit_r_ml.nll(fit_r_ml.theta), -loglik(fit_r_ml); rtol = 1e-10)
        @test isapprox(DRModels._fitting_objective_value(fit_r_ml), -loglik(fit_r_ml); rtol = 1e-10)
    end
end

end # module Test2025BivRemlConvergence
