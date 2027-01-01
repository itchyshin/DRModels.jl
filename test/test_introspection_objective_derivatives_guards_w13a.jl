module TestIntrospectionObjectiveDerivativesGuardsW13A

using DRModels, Test, Random, LinearAlgebra, Statistics

const D = DRModels
const RNG = Random.Xoshiro(0x13a02026)

@testset "Wave 13A: introspection and objective guards" begin
    @testset "Introspection metadata and scales" begin
        for p in (:sigma, :resd, :resd_mu, :resd_sigma, :recov, :sd, :sd_phylo, :temporal_decay)
            @test D._profile_target_scale(p) === :log
        end
        for p in (:temporal_phi, :temporal_pac)
            @test D._profile_target_scale(p) === :atanh
        end
        for p in (:mu, :mu1, :mu2, :shape, :unknown)
            @test D._profile_target_scale(p) === :identity
        end
        @test D._bridge_optimizer_string(:lbfgs) == "Optim.LBFGS"
        @test D._bridge_optimizer_string(:bfgs) == "Optim.BFGS"
        @test D._bridge_optimizer_string(:newton) == "Optim.Newton"
        for p in (:unrecorded, :other, :LBFGS, :none)
            @test ismissing(D._bridge_optimizer_string(p))
        end
        for obj in (nothing, 1, :mu, (; other = 1), (; forms = nothing),
                    (; forms = 1), (; forms = "mu"), (; forms = (:mu => 1,)),
                    (; forms = [1]), (; forms = [:mu]), (; forms = [(:mu, 1)]),
                    (; forms = ["mu" => 1]), (; forms = Any[:mu => 1, nothing]),
                    (; forms = Any[1 => :rhs, :sigma => :rhs]))
            @test D._structured_effects_forms(obj) === nothing
        end
        for fs in (Pair{Symbol,Any}[], [:mu => 1], Any[:mu => :rhs, :sigma => 1])
            @test D._structured_effects_forms((; forms = fs)) === fs
        end
    end

    @testset "Public point representations and numeric conversion" begin
        label = "fixef:mu:x"
        a = Dict(label => 2.0)
        @test D._objective_at_pairs(a) == [label => 2.0]
        v = [label => 1.0, label => 2.0]
        @test D._objective_at_pairs(v) === v
        nt = NamedTuple{(Symbol(label),)}((2.5,))
        @test D._objective_at_pairs(nt) == [(label, 2.5)]
        @test isempty(D._objective_at_pairs(NamedTuple()))
        @test isempty(D._objective_at_pairs(Dict{String,Float64}()))
        @test isempty(D._objective_at_pairs(Pair{String,Float64}[]))
        for bad in (nothing, missing, 0, 1.5, true, label, Symbol(label),
                    label => 1, (label => 1,), [1, 2], [label], zeros(2, 2))
            @test_throws ArgumentError D._objective_at_pairs(bad)
        end
    end

    @testset "Small Gaussian fit: public API and fitted-point parity" begin
        x = collect(range(-1.5, 1.5; length = 24))
        y = 0.7 .+ 1.2 .* x .+ 0.35 .* randn(RNG, length(x))
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
        θ = copy(fit.theta)
        V = copy(fit.vcov)
        p = length(θ)
        @test p == 3
        @test all(isfinite, θ)
        @test isfinite(fit.loglik)
        @test D.control_info(fit) === fit.control_info
        @test isempty(D.structured_effects(fit))
        @test D.structured_effects(fit) isa Vector{NamedTuple}
        @test D._block_names(fit, :unknown) == String[]
        @test D._block_names(fit, :mu) == ["(Intercept)", "x"]
        @test D._block_names(fit, :sigma) == ["(Intercept)"]
        rows = D.profile_targets(fit)
        @test rows isa Vector{NamedTuple}
        @test length(rows) == p
        @test D.profile_targets(fit; ready_only = false) == rows
        @test D.profile_targets(fit; ready_only = true) == filter(r -> r.profile_ready, rows)
        @test sort([r.index for r in rows]) == collect(1:p)
        for r in rows
            @test keys(r) == (:parm, :param, :index, :estimate, :scale, :profile_ready, :profile_note)
            @test r.estimate == θ[r.index]
            @test r.scale === D._profile_target_scale(r.param)
            @test r.profile_ready isa Bool
            @test r.profile_note isa AbstractString
        end
        # In Julia, :false and :true evaluate to Bool literals, not Symbols.
        for bad in (0, 1, 0.0, 1.0, NaN, Inf, "true", "false", Symbol("true"), Symbol("false"), missing, nothing, [true])
            @test_throws ArgumentError D.profile_targets(fit; ready_only = bad)
        end
        diagnostics = D.bridge_diagnostics(fit)
        @test keys(diagnostics) == (:route, :integrator, :optimizer, :converged, :iterations,
            :max_abs_grad, :grad_source, :vcov_complete, :vcov_posdef, :min_eigval,
            :cond, :penalized_map, :boundary)
        @test diagnostics.integrator === fit.marginal
        @test diagnostics.vcov_complete == all(isfinite, V)
        @test diagnostics.penalized_map == (fit.estim_method === :MAP)
        @test diagnostics.boundary == findall(x -> !isfinite(x) || x < 0, diag(V))
        if diagnostics.vcov_complete
            @test diagnostics.vcov_posdef == isposdef(Symmetric(V))
            @test diagnostics.min_eigval ≈ minimum(eigvals(Symmetric(V)))
        end
        labels = ["fixef:mu:(Intercept)", "fixef:mu:x", "fixef:sigma:(Intercept)"]
        for (i, label) in enumerate(labels)
            @test D._fixef_label_index(fit, label) == i
            @test D._fixef_label_index(fit, SubString(label, 1)) == i
            at = Dict(label => θ[i])
            @test D.objective_at(fit, at) ≈ -fit.loglik atol = 1e-7
            @test D.objective_at(fit; at = at) ≈ -fit.loglik atol = 1e-7
            @test D.objective_at(fit, [label => θ[i]]) ≈ -fit.loglik atol = 1e-7
            @test D.objective_at(fit, Dict(Symbol(label) => θ[i])) ≈ -fit.loglik atol = 1e-7
            nt = NamedTuple{(Symbol(label),)}((θ[i],))
            @test D.objective_at(fit, nt) ≈ -fit.loglik atol = 1e-7
            @test_throws ArgumentError D.objective_at(fit, [label => θ[i], label => θ[i] + 1])
            mixed = Pair{Any,Float64}[label => θ[i], Symbol(label) => θ[i]]
            @test_throws ArgumentError D.objective_at(fit; at = mixed)
        end
        full = Dict(labels .=> θ)
        @test D.objective_at(fit, full) ≈ -fit.loglik atol = 1e-7
        @test D.objective_at(fit, reverse(collect(full))) ≈ -fit.loglik atol = 1e-7
        @test D._objective_at_nll(fit, θ) ≈ -fit.loglik atol = 1e-7
        shifted = copy(θ)
        shifted[2] += 0.25
        shifted_at = Dict(labels[2] => shifted[2])
        @test D.objective_at(fit, shifted_at) ≈ D._objective_at_nll(fit, shifted)
        @test D.objective_at(fit, shifted_at) > -fit.loglik
        @test D.objective_at(fit, Dict(labels[2] => 0)) ≈ D.objective_at(fit, Dict(labels[2] => 0.0))
        for label in ("", "fixef", "fixef:mu", "fixef::x", "fixef:mu:", "fixef:mu:unknown",
                      "fixef:missing:x", "sd:mu:x", "FIXEF:mu:x", "fixef:mu:x:unknown")
            @test_throws ArgumentError D.objective_at(fit, Dict(label => 1.0))
        end
        for key in (1, true, missing, nothing, (:mu, :x))
            @test_throws ArgumentError D.objective_at(fit, Dict(key => 1.0))
        end
        for bad in (NaN, Inf, -Inf, missing, nothing, [1.0], 1 + 0im, "0.5", big(10)^500)
            @test_throws ArgumentError D.objective_at(fit, Dict(labels[1] => bad))
        end
        for at in (NamedTuple(), Dict{String,Float64}(), Pair{String,Float64}[], nothing, [1, 2])
            @test_throws ArgumentError D.objective_at(fit, at)
        end
        g = D.gradient(fit)
        H = D.hessian(fit)
        @test g isa Vector{Float64}
        @test H isa Matrix{Float64}
        @test length(g) == p
        @test size(H) == (p, p)
        @test all(isfinite, g)
        @test all(isfinite, H)
        @test issymmetric(H)
        @test g ≈ D._fd_gradient(t -> D._objective_at_nll(fit, t), θ) atol = 1e-5 rtol = 1e-5
        @test D.gradient(fit) ≈ g
        @test D.hessian(fit) ≈ H
        @test fit.theta == θ
        @test isequal(fit.vcov, V)

        # Temporarily corrupt only stored arrays, always restoring the original fit.
        try
            fit.vcov[1, 1] = NaN
            d = D.bridge_diagnostics(fit)
            @test !d.vcov_complete
            @test ismissing(d.vcov_posdef)
            @test ismissing(d.min_eigval)
            @test ismissing(d.cond)
            @test 1 in d.boundary
        finally
            fit.vcov .= V
        end
        for bad in (NaN, Inf, -Inf)
            try
                fit.theta[1] = bad
                targets = D.profile_targets(fit)
                row = only(filter(r -> r.index == 1, targets))
                @test !row.profile_ready
                @test !isempty(row.profile_note)
                @test all(r -> r.index != 1, D.profile_targets(fit; ready_only = true))
            finally
                fit.theta .= θ
            end
        end
        @test fit.theta == θ
        @test isequal(fit.vcov, V)
        @test D.objective_at(fit; at = full) ≈ -fit.loglik atol = 1e-7
    end
end

end # module
