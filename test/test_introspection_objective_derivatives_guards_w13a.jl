module TestIntrospectionObjectiveDerivativesGuardsW13A

using DRModels, Test, Random, LinearAlgebra, Statistics

const D = DRModels
const RNG = Random.Xoshiro(0x13a02026)

@testset "Wave 13A: introspection, objective and derivative guards" begin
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
        for x in (0, -1, 2.5, -0.0, Float32(1.25), 3 // 2, big(42),
                  BigFloat(0.25), floatmax(Float64), nextfloat(0.0))
            y = D._objective_at_value(label, x)
            @test y isa Float64
            @test isequal(y, Float64(x))
        end
        for bad in (nothing, missing, true, false, "1", :one, [1], (1,),
                    1 + 0im, NaN, Inf, -Inf, Float32(NaN), big(10)^500,
                    -big(10)^500, BigFloat(Inf), BigFloat(NaN))
            @test_throws ArgumentError D._objective_at_value(label, bad)
        end
    end

    @testset "Derivative point, vector and Hessian contracts" begin
        for v in ([0.0], [1, 2], Float32[1, -2], [1 // 2, 3 // 4])
            @test D._check_derivative_point(v, "test") === nothing
            g = D._checked_derivative_vector(v, length(v), "test")
            @test g isa Vector{Float64}
            @test g == Float64.(v)
            @test g !== v
        end
        for v in (Float64[], [NaN], [Inf], [-Inf], [1.0, NaN], [true],
                  Any[1, nothing], Any[missing], [1 + 1im], ["1"])
            @test_throws ArgumentError D._check_derivative_point(v, "test")
        end
        for v in (nothing, missing, 1.0, (), (1.0, 2.0), Float64[],
                  [1.0], [1.0, 2.0, 3.0], ones(2, 1), ones(1, 2))
            @test_throws ArgumentError D._checked_derivative_vector(v, 2, "test")
        end
        @test_throws ArgumentError D._checked_derivative_vector(Float64[], 0, "test")
        for x in (true, false, missing, nothing, "x", 1 + 0im, [2.0])
            @test_throws ArgumentError D._derivative_float(x, "test")
            @test_throws ArgumentError D._checked_derivative_vector(Any[1, x], 2, "test")
            @test_throws ArgumentError D._checked_fit_hessian(reshape(Any[x], 1, 1), 1)
        end
        for x in (NaN, Inf, -Inf, big(10)^500, -big(10)^500)
            @test_throws DomainError D._derivative_float(x, "test")
            @test_throws DomainError D._checked_derivative_vector([x], 1, "test")
            @test_throws DomainError D._checked_fit_hessian(reshape([x], 1, 1), 1)
        end
        for H in (nothing, 1, [1, 2], zeros(0, 0), ones(1, 2), ones(2, 1),
                  ones(3, 3), ones(2, 2, 1))
            @test_throws ArgumentError D._checked_fit_hessian(H, 2)
        end
        @test_throws ArgumentError D._checked_fit_hessian(zeros(0, 0), 0)
        H = [1 2; 4 5]
        S = D._checked_fit_hessian(H, 2)
        @test S isa Matrix{Float64}
        @test S == [1.0 3.0; 3.0 5.0]
        @test issymmetric(S)
        @test H == [1 2; 4 5]
        @test D._checked_fit_hessian(Symmetric(S), 2) == S
        M = floatmax(Float64)
        @test D._sym_mid(M, M) == M
        @test D._sym_mid(-M, -M) == -M
        @test D._sym_mid(M, -M) == 0.0
        @test D._sym_mid(typemax(Int), typemax(Int)) == typemax(Int)
        @test D._sym_mid(typemin(Int), typemin(Int)) == typemin(Int)
        @test D._sym_mid(typemax(Int), typemin(Int)) == -0.5
        @test D._checked_fit_hessian(fill(M, 2, 2), 2) == fill(M, 2, 2)
        @test D._checked_fit_hessian(fill(-M, 2, 2), 2) == fill(-M, 2, 2)
        for _ in 1:12
            a, b = randn(RNG, 2)
            @test D._sym_mid(a, b) === (a + b) / 2
        end
    end

    @testset "Finite differences: accuracy, shape, aliasing and overflow" begin
        A = [4.0 -1.0 0.5; -1.0 3.0 0.25; 0.5 0.25 2.0]
        b = [0.2, -0.7, 1.3]
        f = x -> dot(x, A * x) / 2 + dot(b, x)
        gf = x -> A * x + b
        for θ in (zeros(3), ones(3), [-2.0, 0.5, 1.0], randn(RNG, 3), randn(RNG, 3))
            before = copy(θ)
            g = D._fd_gradient(f, θ)
            J = D._fd_jacobian(gf, θ)
            @test g isa Vector{Float64}
            @test J isa Matrix{Float64}
            @test g ≈ gf(θ) atol = 1e-8 rtol = 1e-8
            @test J ≈ A atol = 1e-8 rtol = 1e-8
            @test θ == before
            @test size(J) == (3, 3)
            @test length(g) == 3
        end
        @test D._fd_gradient(x -> 7, [1.0]) == [0.0]
        @test D._fd_gradient(x -> sum(abs2, x), [0.0]) == [0.0]
        @test D._fd_jacobian(identity, [0.0]) ≈ ones(1, 1)
        @test D._fd_jacobian(x -> [1, 2], [0.0, 1.0]) == zeros(2, 2)
        buffer = zeros(3)
        shared = x -> (buffer .= A * x .+ b; buffer)
        @test D._fd_jacobian(shared, [1.0, 2.0, 3.0]) ≈ A atol = 1e-8
        θ = [1.0, -2.0]
        for j in eachindex(θ)
            tp, tm, h = D._fd_points(θ, j)
            @test h > 0
            @test tp[j] > θ[j] > tm[j]
            @test tp[3 - j] == tm[3 - j] == θ[3 - j]
            @test tp !== θ && tm !== θ && tp !== tm
        end
        for bad in (Float64[], [NaN], [Inf], [-Inf], [0.0, NaN], [Inf, 0.0])
            @test_throws ArgumentError D._fd_gradient(sum, bad)
            @test_throws ArgumentError D._fd_jacobian(identity, bad)
        end
        for bad in (nothing, missing, true, "bad", [1.0], (1.0,), 1 + 2im)
            @test_throws ArgumentError D._fd_gradient(x -> bad, [0.0])
        end
        for bad in (nothing, 1.0, [1.0], [1.0, 2.0, 3.0], ones(2, 1),
                    Any[1.0, missing], Any[1.0, true])
            @test_throws ArgumentError D._fd_jacobian(x -> bad, zeros(2))
        end
        for bad in (NaN, Inf, -Inf)
            @test_throws DomainError D._fd_gradient(x -> bad, [0.0])
            @test_throws DomainError D._fd_gradient(x -> x[1] > 0 ? 1.0 : bad, [0.0])
            @test_throws DomainError D._fd_jacobian(x -> [bad], [0.0])
            @test_throws DomainError D._fd_jacobian(x -> [x[1] > 0 ? 1.0 : bad], [0.0])
        end
        M = floatmax(Float64)
        for x in (M, -M)
            @test_throws DomainError D._fd_points([x], 1)
            @test_throws DomainError D._fd_gradient(sum, [x])
            @test_throws DomainError D._fd_jacobian(identity, [x])
        end
        @test D._fd_quotient(M, -M, 2.0) == M / 2
        @test D._fd_quotient(-M, M, 2.0) == -M / 2
        @test D._fd_quotient(3.0, 1.0, 0.5) == 2.0
        @test_throws DomainError D._fd_quotient(M, -M, 0.5)
        @test_throws DomainError D._fd_gradient(x -> copysign(M, x[1]), [0.0])
        @test_throws DomainError D._fd_jacobian(x -> [copysign(M, x[1])], [0.0])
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
        for label in ("", "fixef", "fixef:mu", "fixef::x", "fixef:mu:", "fixef: :x",
                      "fixef:mu: ", "fixef:mu:unknown", "fixef:missing:x", "sd:mu:x",
                      "cor:mu:x", "FIXEF:mu:x", "fixef:mu:x:unknown", "fixef:mu:x\0")
            @test_throws ArgumentError D._fixef_label_index(fit, label)
            @test_throws ArgumentError D.objective_at(fit, Dict(label => 1.0))
        end
        for key in (1, 1.5, true, NaN, Inf, missing, nothing, (:mu, :x))
            @test_throws ArgumentError D.objective_at(fit, Dict(key => 1.0))
        end
        for bad in (NaN, Inf, -Inf, missing, nothing, true, false, [1.0], 1 + 0im,
                    "0.5", big(10)^500, -big(10)^500)
            @test_throws ArgumentError D.objective_at(fit, Dict(labels[1] => bad))
            @test_throws ArgumentError D.objective_at(fit; at = [labels[2] => bad])
        end
        for at in (NamedTuple(), Dict{String,Float64}(), Pair{String,Float64}[], nothing, [1, 2])
            @test_throws ArgumentError D.objective_at(fit, at)
            @test_throws ArgumentError D.objective_at(fit; at = at)
        end
        for bad in (Float64[], θ[1:end-1], vcat(θ, 0.0), fill(NaN, p), fill(Inf, p),
                    fill(-Inf, p), fill(true, p), fill(missing, p), fill("x", p))
            @test_throws ArgumentError D._objective_at_nll(fit, bad)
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
                @test_throws ArgumentError D.objective_at(fit, full)
                @test_throws ArgumentError D.gradient(fit)
                @test_throws ArgumentError D.hessian(fit)
                targets = D.profile_targets(fit)
                row = only(filter(r -> r.index == 1, targets))
                @test !row.profile_ready
                @test !isempty(row.profile_note)
                @test all(r -> r.index != 1, D.profile_targets(fit; ready_only = true))
            finally
                fit.theta .= θ
            end
        end
        try
            resize!(fit.theta, p - 1)
            @test_throws ArgumentError D.bridge_diagnostics(fit)
            @test_throws ArgumentError D._fixef_label_index(fit, labels[end])
            @test_throws ArgumentError D._objective_at_nll(fit, θ)
            empty!(fit.theta)
            @test_throws ArgumentError D.bridge_diagnostics(fit)
            @test_throws ArgumentError D.objective_at(fit, full)
            @test_throws ArgumentError D.gradient(fit)
            @test_throws ArgumentError D.hessian(fit)
            @test_throws ArgumentError D._objective_at_nll(fit, Float64[])
        finally
            resize!(fit.theta, p)
            fit.theta .= θ
        end
        names = D._block_names(fit, :mu)
        saved_names = copy(names)
        try
            names[2] = names[1]
            @test_throws ArgumentError D._fixef_label_index(fit, labels[1])
            names .= saved_names
            push!(names, "extra")
            @test_throws ArgumentError D._fixef_label_index(fit, labels[1])
        finally
            resize!(names, length(saved_names))
            names .= saved_names
        end
        @test fit.theta == θ
        @test isequal(fit.vcov, V)
        @test D.objective_at(fit; at = full) ≈ -fit.loglik atol = 1e-7
    end
end

end # module
