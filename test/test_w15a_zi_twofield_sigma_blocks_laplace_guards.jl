module TestW15aZiTwofieldSigmaBlocksLaplaceGuards

using Test, DRModels, Random, LinearAlgebra, SparseArrays, StatsModels

const D = DRModels

@testset "W15a: zero-inflated and ordinal Laplace" begin
    @testset "Count support and structural zeros" begin
        for kind in (Val(:zip), Val(:zinb), Val(:tnb), Val(:hnb))
            for bad in (-1.0, 0.5, NaN, Inf, -Inf)
                @test_throws ArgumentError D._indep_obs_terms(kind, bad, 0.1, -0.2, 0.3)
            end
            t = D._indep_obs_terms(kind, 2.0, 0.1, -0.2, 0.3)
            @test length(t) == 4
            @test all(isfinite, t)
            @test t[4] == max(t[3], 0.0)
        end
        @test_throws ArgumentError D._indep_obs_terms(Val(:tnb), 0, 0.0, 0.0, nothing)
        for kind in (Val(:zinb), Val(:tnb), Val(:hnb))
            @test_throws ArgumentError D._indep_obs_terms(kind, 1e30, 0.0, 0.0, 0.0)
        end
        for kind in (Val(:zip), Val(:zinb), Val(:hnb))
            @test all(isfinite, D._indep_obs_terms(kind, 0, 0.2, -0.5, -0.8))
        end
        z = D._indep_obs_terms(Val(:hnb), 0, 0.2, -0.5, -0.8)
        @test z[2:4] == (0.0, 0.0, 0.0)
        @test_throws ArgumentError D._indep_obs_terms(Val(:skew), NaN, 0.0, 0.0, 0.0)
        @test all(isfinite, D._indep_obs_terms(Val(:skew), -2.0, 0.0, 0.0, 0.3))
    end

    @testset "Stable logits and AD row derivatives" begin
        for a in (-1000.0, -50.0, 0.0, 50.0, 1000.0)
            lp = D._zr_log_logistic(a)
            lq = D._zr_log1m_logistic(a)
            @test isfinite(lp) && isfinite(lq)
            @test exp(lp) + exp(lq) ≈ 1.0
            @test lp - lq ≈ a
        end
        for kind in (Val(:zip), Val(:zinb), Val(:tnb), Val(:hnb))
            row(h) = D._indep_obs_terms(kind, 2, h, -0.3, 0.4)
            h = 1e-5
            t = row(0.2)
            @test t[2] ≈ (row(0.2+h)[1] - row(0.2-h)[1]) / (2h) atol=1e-6
            @test t[3] ≈ (row(0.2+h)[2] - row(0.2-h)[2]) / (2h) atol=1e-6
        end
    end

    @testset "Latent limits, restart seeds, ordinal bounds" begin
        @test D._dense_laplace_guard(D.Poisson(), 1) === nothing
        for q in (-1, 0, D._GSL_MAX_LATENT + 1)
            @test_throws ArgumentError D._dense_laplace_guard(D.Poisson(), q)
        end
        starts = Vector{Vector{Float64}}()
        seen = Set{NTuple{2,Float64}}()
        for st in ([0.0, NaN], [Inf, 1.0], [1.0, 2.0], [1.0, 2.0])
            D._zi_re_try_start!(starts, seen, st)
        end
        @test starts == [[1.0, 2.0]]
        @test length(seen) == 1
        kind = Val(:cumlogit)
        for bad in (Float64[], [0, 2], [1, 1], [1.5, 2.0], [1.0, Inf])
            @test_throws ArgumentError D._indep_response(kind, bad)
        end
        yv = D._indep_response(kind, [1, 2, 3])
        @test yv == [(1, 3), (2, 3), (3, 3)]
        aux(y, θ) = D._indep_aux_eta(kind, y, nothing, nothing, θ, 0, 2, 0, Float64)
        lo, up = aux(yv, [0.0, 0.0])
        @test lo == [0.0, 0.0, 1.0]
        @test up == [0.0, 1.0, 0.0]
        @test_throws ArgumentError aux([(4, 3)], zeros(2))
        @test_throws ArgumentError aux([(1, 4)], zeros(2))
        @test_throws DimensionMismatch aux(yv, zeros(1))
    end
end

function field(; Q = sparse(1.0I, 2, 2), ld = 0.0, idx = [1, 2, 1, 2],
               w = ones(4), Z = ones(2, 1))
    D._TwoField(Q, ld, idx, w, Z)
end

@testset "W15a: two-field SD Laplace" begin
    @testset "Field precision, design and indices" begin
        check(f) = D._twofield_check_field(f, 4, "test")
        @test check(field()) === nothing
        @test check(field(Q=sparse([2.0 0.2; 0.2 1.0]), ld=log(1.96))) === nothing
        @test_throws ArgumentError check(field(Q=spzeros(0, 0)))
        @test_throws DimensionMismatch check(field(Q=spzeros(2, 3)))
        @test_throws ArgumentError check(field(Q=sparse([1.0 0.5; 0.0 1.0])))
        @test_throws ArgumentError check(field(Q=sparse([1.0 2.0; 2.0 1.0])))
        @test_throws ArgumentError check(field(Q=sparse([1.0 0.0; 0.0 NaN])))
        @test_throws ArgumentError check(field(ld=Inf))
        @test_throws ArgumentError check(field(idx=[0, 2, 1, 2]))
        @test_throws ArgumentError check(field(idx=[1, 3, 1, 2]))
        @test_throws DimensionMismatch check(field(w=ones(3)))
        @test_throws DimensionMismatch check(field(Z=ones(3, 1)))
        @test_throws ArgumentError check(field(Z=fill(Inf, 2, 1)))
        @test_throws ArgumentError check(field(w=[1.0, NaN, 0.0, 1.0]))
    end

    @testset "Loadings and failed objective probes" begin
        fs = [field(), field(w=[-1.0, 0.0, 1.0, 2.0])]
        θ = [0.1, -0.5, log(2.0), log(0.5)]
        loads = D._twofield_loadings(fs, θ, 1)
        @test loads[1] ≈ fill(2.0, 4)
        @test loads[2] ≈ [-0.5, 0.0, 0.5, 1.0]
        @test D._twofield_loadings(fs, vcat(θ, 0.4), 1) == loads
        @test_throws DimensionMismatch D._twofield_loadings(fs, θ[1:3], 1)
        @test_throws DimensionMismatch D._twofield_loadings(fs, θ, -1)
        P = sparse(1.0I, 4, 4)
        mode(ls, p; b0=nothing) = D._twofield_mode(Val(:gamma_fixed), nothing,
            ones(4), zeros(4), ls, fs, p; b0)
        @test_throws DimensionMismatch mode(loads, spzeros(3, 3))
        @test_throws DimensionMismatch mode(loads, P; b0=zeros(3))
        @test_throws DimensionMismatch mode([ones(3), ones(4)], P)
        @test !last(mode(loads, P; b0=fill(NaN, 4)))
        @test !last(mode([fill(Inf, 4), ones(4)], P))
        probe(t, ld) = D._twofield_laplace(Val(:gamma_fixed), ones(4), ones(4, 1),
            fs, P, ld, t, identity)
        @test probe(θ, NaN) == (1e18, nothing, false)
        @test probe(fill(Inf, 4), 0.0) == (1e18, nothing, false)
    end

    @testset "Reject invalid fits before optimization" begin
        fs = [field(), field()]
        fitcheck(fam, y; X=ones(4, 1), S=ones(4, 1), blocks=[:sd_a, :sd_b], fields=fs) =
            D._fit_twofield_sd_laplace(fam, y, X, S, fields, ["a"], ["b"],
                [["c"], ["d"]], blocks, 1e-8; se=false)
        @test_throws ArgumentError fitcheck(D.Gamma(), [0.0, 1.0, 2.0, 3.0])
        @test_throws ArgumentError fitcheck(D.Beta(), [0.1, 0.2, 0.3, 1.0])
        @test_throws ArgumentError fitcheck(D.NegBinomial2(), [0.0, 1.0, 2.5, 3.0])
        @test_throws ArgumentError fitcheck(D.Gamma(), ones(4); S=zeros(4, 1))
        @test_throws DimensionMismatch fitcheck(D.Gamma(), ones(4); X=ones(3, 1))
        @test_throws ArgumentError fitcheck(D.Gamma(), ones(4); blocks=[:sd_a, :sd_a])
        @test_throws ArgumentError fitcheck(D.Gamma(), ones(4); fields=[field()])
        data = (x=[-1.0, 0.0, 1.0], z=zeros(3), bad=[1.0, Inf, 2.0])
        @test D._twofield_numeric(data, :x, 3, "Gamma") == data.x
        for sym in (:z, :bad, :absent)
            @test_throws ArgumentError D._twofield_numeric(data, sym, 3, "Gamma")
        end
    end
end

@testset "W15a: sigma random-effect blocks" begin
    @testset "Response contracts" begin
        for y in (0.0, -1.0, Inf, NaN)
            @test_throws ArgumentError D._gsl_kernel(D.LogNormal(), y, 0.0, 0.0)
        end
        @test all(isfinite, D._gsl_kernel(D.LogNormal(), 2.0, 0.1, -0.2))
        for y in ((0, 0), (-1, 2), (3, 2), (0.5, 2), (1, Inf), (NaN, 2), (1,))
            @test_throws ArgumentError D._gsl_kernel(D.BetaBinomial(), y, 0.0, -0.2)
        end
        for y in ((0, 3), (3, 3), (1.0, 3.0))
            @test all(isfinite, D._gsl_kernel(D.BetaBinomial(), y, 0.0, -0.2))
        end
    end

    @testset "Block construction and dense joint" begin
        data = (y=[1.0, 2.0, 3.0, 4.0], g=[1, 2, 1, 2], x=[-1.0, 0.0, 1.0, 2.0])
        rl = StatsModels.ConstantTerm(1)
        b = D._gsl_block(rl, :g, data, 4, 2)
        @test b.kind === :ind && b.G == 2 && b.x == ones(4)
        @test_throws ArgumentError D._gsl_block(rl, :g, data, 4, 3)
        @test_throws ArgumentError D._gsl_block(rl, :missing_group, data, 4, 1)
        @test_throws DimensionMismatch D._gsl_block(rl, :g, data, 3, 2)
        @test_throws ArgumentError D._gsl_block(rl, :g, data, 0, 2)
        rng = Random.Xoshiro(151503)
        IDX = [1 3; 2 4; 1 3; 2 4]
        LD = 0.2 .* randn(rng, 4, 2)
        v = 0.1 .* randn(rng, 4)
        joint(u; idx=IDX, ld=LD, tg=[1, 2], m=4, deriv=true) =
            D._gsl_blocks_joint(D.Gaussian(), data.y, zeros(4), zeros(4), idx, ld, tg, u, m; deriv)
        f, g, H = joint(v)
        @test isfinite(f) && all(isfinite, g) && all(isfinite, H)
        @test H ≈ H'
        @test joint(v; deriv=false) == (f, nothing, nothing)
        for j in eachindex(v)
            e = zeros(4); e[j] = 1e-5
            fp, gp, _ = joint(v + e)
            fm, gm, _ = joint(v - e)
            @test g[j] ≈ (fp - fm) / 2e-5 atol=1e-6
            @test H[:, j] ≈ (gp - gm) / 2e-5 atol=1e-6
        end
        @test_throws ArgumentError joint(v; idx=zeros(Int, 4, 2))
        @test_throws ArgumentError joint(v; idx=fill(5, 4, 2))
        @test_throws ArgumentError joint(v; tg=[1, 3])
        @test_throws DimensionMismatch joint(v; ld=ones(4, 1))
        @test_throws DimensionMismatch joint(v; tg=[1])
        @test_throws DimensionMismatch joint(v; m=5)
        @test_throws DimensionMismatch joint(v; idx=IDX[1:3, :])
        start = (βμ=[0.0], βσ=[0.0], sd_mean=-0.5, sd_sigma=-1.0,
                 obs=data.y, extra_scales=nothing)
        badfit(bs; st=start) = D._fit_sigma_blocks_laplace(D.Gaussian(), data.y,
            ones(4, 1), ones(4, 1), bs, ["a"], ["b"], 1e-8, st; se=false)
        @test_throws ArgumentError badfit([])
        @test_throws ArgumentError badfit([merge(b, (kind=:unknown,))])
        @test_throws ArgumentError badfit([merge(b, (target=0,))])
        @test_throws ArgumentError badfit([merge(b, (G=0,))])
        @test_throws ArgumentError badfit([merge(b, (gidx=[1, 2, 0, 2],))])
        @test_throws DimensionMismatch badfit([merge(b, (x=ones(3),))])
        @test_throws ArgumentError badfit([merge(b, (x=fill(NaN, 4),))])
        @test_throws ArgumentError badfit([b]; st=merge(start, (sd_sigma=Inf,)))
    end
end

end # module
