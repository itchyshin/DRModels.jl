using Test
using Random
using DRModels
using Statistics
using Tables

@testset "D18 marginal parameter summaries" begin
    @testset "Gaussian location and scale" begin
        rng = MersenneTwister(1801)
        x = collect(range(-1.5, 1.5; length = 96))
        y = 0.4 .+ 0.7 .* x .+ exp.(-0.3 .+ 0.65 .* x) .* randn(rng, length(x))
        fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1 + x)), Gaussian(); data = (; x, y))

        stored = marginal_parameters(fit)
        @test stored isa Dict{Symbol,Vector{Float64}}
        @test Set(keys(stored)) == Set((:mu, :sigma))
        @test stored[:mu] === fit.means[:mu]
        @test stored[:sigma] === fit.scales[:sigma]

        grid = (x = [-1.4, 0.3, 1.3, 0.7, -0.5, 1.5],
                site = ["z", "a", "z", "z", "a", "z"],
                n = [2, 1, 1, 2, 1, 2],
                newdata_n = ["A", "B", "C", "A", "B", "A"])
        response = predict_parameters(fit, grid; type = :response)
        link = predict_parameters(fit, grid; type = :link)

        allpars = marginal_parameters(fit, grid)
        @test allpars.dpar == Symbol[p for (p, _) in fit.blocks if haskey(response, p)]
        @test Set(allpars.dpar) == Set(keys(response))
        @test allpars.n == [6, 6]

        sigma = marginal_parameters(fit, grid; dpar = "sigma")
        @test sigma.dpar == [:sigma]
        @test sigma.component == ["distributional-scale"]
        @test sigma.type == [:response]
        @test only(sigma.estimate) ≈ sqrt(mean(abs2, response[:sigma]))
        @test only(sigma.estimate) > mean(response[:sigma])
        @test only(marginal_parameters(fit, grid; dpar = :mu).estimate) ≈ mean(response[:mu])

        on_link = marginal_parameters(fit, grid; dpar = [:sigma, :mu], type = :link)
        @test on_link.dpar == [:sigma, :mu]
        @test on_link.component == ["distributional-scale", "location"]
        @test on_link.type == [:link, :link]
        @test on_link.estimate ≈ [mean(link[:sigma]), mean(link[:mu])]

        grouped = marginal_parameters(fit, grid; dpar = (:sigma, "mu"), by = ("site", :n))
        @test keys(grouped) == (:dpar, :component, :type, :site, :newdata_n, :estimate,
                               :n, :conf_status, :interval_source)
        @test Tables.columntable(grouped) == grouped
        @test grouped.dpar == repeat([:sigma, :mu]; inner = 3)
        @test grouped.site == repeat(["z", "a", "z"]; outer = 2)
        @test grouped.newdata_n == repeat([2, 1, 1]; outer = 2)
        @test grouped.n == repeat([3, 2, 1]; outer = 2)
        rows = ([1, 4, 6], [2, 5], [3])
        @test grouped.estimate[1:3] ≈ [sqrt(mean(abs2, response[:sigma][i])) for i in rows]
        @test grouped.estimate[4:6] ≈ [mean(response[:mu][i]) for i in rows]
        @test grouped.conf_status == fill("not_requested", 6)
        @test grouped.interval_source == fill("not_available", 6)
        @test grouped.dpar isa Vector{Symbol}
        @test grouped.component isa Vector{String}
        @test grouped.type isa Vector{Symbol}
        @test grouped.estimate isa Vector{Float64}
        @test grouped.n isa Vector{Int}
        @test grouped.conf_status isa Vector{String}
        @test grouped.interval_source isa Vector{String}

        collision = marginal_parameters(fit, grid; dpar = :mu, by = [:newdata_n, :n])
        @test collision.newdata_n == [2, 1, 1]
        @test collision.newdata_newdata_n == ["A", "B", "C"]
        @test collision.n == [3, 2, 1]

        row_table = collect(Tables.rows(grid))
        @test marginal_parameters(fit, row_table; dpar = :mu, by = "site") ==
              marginal_parameters(fit, grid; dpar = :mu, by = :site)

        @test_throws ArgumentError marginal_parameters(fit, grid; type = :invalid)
        @test_throws ArgumentError marginal_parameters(fit, grid; dpar = :unknown)
        @test_throws ArgumentError marginal_parameters(fit, grid; dpar = [:mu, :unknown])
        @test_throws ArgumentError marginal_parameters(fit, grid; by = "absent")
        @test_throws ArgumentError marginal_parameters(fit, grid; by = [:site, :absent])
        @test_throws ArgumentError marginal_parameters(fit, grid; dpar = 42)
        @test_throws ArgumentError marginal_parameters(fit, grid; by = (missing,))
        @test_throws ArgumentError marginal_parameters(fit, (x = Float64[],))
    end

    @testset "Random-effect SD models are averaged on the variance scale" begin
        # drmTMB treats every sd(...) model as a standard deviation, whatever the block is
        # called internally (`:sd`, `:sd_phylo`, `sdtarget_<id>`).
        for p in (:sd, :sd_phylo, Symbol("sdtarget_00ff"))
            @test DRModels._marginal_summary_component(p) == "random-effect-sd-model"
        end

        rng = MersenneTwister(1803)
        G, m = 40, 8
        id = repeat(1:G; inner = m)
        w = repeat(collect(range(-1.0, 1.0; length = G)); inner = m)
        x = randn(rng, G * m)
        b = exp.(-0.4 .+ 0.6 .* w[1:m:end]) .* randn(rng, G)
        y = 0.2 .+ 0.5 .* x .+ b[id] .+ 0.5 .* randn(rng, G * m)
        fit = drm(bf(@formula(y ~ 1 + x + (1 | id)), @formula(sigma ~ 1),
                     @formula(sd(id) ~ w)), Gaussian(); data = (; y, x, w, id))

        grid = (x = [0.0, 0.0, 0.0], w = [-1.0, 0.0, 1.0], id = [1, 20, 40])
        sds = predict_parameters(fit, grid; type = :response)[:sd]
        out = marginal_parameters(fit, grid; dpar = :sd)
        @test out.component == ["random-effect-sd-model"]
        @test only(out.estimate) ≈ sqrt(mean(abs2, sds))
        @test only(out.estimate) > mean(sds)
    end

    @testset "Bivariate Gaussian residual correlation" begin
        rng = MersenneTwister(1802)
        x = collect(range(-1.5, 1.5; length = 132))
        rho = tanh.(0.4 .+ 0.85 .* x)
        e1, e2 = randn(rng, length(x)), randn(rng, length(x))
        y1 = 0.2 .+ 0.5 .* x .+ e1
        y2 = -0.4 .+ 0.3 .* x .+ rho .* e1 .+ sqrt.(1 .- rho .^ 2) .* e2
        fit = drm(bf(; mu1 = @formula(y1 ~ 1 + x), mu2 = @formula(y2 ~ 1 + x), sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1 + x)),
                  Gaussian(); data = (; x, y1, y2))

        grid = (x = [-0.2, 0.3, 1.2, 1.5],)
        rho_pred = predict_parameters(fit, grid; type = :response)[:rho12]
        out = marginal_parameters(fit, grid; dpar = :rho12)
        limit = 1.0 - 1e-12
        @test out.dpar == [:rho12]
        @test out.component == ["residual-correlation"]
        @test out.type == [:response]
        @test out.n == [4]
        @test only(out.estimate) ≈ tanh(mean(atanh.(clamp.(rho_pred, -limit, limit))))
        @test !isapprox(only(out.estimate), mean(rho_pred); atol = 1e-5)
    end
end
