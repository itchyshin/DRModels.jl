# W16D-05-F2 (decision D3): the [-8, 3] log-SD wall applies only to the coordinates a
# route actually bounds. An ordinary Gaussian (1 | g) fit does not bound its log SD, so
# a fitted log SD above 3 is an interior estimate and must not be called :boundary.
# The separate small-SD boundary (SD below 1e-4) is unchanged.
using DRModels, Test, Random, DelimitedFiles

# A converged hand-built fit with one :resd coordinate (as in test_convergence_status.jl).
function _smallsd_fit(sd; marked = false)
    theta = [0.1, 0.2, log(sd)]
    sc = Dict{Symbol,Vector{Float64}}()
    marked && (sc[:optimizer_logsd_bound] = [-8.0])
    V = Matrix{Float64}(0.01 .* [i == j for i in 1:3, j in 1:3])
    fit = DrmFit(Poisson(), Pair{Symbol,UnitRange{Int}}[:mu => 1:2, :resd => 3:3],
                 Pair{Symbol,Vector{String}}[:mu => ["(Intercept)", "x"], :resd => ["g"]],
                 theta, V, -10.0, 10, true, Dict(:mu => fill(1.0, 10)),
                 Dict(:mu => Float64.(0:9)), sc)
    return DRModels._withnll(fit, theta2 -> 10.0 + sum(abs2, theta2 .- theta) / 2,
                             (gr, theta2) -> (gr .= theta2 .- theta))
end

@testset "W16D-05-F2 unbounded random-effect log SD is not a boundary" begin
    rng = Xoshiro(11)
    G = 60; m = 6
    g = repeat(1:G, inner = m); n = G * m
    x = randn(rng, n)

    @testset "large SD on an unbounded route: not :boundary" begin
        for sdb in (55.0, 25.0)
            b = sdb .* randn(rng, G)
            y = 1.0 .+ 0.5 .* x .+ b[g] .+ randn(rng, n)
            fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = (; y, x, g))
            θsd = fit.theta[DRModels._block_range(fit, :resd)[1]]
            @test θsd > 3.0                                    # beyond the sparse-Laplace wall
            @test !haskey(fit.scales, :optimizer_logsd_bound)  # this route records no wall
            @test isempty(DRModels._twin_active_logsd_bounds(fit).upper)
            @test convergence_status(fit) === :converged
            @test is_converged(fit)
        end
    end

    @testset "route-recorded wall still counts" begin
        b = 25.0 .* randn(rng, G)
        y = 1.0 .+ 0.5 .* x .+ b[g] .+ randn(rng, n)
        fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = (; y, x, g))
        j = DRModels._block_range(fit, :resd)[1]
        @test isempty(DRModels._twin_active_logsd_bounds(fit).upper)
        # The marker stores wall values, not coordinate indices, and is written
        # only when a sparse-Laplace route ends on a wall. Its presence means
        # this route imposed the [-8, 3] bounds, including the opposite wall.
        fit.scales[:optimizer_logsd_bound] = [fit.theta[j]]
        @test DRModels._twin_active_logsd_bounds(fit).upper == [j]
        fit.scales[:optimizer_logsd_bound] = [-8.0]
        @test DRModels._twin_active_logsd_bounds(fit).upper == [j]
        delete!(fit.scales, :optimizer_logsd_bound)
        @test isempty(DRModels._twin_active_logsd_bounds(fit).upper)
    end

    @testset "small-SD boundary stays separate" begin
        # Ordinary Gaussian (1 | g) does not record a log-SD wall. A random-
        # effect SD strictly below 1e-4 is still :boundary by the separate rule.
        b = 5e-5 .* randn(rng, G)
        y = 1.0 .+ 0.5 .* x .+ b[g] .+ randn(rng, n)
        fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = (; y, x, g))
        j = DRModels._block_range(fit, :resd)[1]
        @test fit.theta[j] < log(1e-4)
        @test !haskey(fit.scales, :optimizer_logsd_bound)
        @test DRModels._twin_re_sd_below_boundary(fit)
        @test convergence_status(fit) === :boundary
        # Same rule on constructed fits, independent of any sampled estimate.
        @test convergence_status(_smallsd_fit(5e-5)) === :boundary
        @test convergence_status(_smallsd_fit(5e-5, marked = true)) === :boundary
    end
end

@testset "W16D-05-F2 sparse-Laplace CumulativeLogit routes record their log-SD wall" begin
    # The phylo CumulativeLogit route clamps its log SD to [-8, 3] but did not
    # record the wall, and the crossed CumulativeLogit wrapper dropped the inner
    # engine's record, so D3 would have missed walls these routes do bound.
    fixdir = joinpath(@__DIR__, "parity", "fixtures", "cumlogit-mu-phylo")
    raw, header = DelimitedFiles.readdlm(joinpath(fixdir, "data.csv"), ','; header = true)
    cols = Symbol.(strip.(string.(vec(header))))
    j = Dict(c => i for (i, c) in enumerate(cols))
    species = string.(raw[:, j[:species]])
    x = Float64[parse(Float64, string(v)) for v in raw[:, j[:x]]]
    tree = read(joinpath(fixdir, "tree.newick"), String)
    ys = Float64.(rand(Xoshiro(3), 1:3, length(x)))
    fit = drm(bf(@formula(y ~ x + phylo(1 | species))), CumulativeLogit();
              data = (; species, x, y = ys), tree = tree)
    r = DRModels._block_range(fit, :resd)
    @test fit.theta[r[1]] <= -8.0 + 1e-3
    @test haskey(fit.scales, :optimizer_logsd_bound)
    @test DRModels._twin_active_logsd_bounds(fit).lower == collect(r)

    rng2 = Xoshiro(5)
    G = 15; H = 12; n = 500
    g = rand(rng2, 1:G, n); h = rand(rng2, 1:H, n); xc = randn(rng2, n)
    bg = 8.0 .* randn(rng2, G); bh = 0.3 .* randn(rng2, H)
    η = 0.8 .* xc .+ bg[g] .+ bh[h]
    yc = [u < 1 / (1 + exp(-(-0.5 - e))) ? 1.0 : (u < 1 / (1 + exp(-(0.8 - e))) ? 2.0 : 3.0)
          for (u, e) in zip(rand(rng2, n), η)]
    fc = drm(bf(@formula(y ~ x + (1 | g) + (1 | h))), CumulativeLogit(); data = (; y = yc, x = xc, g, h))
    rc = DRModels._block_range(fc, :resd)
    @test any(fc.theta[k] >= 3.0 - 1e-3 for k in rc)
    @test haskey(fc.scales, :optimizer_logsd_bound)
    @test !isempty(DRModels._twin_active_logsd_bounds(fc).upper)
end
