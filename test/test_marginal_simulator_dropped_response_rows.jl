# A non-Gaussian fit with `(1 | g)` that dropped rows with a missing response: the marginal simulator
# used to refuse them (`length(eta_fixed) == fit.nobs`), so `bootstrap_result` fell back to draws with
# the random effects at zero and the group-SD interval collapsed. It must give the draws and the
# bootstrap that a fit on the hand-dropped rows gives, from the same random stream.
using DRModels
using Test, Random, Logging

@testset "marginal simulator on a fit that dropped missing-response rows" begin
    g = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6]
    x = [-0.81, 0.43, 1.02, -1.63, -0.61, -0.25, 2.29, -0.02, -2.75, 1.68, -0.02, -0.17, 0.68, -0.31, 1.17,
         -0.63, 0.66, 1.05, 0.38, -0.48, 0.3, 0.77, 0.25, 0.11, -0.29, 0.98, -1.7, -0.63, -1.09, -0.37]
    yp = [2, 3, 8, 0, 4, 0, 2, 0, 0, 2, 0, 0, 0, 0, 1, 1, 2, 2, 1, 0, 10, 14, 10, 12, 6, 1, 0, 0, 0, 1]
    yl = [2.368, 3.661, 3.38, 1.877, 3.445, 0.46, 1.004, 0.599, 0.145, 1.049, 0.626, 0.671, 0.559, 0.499, 0.623,
          1.155, 1.516, 1.414, 1.75, 1.015, 6.489, 9.459, 6.893, 10.843, 9.875, 0.366, 0.106, 0.272, 0.349, 0.255]
    h = repeat([1, 2, 3, 4, 5], 6)               # a second, crossed grouping factor
    dropped = [3, 13, 22]                      # one row in each of groups 1, 3 and 5
    keep = trues(30); keep[dropped] .= false
    quiet(f) = with_logger(f, NullLogger())

    function pair(y, fam, form)
        ym = Vector{Union{Missing,Float64}}(y); ym[dropped] .= missing
        dm = (; y = ym, x, g, h)
        dh = (; y = Float64.(y[keep]), x = x[keep], g = g[keep], h = h[keep])
        fm = quiet(() -> drm(form, fam; data = dm))
        fh = drm(form, fam; data = dh)
        return (fm, dm), (fh, dh)
    end

    cases = (
        ("Poisson", Float64.(yp), Poisson(), bf(@formula(y ~ x + (1 | g)))),
        ("LogNormal", yl, LogNormal(), bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))),
        ("Poisson, two bars", Float64.(yp), Poisson(), bf(@formula(y ~ x + (1 | g) + (1 | h)))),
    )
    for (label, y, fam, form) in cases
        @testset "$label" begin
            (fm, dm), (fh, dh) = pair(y, fam, form)
            @test nobs(fm) == 27
            sm = quiet(() -> DRModels._marginal_simulator(fm, dm))
            sh = DRModels._marginal_simulator(fh, dh)
            @test sm !== nothing
            sm === nothing && continue
            dm_draw = sm(MersenneTwister(5))
            @test length(dm_draw) == 30 && all(isnan, dm_draw[dropped])
            @test isapprox(dm_draw[keep], sh(MersenneTwister(5)); rtol = 1e-8)   # same stream; the two fits agree to rounding
            # The draw carries fresh random effects: group means differ from the conditional draw.
            @test dm_draw[keep] != DRModels._simulate_once(fh, MersenneTwister(5))

            rm = quiet(() -> bootstrap_result(fm; data = dm, B = 4, rng = MersenneTwister(9)))
            rh = bootstrap_result(fh; data = dh, B = 4, rng = MersenneTwister(9))
            @test rm.used == rh.used
            for (a, b) in zip(rm.summary, rh.summary)
                for k in propertynames(a)
                    va, vb = getproperty(a, k), getproperty(b, k)
                    va isa Real && vb isa Real || continue
                    @test (isnan(va) && isnan(vb)) || isapprox(va, vb; rtol = 1e-4, atol = 1e-6)
                end
            end
        end
    end
end
