# A non-unit-height tree makes accidental covariance rescaling visible.
# B=12 is an integration check, not interval-coverage evidence. Limits need 10 used refits; the
# two spare ones allow for a refit that fails on one processor path and not on another. With this
# seed the 13th refit does not finish within 10 minutes, so do not raise B without a check.
using DRModels, Test, Random, LinearAlgebra
import Distributions

@testset "non-Gaussian phylogenetic bootstrap bridge" begin
    rng = MersenneTwister(20_260_831)
    G, m = 4, 8
    species = repeat(["s$i" for i in 1:G], inner=m)
    idx = repeat(1:G, inner=m)
    x = collect(repeat(range(-1.0, 1.0; length=m), G))
    re_mu = 0.16 .* randn(rng, G)
    re_sigma = 0.10 .* randn(rng, G)
    eta = 0.70 .+ 0.55 .* x .+ re_mu[idx]
    psi = 1.05 .+ re_sigma[idx]
    y = [rand(rng, Distributions.Gamma(exp(psi[i]), exp(eta[i]-psi[i])))
         for i in eachindex(x)]
    data = (; y, x, species)
    newick = "((s1:0.8,s2:0.8):0.9,(s3:0.8,s4:0.8):0.9);"
    tree = augmented_phy(newick)
    formula = bf(@formula(y ~ x + (1 | tree_boot | phylo(species))),
                 @formula(sigma ~ 1 + (1 | tree_boot | phylo(species))))
    fit = drm(formula, Gamma(); data, tree)
    @test fit.nll isa DRModels.LocScaleObjective
    # This seed fit is at a variance boundary (SDs near 1e-7). Its Hessian can
    # make Wald SEs untrustworthy; this test covers the boundary status and
    # bootstrap behavior, not finite Wald SEs.
    @test DRModels.convergence_status(fit) === :boundary
    # The boundary classification must survive the inner/refinement stall stops (#967).
    @test check_drm(fit).convergence_status === :boundary
    @test !check_drm(fit).ok
    direct = bootstrap_result(fit; data, tree, B=12, rng=MersenneTwister(4001),
                              failures=:skip, check_converged=true)
    println("DIRECT_TREE_BOOTSTRAP ", (direct.attempted, direct.used, direct.failed),
            " failures=", repr(direct.failures)); flush(stdout)
    @test direct.attempted == 12
    @test direct.used >= 10
    @test direct.used + direct.failed == 12
    # The original missing-tree bug must fail, not silently switch covariance.
    @test_throws ErrorException bootstrap_result(fit; data, B=2,
        rng=MersenneTwister(4001), failures=:skip, check_converged=true)
    wrong_tree = augmented_phy(replace(newick, "s1:0.8" => "s1:0.4"))
    @test_throws ArgumentError bootstrap_result(fit; data, tree=wrong_tree, B=2,
        rng=MersenneTwister(4001), failures=:skip, check_converged=true)
    # Save exactly the same input for the actual R API integration run.
    fixture_dir = get(ENV, "DRM_TREE_BOOTSTRAP_FIXTURE_DIR", "")
    if !isempty(fixture_dir)
        mkpath(fixture_dir)
        open(joinpath(fixture_dir, "data.csv"), "w") do io
            println(io, "y,x,species")
            for i in eachindex(y)
                println(io, join((y[i], x[i], species[i]), ','))
            end
        end
        write(joinpath(fixture_dir, "tree.newick"), newick * "\n")
        # R's CSV decimal conversion can differ by one ULP from Julia's.
        # Preserve the original Float64 inputs exactly for cross-runtime checks.
        write(joinpath(fixture_dir, "y.f64le"), htol.(reinterpret(UInt64, y)))
        write(joinpath(fixture_dir, "x.f64le"), htol.(reinterpret(UInt64, x)))
    end
    row = only(filter(r -> r.param == :mu && r.coef == "x", direct.summary))
    @test all(isfinite, (row.estimate, row.lower, row.upper))
    if !isempty(fixture_dir)
        write(joinpath(fixture_dir, "reference.f64le"),
              htol.(reinterpret(UInt64, [row.estimate, row.lower, row.upper])))
        open(joinpath(fixture_dir, "reference.csv"), "w") do io
            println(io, "estimate,lower,upper,attempted,used,failed")
            println(io, join((row.estimate, row.lower, row.upper,
                             direct.attempted, direct.used, direct.failed), ','))
        end
    end
    for threaded in (false, true)
        bridged = drm_bridge_inference(;
            formula="y ~ x + (1 | tree_boot | phylo(species)); sigma ~ 1 + (1 | tree_boot | phylo(species))",
            family="gamma", data, tree=newick, method="bootstrap", B=12,
            seed=4001, threads=threaded, parm="fixef:mu:x")
        @test (bridged["attempted"], bridged["used"], bridged["failed"]) ==
              (direct.attempted, direct.used, direct.failed)
        @test bridged["threaded"] == (threaded && Threads.nthreads() > 1)
        @test bridged["status"] == DRModels._bootstrap_status(direct.used, direct.failed, false)
        for key in ("estimate", "lower", "upper")
            @test isequal(bridged[key], getproperty(row, Symbol(key)))
        end
        println("BRIDGE_TREE_BOOTSTRAP ", repr(bridged)); flush(stdout)
    end
end
