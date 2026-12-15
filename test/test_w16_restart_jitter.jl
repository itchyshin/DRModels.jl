# W16D-03-F4 (decision D2): the multi_start restart jitter is coefficient-relative
# in DRModels.jl (drmTMB's default is absolute, SD 0.5). This pins the documented
# law and shows that identical explicit restart vectors make a multi-start
# comparison independent of random draws. No behaviour change.
using DRModels, Test, Random

@testset "W16D-03-F4 restart jitter is coefficient-relative and documented" begin
    rng = Xoshiro(20261215)
    n = 120
    x = randn(rng, n)
    y = exp.(0.2 .+ 0.3 .* x .+ 0.4 .* randn(rng, n))
    data = (; y, x)
    f = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1))
    quiet(fn) = redirect_stderr(fn, devnull)

    @testset "documented law, reproduced from the recorded starts" begin
        x0 = [20.0, 0.1, -3.0]                  # one large coordinate on purpose
        ctl = DRMControl(start = x0, multi_start = 4, seed = 7, jitter = 0.5, maxit = 3)
        fit = quiet(() -> drm(f, Gamma(); data, control = ctl))
        runs = [r for r in control_info(fit).optimizer_runs if r.stage === :start]
        @test length(runs) == 4
        @test collect(runs[1].start) == x0
        zrng = Xoshiro(7)
        for k in 2:4
            z = randn(zrng, length(x0))
            @test collect(runs[k].start) ≈ x0 .+ 0.5 .* max.(abs.(x0), 1.0) .* z rtol = 1e-12
        end
        # coefficient-relative: the large coordinate moves by SD 0.5 * 20, not 0.5
        @test abs(runs[2].start[1] - 20.0) ≈ 0.5 * 20.0 * abs(randn(Xoshiro(7), 3)[1]) rtol = 1e-12
    end

    @testset "identical explicit restart vectors reproduce the multi-start choice" begin
        ctl = DRMControl(multi_start = 4, seed = 3, maxit = 2000)
        ms = quiet(() -> drm(f, Gamma(); data, control = ctl))
        info = control_info(ms)
        vecs = [collect(r.start) for r in info.optimizer_runs if r.stage === :start]
        @test length(vecs) == 4
        # fit once per explicit vector, no random draws involved
        lls = [loglik(quiet(() -> drm(f, Gamma(); data,
                                      control = DRMControl(start = v, maxit = 2000)))) for v in vecs]
        @test lls ≈ info.start_logliks atol = 1e-8
        @test maximum(lls) ≈ loglik(ms) atol = 1e-8
        # the explicit-vector fits do not depend on the jitter size or the seed
        lls2 = [loglik(quiet(() -> drm(f, Gamma(); data,
                                       control = DRMControl(start = v, maxit = 2000, seed = 99, jitter = 3.0)))) for v in vecs]
        @test lls2 == lls
    end
end
