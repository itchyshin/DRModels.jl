# Refs #2138: `animal(..., pedigree = ped)` additive relationship construction and
# univariate Gaussian ML, REML, and slope parity against drmTMB 0.9.0
# (Totoro R 4.6.1, OPENBLAS_NUM_THREADS=1).
using DRModels
using LinearAlgebra
using Test

@testset "animal() with pedigree = ... against drmTMB 0.9.0 (#2138)" begin
    # 12-individual pedigree with founders (missing, "", "0"), inbreeding,
    # offspring listed before parents, and an unmeasured founder ("a1").
    ped = (
        id   = ["a12", "a11", "a10", "a9", "a8", "a7", "a6", "a5", "a4", "a3", "a2", "a1"],
        dam  = Union{Missing,String}["a9", "a8", "a7", "a5", "a5", "a4", "a3", "a2", "a2", "a1", "", missing],
        sire = Union{Missing,String}["a10", "a10", "a6", "a6", "a3", "a6", "a2", "a1", "a3", "0", "0", missing],
    )
    ped_ord = (
        id = reverse(ped.id),
        dam = reverse(ped.dam),
        sire = reverse(ped.sire),
    )

    # 11 measured individuals (a2..a12, omitting unmeasured founder a1), 4 obs each = 44 rows
    ids_obs = repeat(["a$i" for i in 2:12]; inner = 4)
    k = collect(1:length(ids_obs))
    x = sin.(k .* 0.73)
    u_idx = [parse(Int, s[2:end]) for s in ids_obs]
    y = @. 0.5 + 0.8 * x + 0.9 * cos(u_idx * 1.1) + exp(-0.4 + 0.25 * x) * sin(k * 1.91)
    dat = (; id = ids_obs, x, y)

    @testset "Gaussian ML with varying sigma matches drmTMB 0.9.0 and is row-order invariant" begin
        f_ml = drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ x)),
                   Gaussian(); data = dat, pedigree = ped)
        @test is_converged(f_ml)
        @test isapprox(loglik(f_ml), -49.837762977722; atol = 1e-6)
        @test isapprox(coef(f_ml, :mu), [0.144072500624, 0.814362287380]; atol = 1e-5)
        @test isapprox(coef(f_ml, :sigma), [-0.600776224896, 0.254882210962]; atol = 1e-5)
        @test isapprox(re_sd(f_ml)[:id], 1.188195; atol = 1e-4)

        # Row-order invariance (topologically ordered pedigree gives identical fit)
        f_ml_ord = drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ x)),
                       Gaussian(); data = dat, pedigree = ped_ord)
        @test isapprox(loglik(f_ml_ord), loglik(f_ml); atol = 1e-12)
        @test isapprox(coef(f_ml_ord), coef(f_ml); atol = 1e-10)
    end

    @testset "Gaussian REML with pedigree matches drmTMB 0.9.0" begin
        f_reml = drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ 1)),
                     Gaussian(); data = dat, pedigree = ped, method = :REML)
        @test is_converged(f_reml)
        @test isapprox(loglik(f_reml), -51.115760455868; atol = 1e-6)
        @test isapprox(coef(f_reml, :mu), [0.113641765968, 0.819418218940]; atol = 1e-5)
        @test isapprox(only(coef(f_reml, :sigma)), -0.548275313750; atol = 1e-5)
        @test isapprox(re_sd(f_reml)[:id], 1.275384117136; atol = 1e-4)
    end

    @testset "Gaussian slope animal(1 + x | id) with pedigree matches drmTMB 0.9.0" begin
        f_slp = drm(bf(@formula(y ~ x + animal(1 + x | id)), @formula(sigma ~ 1)),
                    Gaussian(); data = dat, pedigree = ped)
        @test isapprox(loglik(f_slp), -50.965343447954; atol = 1e-5)
        @test isapprox(coef(f_slp, :mu), [0.120079481932, 0.818277884002]; atol = 1e-4)
        @test isapprox(only(coef(f_slp, :sigma)), -0.554763959459; atol = 1e-4)
    end

    @testset "additive relationship algebra checks (inbreeding + unmeasured founder)" begin
        A_full, ids_full = DRModels._pedigree_to_relatedness(ped)
        @test length(ids_full) == 12
        @test size(A_full) == (12, 12)
        @test A_full ≈ A_full' atol = 1e-14
        pos = Dict(id => i for (i, id) in enumerate(ids_full))
        # Founders have diagonal 1.0 and 0 relatedness to each other
        @test A_full[pos["a1"], pos["a1"]] == 1.0
        @test A_full[pos["a2"], pos["a2"]] == 1.0
        @test A_full[pos["a1"], pos["a2"]] == 0.0
        # a3 = (a1, 0): A[a3, a1] = 0.5, A[a3, a3] = 1.0
        @test A_full[pos["a3"], pos["a1"]] == 0.5
        @test A_full[pos["a3"], pos["a3"]] == 1.0
        # a6 = (a3, a2) and a4 = (a2, a3): full sibs, A[a4, a6] = 0.5, A[a6, a6] = 1.0
        @test A_full[pos["a4"], pos["a6"]] == 0.5
        # a7 = (a4, a6): inbred offspring of full sibs -> A[a7, a7] = 1 + 0.5 * 0.5 = 1.25
        @test A_full[pos["a7"], pos["a7"]] == 1.25
        # Passing the precomputed labelled A gives bit-identical fit to pedigree = ped
        f_from_A = drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ x)),
                       Gaussian(); data = dat, A = A_full, ids = ids_full)
        f_from_ped = drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ x)),
                         Gaussian(); data = dat, pedigree = ped)
        @test isapprox(loglik(f_from_ped), loglik(f_from_A); atol = 1e-12)
        @test isapprox(coef(f_from_ped), coef(f_from_A); atol = 1e-12)
    end

    @testset "malformed pedigrees and argument conflicts are refused" begin
        f_anim = bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ 1))
        err_msg(fn) = try fn(); "" catch e; (e isa ArgumentError ? sprint(showerror, e) : "WRONG:$(typeof(e))") end

        # Self-parent
        bad_self = (id = ["a1", "a2"], dam = ["a1", missing], sire = [missing, missing])
        @test occursin("cycle", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = bad_self))))
        # 2-cycle
        bad_cyc = (id = ["a1", "a2"], dam = ["a2", "a1"], sire = [missing, missing])
        @test occursin("cycle", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = bad_cyc))))
        # Duplicate id
        bad_dup = (id = ["a1", "a1"], dam = [missing, missing], sire = [missing, missing])
        @test occursin("unique", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = bad_dup))))
        # Parent missing from id column
        bad_par = (id = ["a$i" for i in 2:12],
                   dam = Union{Missing,String}["ghost"; fill(missing, 10)],
                   sire = Union{Missing,String}[fill(missing, 11)...])
        @test occursin("parent", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = bad_par))))
        # Missing required columns
        @test occursin("sire", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = (id = ["a1"], dam = [missing])))))
        # Observed id absent from pedigree
        ped_drop = (id = ["a$i" for i in 2:11], dam = fill(missing, 10), sire = fill(missing, 10))
        @test_throws ArgumentError drm(f_anim, Gaussian(); data = dat, pedigree = ped_drop)
        # Conflicts: pedigree with A, Ainv, ids, or formula without animal()
        A_id = Matrix{Float64}(I, 11, 11)
        @test occursin("not more than one", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = ped, A = A_id))))
        @test occursin("not more than one", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = ped, Ainv = A_id))))
        @test occursin("ids", lowercase(err_msg(() -> drm(f_anim, Gaussian(); data = dat, pedigree = ped, ids = ped.id))))
        @test occursin("animal", lowercase(err_msg(() -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1)),
                                                             Gaussian(); data = dat, pedigree = ped))))
    end

    @testset "Float64 parent columns with NaN or 0.0 unknown founders match Int ids" begin
        ped_int = (id = [1, 2, 3, 4, 5, 6],
                   dam = [0, 0, 1, 1, 3, 4],
                   sire = [0, 0, 2, 2, 2, 3])
        ped_flt_nan = (id = [1, 2, 3, 4, 5, 6],
                       dam = [NaN, NaN, 1.0, 1.0, 3.0, 4.0],
                       sire = [NaN, NaN, 2.0, 2.0, 2.0, 3.0])
        ped_flt_zero = (id = [1, 2, 3, 4, 5, 6],
                        dam = [0.0, 0.0, 1.0, 1.0, 3.0, 4.0],
                        sire = [0.0, 0.0, 2.0, 2.0, 2.0, 3.0])
        A_int, ids_int = DRModels._pedigree_to_relatedness(ped_int)
        A_nan, ids_nan = DRModels._pedigree_to_relatedness(ped_flt_nan)
        A_zero, ids_zero = DRModels._pedigree_to_relatedness(ped_flt_zero)
        @test ids_nan == ids_int
        @test ids_zero == ids_int
        @test A_nan == A_int
        @test A_zero == A_int

        dat_int = (y = Float64.(1:24) .* 0.1 .+ sin.(1:24),
                   x = cos.(1:24),
                   id = repeat(1:6, inner = 4))
        f_int = bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ 1))
        f_i = drm(f_int, Gaussian(); data = dat_int, pedigree = ped_int)
        f_n = drm(f_int, Gaussian(); data = dat_int, pedigree = ped_flt_nan)
        f_z = drm(f_int, Gaussian(); data = dat_int, pedigree = ped_flt_zero)
        @test isapprox(loglik(f_n), loglik(f_i); atol = 1e-12)
        @test isapprox(loglik(f_z), loglik(f_i); atol = 1e-12)
    end
end
