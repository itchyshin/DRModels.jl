# test_missing_response_relatedness_order.jl
#
# A relmat / animal / spatial term reads an unlabelled `K`, `A` or `coords` in order of first
# appearance of the groups in the rows that are FITTED. Rows with a missing response are
# dropped first, so when that changes the order (here g1's first row is the missing one, so
# the rows now start with g2) the matrix has to be re-indexed too; otherwise every group is
# paired with another group's row. The fit with the row masked must equal the fit on data
# from which the row was dropped by hand, with the matrix re-indexed by hand.

using DRModels
using Test
using StatsModels: @formula

const _CN_G = repeat(["g1", "g2", "g3", "g4", "g5", "g6"], 5)
const _CN_X = [2.36, -0.39, -0.3, -1.15, 0.3, 0.52, 0.78, 0.2, -0.79, -1.68, 0.37, -0.43,
               0.37, -1.1, -0.77, 0.63, 0.86, -0.92, 1.62, 0.88, -0.71, -0.28, 0.08, -0.74,
               -1.31, 0.79, -0.05, 0.53, -0.46, -0.48]
const _CN_Y = [1.0, 12, 2, 2, 0, 1, 0, 13, 1, 1, 1, 0, 1, 4, 0, 3, 0, 1, 2, 15, 1, 5, 1, 1,
               1, 12, 2, 4, 0, 0]
const _CN_K = [0.6^abs(i - j) for i in 1:6, j in 1:6]
const _CN_COORDS = [0.0 0.0; 1.0 0.2; 2.1 0.0; 0.3 1.5; 1.2 1.4; 2.4 1.1]

_cn_quiet(f) = redirect_stderr(f, devnull)

# Masked data (row 1 missing) against the same rows dropped by hand.
function _cn_pair(; y = _CN_Y)
    ym = Vector{Union{Missing,Float64}}(y); ym[1] = missing
    masked = (; y = ym, x = _CN_X, g = _CN_G)
    dropped = (; y = y[2:end], x = _CN_X[2:end], g = _CN_G[2:end])
    return masked, dropped
end
const _CN_IX = [2, 3, 4, 5, 6, 1]   # first-seen order of g after row 1 is dropped

function _cn_same(a, b)
    @test a.loglik ≈ b.loglik rtol = 1e-6
    @test coef(a, :mu) ≈ coef(b, :mu) rtol = 1e-5
end

@testset "missing response: relmat / animal / spatial matrix follows the remaining levels" begin
    masked, dropped = _cn_pair()
    for (fam, label) in ((Poisson(), "Poisson"), (NegBinomial2(), "NegBinomial2"))
        sig = fam isa NegBinomial2 ? (@formula(sigma ~ 1),) : ()
        @testset "$label relmat(1 | g)" begin
            form = bf(@formula(y ~ x + relmat(1 | g)), sig...)
            fit = _cn_quiet(() -> drm(form, fam; data = masked, K = _CN_K))
            ref = _cn_quiet(() -> drm(form, fam; data = dropped, K = _CN_K[_CN_IX, _CN_IX]))
            _cn_same(fit, ref)
        end
    end
    @testset "Poisson animal(1 | g), A" begin
        form = bf(@formula(y ~ x + animal(1 | g)))
        fit = _cn_quiet(() -> drm(form, Poisson(); data = masked, A = _CN_K))
        ref = _cn_quiet(() -> drm(form, Poisson(); data = dropped, A = _CN_K[_CN_IX, _CN_IX]))
        _cn_same(fit, ref)
    end
    @testset "Poisson spatial(1 | g), coords" begin
        form = bf(@formula(y ~ x + spatial(1 | g)))
        fit = _cn_quiet(() -> drm(form, Poisson(); data = masked, coords = _CN_COORDS))
        ref = _cn_quiet(() -> drm(form, Poisson(); data = dropped, coords = _CN_COORDS[_CN_IX, :]))
        _cn_same(fit, ref)
    end
end

@testset "missing response: inputs that already worked keep their answers" begin
    masked, dropped = _cn_pair()
    form = bf(@formula(y ~ x + animal(1 | g)))
    ref = _cn_quiet(() -> drm(form, Poisson(); data = dropped, A = _CN_K[_CN_IX, _CN_IX]))
    @testset "labelled A (ids) is matched by label" begin
        fit = _cn_quiet(() -> drm(form, Poisson(); data = masked, A = _CN_K, ids = _CN_G[1:6]))
        _cn_same(fit, ref)
    end
    @testset "a matrix already sized for the remaining levels" begin
        # g1 has no observed row at all, so only g2 ... g6 remain.
        ym = Vector{Union{Missing,Float64}}(_CN_Y); ym[_CN_G .== "g1"] .= missing
        m2 = (; y = ym, x = _CN_X, g = _CN_G)
        keep = _CN_G .!= "g1"
        d2 = (; y = _CN_Y[keep], x = _CN_X[keep], g = _CN_G[keep])
        K5 = _CN_K[2:6, 2:6]
        fit = _cn_quiet(() -> drm(form, Poisson(); data = m2, A = K5))
        _cn_same(fit, _cn_quiet(() -> drm(form, Poisson(); data = d2, A = K5)))
        fit_full = _cn_quiet(() -> drm(form, Poisson(); data = m2, A = _CN_K))   # full-size matrix
        _cn_same(fit_full, fit)
    end
    @testset "dropping does not change the order: nothing moves" begin
        ym = Vector{Union{Missing,Float64}}(_CN_Y); ym[end] = missing   # g6's last row
        m3 = (; y = ym, x = _CN_X, g = _CN_G)
        d3 = (; y = _CN_Y[1:end-1], x = _CN_X[1:end-1], g = _CN_G[1:end-1])
        fit = _cn_quiet(() -> drm(form, Poisson(); data = m3, A = _CN_K))
        _cn_same(fit, _cn_quiet(() -> drm(form, Poisson(); data = d3, A = _CN_K)))
    end
end

@testset "a matrix used by two parameters is re-indexed once" begin
    masked, dropped = _cn_pair()
    f = bf(@formula(y ~ x + relmat(1 | g)), @formula(sigma ~ 1 + relmat(1 | g)))
    K, _, _ = DRModels._relatedness_for_observed_rows(f, masked, dropped, _CN_K, nothing, nothing, nothing)
    @test K == _CN_K[_CN_IX, _CN_IX]
    fa = bf(@formula(y ~ x + animal(1 | g)), @formula(sigma ~ 1 + animal(1 | g)))
    _, A, _ = DRModels._relatedness_for_observed_rows(fa, masked, dropped, nothing, _CN_K, nothing, nothing)
    @test A == _CN_K[_CN_IX, _CN_IX]
    fs = bf(@formula(y ~ x + spatial(1 | g)), @formula(sigma ~ 1 + spatial(1 | g)))
    _, _, co = DRModels._relatedness_for_observed_rows(fs, masked, dropped, nothing, nothing, _CN_COORDS, nothing)
    @test co == _CN_COORDS[_CN_IX, :]
end

@testset "a group label that is missing on a dropped row is not a level" begin
    masked, dropped = _cn_pair()
    gm = Vector{Union{Missing,String}}(_CN_G); gm[1] = missing   # row 1 also has no response
    form = bf(@formula(y ~ x + relmat(1 | g)))
    # Without the label on row 1, the groups first appear as g2 ... g6, g1.
    Kfull = _CN_K[_CN_IX, _CN_IX]
    fit = _cn_quiet(() -> drm(form, Poisson(); data = (; masked..., g = gm), K = Kfull))
    _cn_same(fit, _cn_quiet(() -> drm(form, Poisson(); data = dropped, K = Kfull)))
    # Row 2 has no label and no response either: g2 now appears after g1.
    ym = Vector{Union{Missing,Float64}}(_CN_Y); ym[[2, 3]] .= missing
    gm2 = Vector{Union{Missing,String}}(_CN_G); gm2[2] = missing
    keep = setdiff(1:30, [2, 3])
    lev = unique(skipmissing(gm2)); kept = unique(_CN_G[keep])
    @test lev != kept
    ix = [findfirst(==(l), lev) for l in kept]
    d2 = (; y = _CN_Y[keep], x = _CN_X[keep], g = _CN_G[keep])
    fit2 = _cn_quiet(() -> drm(form, Poisson(); data = (; y = ym, x = _CN_X, g = gm2), K = _CN_K))
    _cn_same(fit2, _cn_quiet(() -> drm(form, Poisson(); data = d2, K = _CN_K[ix, ix])))
end
