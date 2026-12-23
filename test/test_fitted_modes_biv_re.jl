# fitted(fit) with random-effect modes on the bivariate `(1 | p | g)` route of lane draft #1320 (modes14).
#
# `fitted(fit)` is conditional (random-effect modes included, as drmTMB's `fitted()` does) and
# `fitted(fit; re = :zero)` is the population value (#1324). The bivariate Gaussian with an ordinary
# `(1 | p | g)` on mu1 and mu2 used to keep no modes in `fitted`, so the conditional default refused. The BLUPs
# were already computed after the fit (`fit.ranef.effects`); `fitted` now returns `X b + u_g` per response,
# as `Dict(:mu1 => ..., :mu2 => ...)` (drmTMB stacks them as the two columns mu1, mu2). Nothing in the fit changes.
#
# References: test/fixtures/modes14/modes14_biv_reference.csv (modes14_biv_r.R; drmTMB 0.8.1, R 4.6.1, Totoro) from
# test/fixtures/p17_fitted/data.csv. Independent recomputation: the group effects are found again here by a Newton
# solve of the joint density of the bivariate normal rows and the group prior (ForwardDiff, step halving) from the
# fitted parameters alone.
using DRModels
using Test
using DelimitedFiles
using ForwardDiff
using LinearAlgebra
using Logging

const _BM_DIR = joinpath(@__DIR__, "fixtures", "modes14")
const _BM_FACS = Set(["g", "g2", "h", "f", "f2", "gna", "gu", "y_cat", "y_ordf"])

function _bm_data()
    m, h = readdlm(joinpath(@__DIR__, "fixtures", "p17_fitted", "data.csv"), ',', Any; header = true)
    cols = Pair{Symbol,Any}[]
    for (j, n) in enumerate(String.(vec(h)))
        c = m[:, j]
        v = if n in _BM_FACS
            any(x -> x == "NA", c) ? Union{Missing,String}[x == "NA" ? missing : String(x) for x in c] : String.(c)
        elseif any(x -> x == "NA", c)
            Union{Missing,Float64}[x == "NA" ? missing : Float64(x) for x in c]
        elseif all(x -> x isa Integer, c)
            Int.(c)
        else
            Float64.(c)
        end
        push!(cols, Symbol(n) => v)
    end
    return (; cols...)
end

function _bm_reference()
    m = readdlm(joinpath(_BM_DIR, "modes14_biv_reference.csv"), ',', Any; skipstart = 1)
    f(x) = x isa Number ? Float64(x) : NaN
    ref = Dict{String,Any}()
    for id in unique(String.(m[:, 1]))
        k = String.(m[:, 1]) .== id
        ref[id] = (cond1 = f.(m[k, 3]), pop1 = f.(m[k, 4]), cond2 = f.(m[k, 5]), pop2 = f.(m[k, 6]), ll = f(m[findfirst(k), 7]))
    end
    return ref
end

_bm_quiet(f) = with_logger(f, NullLogger())
_bm_block(fit, name) = last(first(b for b in fit.blocks if first(b) === name))
_bm_codes(col) = (u = unique(col); [findfirst(==(x), u) for x in col])

_bm_formula(; s1 = @formula(sigma1 ~ 1), rho = @formula(rho12 ~ 1), y1 = @formula(y1 ~ x1 + (1 | p | g)), y2 = @formula(y2 ~ x2 + (1 | p | g))) =
    bf(mu1 = y1, mu2 = y2, sigma1 = s1, sigma2 = @formula(sigma2 ~ 1), rho12 = rho)

const _BM_CELLS = [
    ("G|gauss|RE=(1|p|g)|rho=1", d -> drm(_bm_formula(), Gaussian(); data = d)),
    ("G|gauss|RE=(1|p|g)|rho=x1", d -> drm(_bm_formula(rho = @formula(rho12 ~ x1)), Gaussian(); data = d)),
    ("G|gauss|RE=(1|p|g)|sigma1=x1", d -> drm(_bm_formula(s1 = @formula(sigma1 ~ x1)), Gaussian(); data = d)),
    ("G|gauss|RE=(1|p|g)|REML", d -> drm(_bm_formula(), Gaussian(); data = d, method = :REML)),
]

# The modes of the group effects given the fitted parameters, recomputed from the model: with the group
# covariance Sigma_g = Lg Lg' (a symmetric root, so a singular Sigma_g, which these fits have: the group
# correlation is at 1, is fine) and u_g = Lg w_g, w_g ~ N(0, I), minimise
#   sum_i 1/2 e_i' S_i^-1 e_i  +  1/2 sum_g |w_g|^2,   e_i = y_i - X_i b - u_g(i),
# with S_i the residual covariance from the fitted sigma1, sigma2, rho12 of row i.
function _bm_modes(fit, d)
    n = nobs(fit)
    x1 = Float64.(d.x1); x2 = Float64.(d.x2)
    b1 = fit.theta[_bm_block(fit, :mu1)]; b2 = fit.theta[_bm_block(fit, :mu2)]
    m1 = b1[1] .+ b1[2] .* x1; m2 = b2[1] .+ b2[2] .* x2
    y1 = Float64.(d.y1); y2 = Float64.(d.y2)
    s1 = fit.scales[:sigma1]; s2 = fit.scales[:sigma2]; ρ = fit.scales[:rho12]
    code = _bm_codes(d.g); G = maximum(code)
    F = eigen(Symmetric(Matrix(fit.ranef.Sigma_g)))
    Lg = F.vectors * Diagonal(sqrt.(max.(F.values, 0.0)))
    function J(v)
        w = reshape(v, 2, G)
        u = Lg * w
        t = 0.0 * v[1]
        for i in 1:n
            e1 = y1[i] - m1[i] - u[1, code[i]]; e2 = y2[i] - m2[i] - u[2, code[i]]
            z1 = e1 / s1[i]; z2 = e2 / s2[i]
            t += (z1^2 - 2 * ρ[i] * z1 * z2 + z2^2) / (2 * (1 - ρ[i]^2))
        end
        return t + 0.5 * sum(abs2, v)
    end
    v = zeros(2G)
    for _ in 1:100
        g = ForwardDiff.gradient(J, v)
        norm(g, Inf) < 1e-11 && break
        H = Symmetric(ForwardDiff.hessian(J, v))
        step = H \ g
        a = 1.0; J0 = J(v)
        while a > 1e-12 && !(J(v .- a .* step) <= J0)
            a /= 2
        end
        v = v .- a .* step
    end
    u = Lg * reshape(v, 2, G)
    return (mu1 = [m1[i] + u[1, code[i]] for i in 1:n], mu2 = [m2[i] + u[2, code[i]] for i in 1:n],
            pop1 = m1, pop2 = m2, grad = norm(ForwardDiff.gradient(J, v), Inf), hess = eigmin(Symmetric(ForwardDiff.hessian(J, v))))
end

@testset "fitted(): conditional values on the bivariate (1 | p | g) route (modes14)" begin
    d = _bm_data()
    ref = _bm_reference()
    for (id, f) in _BM_CELLS
        @testset "$id" begin
            fit = _bm_quiet(() -> f(d))
            r = ref[id]
            n = nobs(fit)
            θ_before = copy(fit.theta)
            ll_before = fit.loglik
            V_before = copy(fit.vcov)
            @test abs(fit.loglik - r.ll) < 1e-5                          # the same optimum as drmTMB (rho = x1 cell: 1.0e-6)
            cond = fitted(fit)
            pop = fitted(fit; re = :zero)
            @test cond isa AbstractDict && Set(keys(cond)) == Set([:mu1, :mu2])
            @test length(cond[:mu1]) == length(cond[:mu2]) == n == length(r.cond1)
            @test fitted(fit; re = :conditional) == cond
            # drmTMB 0.8.1: per response (R returns the two columns mu1, mu2), conditional and population
            @test maximum(abs.(cond[:mu1] .- r.cond1)) < 1e-6
            @test maximum(abs.(cond[:mu2] .- r.cond2)) < 1e-6
            @test maximum(abs.(pop[:mu1] .- r.pop1)) < 1e-6
            @test maximum(abs.(pop[:mu2] .- r.pop2)) < 1e-6
            @test pop == fit.means
            @test maximum(abs.(cond[:mu1] .- pop[:mu1])) > 0.05 && maximum(abs.(cond[:mu2] .- pop[:mu2])) > 0.005
            # independent recomputation of the group effects
            mm = _bm_modes(fit, d)
            @test mm.grad < 1e-9 && mm.hess > 0
            @test maximum(abs.(cond[:mu1] .- mm.mu1)) < 1e-7
            @test maximum(abs.(cond[:mu2] .- mm.mu2)) < 1e-7
            @test maximum(abs.(pop[:mu1] .- mm.pop1)) < 1e-9
            # residuals are y - fitted at the same level
            res = residuals(fit)
            @test res[:mu1] ≈ fit.obs[:mu1] .- cond[:mu1] && res[:mu2] ≈ fit.obs[:mu2] .- cond[:mu2]
            rz = residuals(fit; re = :zero)
            @test rz[:mu1] ≈ fit.obs[:mu1] .- pop[:mu1] && rz[:mu2] ≈ fit.obs[:mu2] .- pop[:mu2]
            @test isequal(fit.theta, θ_before)
            @test isequal(fit.loglik, ll_before)
            @test isequal(fit.vcov, V_before)
        end
    end
end

@testset "a missing response: the incomplete rows are dropped, as drmTMB's default (modes14)" begin
    d = _bm_data()
    fm = _bm_quiet(() -> drm(_bm_formula(y1 = @formula(y1m ~ x1 + (1 | p | g)), y2 = @formula(y2m ~ x2 + (1 | p | g))), Gaussian(); data = d))
    keep = .!(ismissing.(d.y1m) .| ismissing.(d.y2m))
    dc = NamedTuple{keys(d)}(Tuple(v isa AbstractVector && length(v) == length(keep) ? v[keep] : v for v in values(d)))
    dc = merge(dc, (y1m = Float64.(dc.y1m), y2m = Float64.(dc.y2m)))
    fc = _bm_quiet(() -> drm(_bm_formula(y1 = @formula(y1m ~ x1 + (1 | p | g)), y2 = @formula(y2m ~ x2 + (1 | p | g))), Gaussian(); data = dc))
    @test nobs(fm) == count(keep) && length(fitted(fm)[:mu1]) == nobs(fm)
    @test maximum(abs.(fitted(fm)[:mu1] .- fitted(fc)[:mu1])) < 1e-8
    @test maximum(abs.(fitted(fm)[:mu2] .- fitted(fc)[:mu2])) < 1e-8
end

let tag = VERSION >= v"1.13" && VERSION < v"1.14" ? "113" : VERSION >= v"1.10" && VERSION < v"1.11" ? "110" : nothing
    # The stored-fit checks above run on every Julia version. These historical
    # reference files were captured on only the two Julia versions named here.
    if tag !== nothing
        @testset "pre-change theta, logLik and vcov (modes14)" begin
            d = _bm_data()
            cells = Dict(_BM_CELLS)
            # Values captured with the commit before this change (e15638900), Julia 1.13.3 and 1.10.12, Totoro.
            # The exact `==` comparison is only meaningful on the capturing machine (DRM_BITIDENTICAL_CHECK=1);
            # elsewhere theta and vcov are checked to 1e-6 and logLik to 1e-8.
            exact = get(ENV, "DRM_BITIDENTICAL_CHECK", "") == "1"
            checked = String[]
            for ln in filter(!isempty, readlines(joinpath(_BM_DIR, "modes14_prechange_biv_$tag.txt")))
                p = split(ln, '\t')
                id = String(p[1])
                fit = _bm_quiet(() -> cells[id](d))
                θ0 = eval(Meta.parse(p[2])); ll0 = eval(Meta.parse(p[3])); V0 = eval(Meta.parse(p[4]))
                if exact
                    @test fit.theta == θ0
                    @test fit.loglik == ll0
                    @test Matrix(fit.vcov) == V0
                else
                    # Shinichi, 18 Dec 2026 (Option 1): these cells sit on the boundary where the group
                    # covariance is singular. Its third log-Cholesky coordinate, log L22 (the last entry of
                    # theta), is then flat: it moves by whole units between platforms while the fit does not.
                    # Only when the reference is at that flat boundary (log L22 <= -15, so its contribution
                    # exp(2 log L22) <= 9.4e-14 to the covariance is negligible at the 1e-6 tolerance), compare
                    # every other theta coordinate strictly and compare the reconstructed 2x2 group covariance.
                    # A reference away from that boundary keeps the original full-theta comparison.
                    gc = last(first(b for b in fit.blocks if first(b) === :groupcov))
                    if length(gc) == 3 && last(gc) == length(θ0) == length(fit.theta) && θ0[last(gc)] <= -15
                        @test all(isfinite, fit.theta)
                        ident = [i for i in eachindex(θ0) if i != last(gc)]
                        @test maximum(abs.(fit.theta[ident] .- θ0[ident])) < 1e-6
                        Σg = DRModels.lc_to_cov(fit.theta[gc], 2); Σg0 = DRModels.lc_to_cov(θ0[gc], 2)
                        @test maximum(abs.(Σg .- Σg0)) < 1e-6 * max(1.0, maximum(abs.(Σg0)))
                    else
                        @test maximum(abs.(fit.theta .- θ0)) < 1e-6
                    end
                    @test abs(fit.loglik - ll0) < 1e-8
                    # Since #1383 a coordinate the Hessian guard flags as flat has NaN in its row and column of
                    # the covariance matrix (the stored reference has the old pseudo-inverse value, about 1e-40,
                    # there). On these boundary cells that is the flat log L22 and nothing else: require exactly
                    # that, and compare every other entry with the reference as before.
                    Vf = Matrix(fit.vcov)
                    flagged = [k for k in axes(Vf, 1) if isnan(Vf[k, k])]
                    if isempty(flagged)
                        @test maximum(abs.(Vf .- V0)) < 1e-6 * max(1.0, maximum(abs.(V0)))
                    else
                        @test flagged == [last(gc)] && θ0[last(gc)] <= -15
                        @test abs(V0[last(gc), last(gc)]) < 1e-30
                        kept = setdiff(axes(Vf, 1), flagged)
                        @test maximum(abs.(Vf[kept, kept] .- V0[kept, kept])) < 1e-6 * max(1.0, maximum(abs.(V0)))
                    end
                end
                push!(checked, id)
            end
            @test sort(checked) == sort(collect(keys(cells)))
        end
    end
end

@testset "bivariate fits that keep no modes still refuse the conditional default (modes14)" begin
    d = _bm_data()
    # the structured bivariate route (phylo / relmat markers) keeps no per-row modes in `fitted`
    fit = _bm_quiet(() -> _BM_CELLS[1][2](d))
    @test fitted(fit; re = :zero) == fit.means
    @test_throws ArgumentError fitted(fit; re = :marginal)
    # a fit that carries no group effects (as one that kept no BLUPs would) falls back to the refusal
    fake = DRModels._withranef(fit, nothing)
    @test_throws ArgumentError fitted(fake)
    @test fitted(fake; re = :zero) == fit.means
end
