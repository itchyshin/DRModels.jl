# Scorecard rows ft_family and ft_plot_parameter_surface (parity scorecard
# 2026-12-03, both EXISTS_ONLY). Pins the deterministic parts of each against
# drmTMB 0.9.0 (R 4.6.1); see fixtures/parity_1208_family_surface/PROVENANCE.
#
# ft_family. Name map R -> Julia: gaussian/Gaussian, poisson/Poisson,
# binomial/Binomial, Gamma/Gamma, beta/Beta, nbinom2/NegBinomial2,
# student/Student, lognormal/LogNormal. R exposes the family as `fit$family`
# (stats::family() has no method for drmTMB fits) and each distributional
# parameter's link name through drmTMB's internal drm_dpar_link(), checked in
# the generator against the family object's own `link`/`links` field. Julia has
# no link-name accessor (only `Binomial().link`), so the Julia link is named by
# classifying its inverse link on the grid against identity / exp / logistic /
# 2 + exp. Numeric accessors, all closed-form, on a fixed eta grid:
#   R linkinv  = drmTMB:::drm_inverse_link    Julia = DRModels._param_response
#   R mu.eta   = drmTMB:::predict_parameters_inverse_link_derivative
#              (= family$mu.eta / stats::make.link(link)$mu.eta, checked equal)
#                                             Julia = DRModels._link_deriv
#   R linkfun  = stats::make.link(link)$linkfun (log(mu - 2) for logm2)
#              Julia = DRModels._ranef_link(fam)[1], location parameter only; for
#              every other parameter Julia has no linkfun, so
#              linkinv_Julia(linkfun_R(mu)) == mu is pinned instead.
# Tolerance 1e-12 relative (floor 1e-15 absolute, for exact zeros).
# Left out: the LogNormal location parameter. drmTMB's link is identity (mu is
# the log-scale mean); Julia's internal `_param_response`/`_link_deriv` give exp,
# and `predict_parameters(fit, newdata; type = :response)[:mu]` is exp(eta)
# where drmTMB returns eta (see PROVENANCE for the numbers). Its family name and
# sigma link are pinned.
#
# ft_plot_parameter_surface. The two functions share a name and draw different
# objects (decision card Q-D10, open); nothing here settles that.
#  1. drmTMB plots predict_parameters(): Gaussian y ~ x + f, sigma ~ z on a
#     9-point grid, estimate / std.error / Wald limits on both scales, and the
#     ggplot data layer (line x, y; ribbon ymin, ymax) against Julia
#     predict_parameters(; se = true). Julia has no interval accessor; limits
#     are eta -/+ 1.959963984540054 * se_link, mapped by identity (mu) or exp
#     (sigma), as drmTMB computes them.
#  2. Julia plots parameter_surface() (Makie-free, exported), the profile
#     deviance over two coefficients. On y ~ 1, sigma ~ 1 there is nothing to
#     profile out, so z = 2 (nll - nll_hat), which drmTMB's objective_at()
#     gives at the same points. theta = (mu, log sigma) in both. Pinned on
#     (a) an explicit grid of absolute points, log-likelihood from
#     `fit.nll(theta)` against -objective_at(), and (b) parameter_surface's own
#     5 x 5 grid (npoints = 5, span = 3) against drmTMB's deviance on its grid
#     theta_hat -/+ 3 se.
#
# Tolerance for fit-derived numbers (scorecard `exact` rule):
#   |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
using DRModels
using Test, DelimitedFiles

const _FS1208_DIR = joinpath(@__DIR__, "fixtures", "parity_1208_family_surface")

function _fs1208_table(path)
    raw, hdr = readdlm(path, ','; header = true)
    hdr = vec(hdr)
    NamedTuple(Symbol(h) => (let c = raw[:, i]
                                 all(v -> v isa Real, c) ? Float64.(c) : String.(c)
                             end) for (i, h) in enumerate(hdr))
end

function _fs1208_load_ref()
    out = Dict{Tuple{String,String},String}()
    lines = readlines(joinpath(_FS1208_DIR, "reference.csv"))
    for line in lines[2:end]
        isempty(strip(line)) && continue
        block, key, value = split(line, ","; limit = 3)
        out[(block, key)] = value
    end
    out
end

# Both sides must be finite: `Inf <= atol + rtol * Inf` holds, so without the
# check an infinite Julia value passed against a finite R reference.
_fs1208_close(a, b) = isfinite(a) && isfinite(b) &&
                  abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_fs1208_close12(a, b) = isfinite(a) && isfinite(b) &&
                    abs(a - b) <= 1e-15 + 1e-12 * max(abs(a), abs(b))
_fs1208_rel(a, b) = a == b ? 0.0 : abs(a - b) / max(abs(a), abs(b))
_fs1208_rel6(a, b) = abs(a - b) / max(abs(a), abs(b), 1e-6)

const _FS1208_Z = 1.959963984540054   # qnorm(0.975)

# Name the Julia inverse link by matching it to a closed form on the grid.
function _fs1208_jl_link_name(vals, η)
    cands = ("identity" => η, "log" => exp.(η), "logit" => 1 ./ (1 .+ exp.(-η)),
             "logm2" => 2 .+ exp.(η))
    for (nm, c) in cands
        all(_fs1208_close12.(vals, c)) && return nm
    end
    return "unclassified"
end

@testset "ft_family / ft_plot_parameter_surface: the comparisons refuse non-finite values" begin
    @test _fs1208_close(1.0, 1.0 + 5e-5)
    @test !_fs1208_close(1.0, 1.0 + 5e-4)
    @test _fs1208_close12(1.0, 1.0 + 5e-13)
    @test !_fs1208_close12(1.0, 1.0 + 5e-12)
    for close in (_fs1208_close, _fs1208_close12), bad in (Inf, -Inf, NaN)
        @test !close(bad, 1.0)
        @test !close(1.0, bad)
        @test !close(bad, bad)
    end
end

@testset "ft_family / ft_plot_parameter_surface vs drmTMB 0.9.0" begin
    data = _fs1208_table(joinpath(_FS1208_DIR, "data.csv"))
    grid = _fs1208_table(joinpath(_FS1208_DIR, "grid.csv"))
    ref = _fs1208_load_ref()
    rnum(b, k) = parse(Float64, ref[(b, k)])
    fam_diffs = Float64[]
    pp_diffs = Float64[]
    surf_diffs = Float64[]

    @testset "ft_family: name, links, link values" begin
        # (R block, Julia family name, fit)
        cases = [
            ("gaussian", "Gaussian", drm(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data)),
            ("poisson", "Poisson", drm(bf(@formula(ypo ~ x + f)), Poisson(); data)),
            ("binomial", "Binomial", drm(bf(@formula(ybin ~ x + f)), Binomial(); data)),
            ("gamma", "Gamma", drm(bf(@formula(ygam ~ x + f), @formula(sigma ~ z)), Gamma(); data)),
            ("beta", "Beta", drm(bf(@formula(ybeta ~ x + f), @formula(sigma ~ z)), Beta(); data)),
            ("nbinom2", "NegBinomial2", drm(bf(@formula(ynb ~ x + f), @formula(sigma ~ z)), NegBinomial2(); data)),
            ("student", "Student", drm(bf(@formula(yst ~ x + f), @formula(sigma ~ z), @formula(nu ~ 1)), Student(); data)),
            ("lognormal", "LogNormal", drm(bf(@formula(yln ~ x + f), @formula(sigma ~ z)), LogNormal(); data)),
        ]
        n_forward = 0   # forward-link (linkfun) checks actually run
        rname = Dict("gaussian" => "gaussian", "poisson" => "poisson", "binomial" => "binomial",
                     "gamma" => "Gamma", "beta" => "beta", "nbinom2" => "nbinom2",
                     "student" => "student", "lognormal" => "lognormal")
        for (blk, jname, fit) in cases
            @testset "$blk" begin
                fam = family(fit)
                @test fam === fit.family
                @test String(nameof(typeof(fam))) == jname
                @test ref[(blk, "family:name")] == rname[blk]
                dpars = [p for (p, _) in fit.blocks if p in (:mu, :sigma, :nu)]
                @test Set(dpars) == Set(Symbol(k[2][6:end]) for k in keys(ref)
                                        if k[1] == blk && startswith(k[2], "link:"))
                for p in dpars
                    ps = String(p)
                    η = [rnum(blk, "eta:$ps:$k") for k in 1:10]
                    μR = [rnum(blk, "linkinv:$ps:$k") for k in 1:10]
                    dR = [rnum(blk, "mu.eta:$ps:$k") for k in 1:10]
                    gR = [rnum(blk, "linkfun:$ps:$k") for k in 1:10]
                    if blk == "lognormal" && p === :mu
                        @test ref[(blk, "link:mu")] == "identity"   # R link only; Julia differs, see header
                        continue
                    end
                    rlink = ref[(blk, "link:$ps")]
                    μJ = DRModels._param_response(fam, p, η)
                    dJ = DRModels._link_deriv(fam, p, η)
                    @test _fs1208_jl_link_name(μJ, η) == rlink
                    if fam isa Binomial
                        @test String(fam.link) == rlink
                    end
                    for k in 1:10
                        push!(fam_diffs, _fs1208_rel(μJ[k], μR[k]), _fs1208_rel(dJ[k], dR[k]))
                        @test _fs1208_close12(μJ[k], μR[k])
                        @test _fs1208_close12(dJ[k], dR[k])
                    end
                    if p === :mu
                        # Every family here has a location link. If the accessor
                        # went back to `nothing` the checks below would vanish
                        # without a failure, so its presence is asserted.
                        lk = DRModels._ranef_link(fam)
                        @test lk !== nothing
                        if lk !== nothing
                            g = lk[1]
                            for k in 1:10
                                push!(fam_diffs, _fs1208_rel(g(μR[k]), gR[k]))
                                @test _fs1208_close12(g(μR[k]), gR[k])
                                n_forward += 1
                            end
                        end
                    end
                    # Julia linkinv applied to R's linkfun(mu) returns R's mu
                    μback = DRModels._param_response(fam, p, gR)
                    for k in 1:10
                        push!(fam_diffs, _fs1208_rel(μback[k], μR[k]))
                        @test _fs1208_close12(μback[k], μR[k])
                    end
                end
            end
        end
        # seven location parameters (LogNormal mu is left out, see header) x 10 grid points
        @test n_forward == 70
    end

    @testset "ft_plot_parameter_surface 1: predicted-parameter table and plot data" begin
        fit = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data)
        n = length(grid.x)
        lnk = predict_parameters(fit, grid; type = :link, se = true)
        rsp = predict_parameters(fit, grid; type = :response, se = true)
        inv = Dict(:mu => identity, :sigma => exp)
        for p in (:mu, :sigma)
            ps = String(p)
            η, seη = lnk[p].value, lnk[p].se
            lo_l, hi_l = η .- _FS1208_Z .* seη, η .+ _FS1208_Z .* seη
            lo_r, hi_r = inv[p].(lo_l), inv[p].(hi_l)
            for k in 1:n
                for (a, key) in ((η[k], "link:$ps:estimate:$k"), (seη[k], "link:$ps:std.error:$k"),
                                 (lo_l[k], "link:$ps:conf.low:$k"), (hi_l[k], "link:$ps:conf.high:$k"),
                                 (rsp[p].value[k], "response:$ps:estimate:$k"),
                                 (rsp[p].se[k], "response:$ps:std.error:$k"),
                                 (lo_r[k], "response:$ps:conf.low:$k"), (hi_r[k], "response:$ps:conf.high:$k"),
                                 # ggplot data layer: line x and y, ribbon ymin and ymax
                                 (grid.x[k], "$ps:x:$k"), (rsp[p].value[k], "$ps:y:$k"),
                                 (lo_r[k], "$ps:ymin:$k"), (hi_r[k], "$ps:ymax:$k"))
                    blk = startswith(key, "link") || startswith(key, "response") ? "pp" : "plot"
                    b = rnum(blk, key)
                    push!(pp_diffs, _fs1208_rel6(a, b))
                    @test _fs1208_close(a, b)
                end
            end
        end
    end

    @testset "ft_plot_parameter_surface 2: objective and parameter_surface grid" begin
        fit = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data)
        @test [p for (p, _) in fit.blocks] == [:mu, :sigma]   # theta = (mu, log sigma)
        θ̂ = fit.theta
        nll = fit.nll
        for (a, b) in ((loglik(fit), rnum("surf", "loglik_hat")),
                       (-nll(θ̂), -rnum("surf", "nll_at_hat")),
                       (θ̂[1], rnum("surf", "theta_hat:1")), (θ̂[2], rnum("surf", "theta_hat:2")))
            push!(surf_diffs, _fs1208_rel6(a, b))
            @test _fs1208_close(a, b)
        end
        # (a) explicit grid of absolute points (the values written by make_reference.R)
        ex_mu = [-0.2, 0.2, 0.6]
        ex_ls = [-0.6, -0.2, 0.2]
        for i in 1:3, j in 1:3
            a = -nll([ex_mu[i], ex_ls[j]])
            b = rnum("surf", "explicit:loglik:$i:$j")
            push!(surf_diffs, _fs1208_rel6(a, b))
            @test _fs1208_close(a, b)
        end
        # (b) parameter_surface's own grid against drmTMB's deviance on its grid
        s = parameter_surface(fit, 1, 2; npoints = 5, span = 3.0)
        @test (s.k1, s.k2) == (1, 2)
        @test size(s.z) == (5, 5)
        nllhat = nll(θ̂)
        for i in 1:5
            for (a, b) in ((s.x[i], rnum("surf", "grid:x:$i")), (s.y[i], rnum("surf", "grid:y:$i")))
                push!(surf_diffs, _fs1208_rel6(a, b))
                @test _fs1208_close(a, b)
            end
            for j in 1:5
                a, b = s.z[i, j], rnum("surf", "grid:dev:$i:$j")
                push!(surf_diffs, _fs1208_rel6(a, b))
                @test _fs1208_close(a, b)
                # no nuisance parameter here: z is 2 (nll - nll_hat) at the grid node
                @test s.z[i, j] ≈ 2 * (nll([s.x[i], s.y[j]]) - nllhat) atol = 1e-8
            end
        end
    end

    @test all(isfinite, fam_diffs) && all(isfinite, pp_diffs) && all(isfinite, surf_diffs)
    println("parity_1208_family_surface ft_family max_rel_diff=", maximum(fam_diffs),
            " plot_pred max_rel_diff=", maximum(pp_diffs),
            " surface max_rel_diff=", maximum(surf_diffs))
end
