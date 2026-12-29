# Whole-fit time of REML relmat models: present engine against the one-decomposition engine (#2065).
# 10 data sets x 5 repeats per size, engines in random order, after a warm-up at the same size of p.
#   julia --project=<env with DRModels> bench/aireml_relmat_speed.jl out.csv
using DRModels, LinearAlgebra, Random, Statistics, Printf
BLAS.set_num_threads(1)
function make(G, m, p, seed)
    rng = MersenneTwister(seed); A = randn(rng, G, 2G); C = A * A' / 2G; s = sqrt.(diag(C)); K = Matrix(Symmetric(C ./ (s * s')))
    id = repeat(1:G, inner = m); n = G * m; X = randn(rng, n, p - 1)
    y = 0.5 .+ X * fill(0.5, p - 1) + 0.8 * (cholesky(Symmetric(K)).L * randn(rng, G))[id] + randn(rng, n)
    return merge((; y, id), NamedTuple(Symbol("x$j") => X[:, j] for j in 1:p-1)), K
end
form(p) = p == 2 ? bf(@formula(y ~ x1 + relmat(1 | id)), @formula(sigma ~ 1)) :
    bf(@formula(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + relmat(1 | id)), @formula(sigma ~ 1))
# With AIREML_DATA set, the data go to that folder for bench/aireml_drmtmb_speed.R.
const DATA = get(ENV, "AIREML_DATA", "")
write_rows(f, rows, head = nothing) = open(io -> (head === nothing || println(io, join(head, ",")); foreach(r -> println(io, join(r, ",")), rows)), joinpath(DATA, f), "w")
function save_data(name, tab, K)
    DATA == "" && return
    write_rows(name * ".csv", zip(tab...), keys(tab)); write_rows(name * "_K.csv", eachrow(K))
end
function fit(tab, K, p, new)
    e = DRModels._REMLEngine(:fast)
    t = @elapsed f = DRModels._with_reml_engine(() -> drm(form(p), Gaussian(); data = tab, K = K, method = :REML, algorithm = new ? :auto : :lbfgs), e)
    new && e.finished !== :decomposed && error("the new engine fell back")
    return t, f
end
rows = String[]; push!(rows, "levels,rows,p,dataset,present_s,new_s,ratio,abs_loglik_gap,max_rel_se_gap,both_converged,new_loglik")
rng = MersenneTwister(1)
for (G, m, p, nd, nr) in ((50, 4, 2, 10, 5), (100, 4, 2, 10, 5), (200, 4, 2, 10, 5), (50, 4, 10, 10, 5), (500, 4, 2, 1, 1))
    for new in (false, true); fit(make(20, 4, p, 1)..., p, new); end
    r = Float64[]
    for k in 1:nd
        tab, K = make(G, m, p, 100G + k); save_data("one_relmat_$(G)_p$(p)_$k", tab, K); T = [Inf, Inf]; F = Any[nothing, nothing]
        for _ in 1:nr, i in shuffle(rng, 1:2)
            t, F[i] = fit(tab, K, p, i == 2); T[i] = min(T[i], t)
        end
        push!(r, T[1] / T[2]); se(f) = sqrt.(diag(f.vcov))
        push!(rows, @sprintf("%d,%d,%d,%d,%.6f,%.6f,%.2f,%.2e,%.2e,%s,%.12f", G, G * m, p, k, T..., r[end], abs(F[1].reml_loglik - F[2].reml_loglik), maximum(abs, se(F[1]) ./ se(F[2]) .- 1), F[1].converged && F[2].converged, F[2].reml_loglik))
    end
    write(ARGS[1], join(rows, "\n") * "\n")
    l = log.(r); lo = nd > 1 ? exp(mean(l) - 2.262 * std(l) / sqrt(nd)) : NaN      # t quantile, 9 df
    @printf("levels %d p %d: geometric mean ratio %.1f, lower 95%% limit %.1f\n", G, p, exp(mean(l)), lo); flush(stdout)
end
