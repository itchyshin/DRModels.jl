# Whole-fit time of REML relmat models: L-BFGS and one decomposition, plus an ML timing control (#2065).
# 10 data sets x 5 repeats per size, engines in random order, after a warm-up at the same size of p.
#   julia --project=<env with DRModels> bench/aireml_relmat_speed.jl out.csv [--smoke]
using DRModels, LinearAlgebra, Random, Statistics
include("aireml_parity.jl")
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
isempty(DATA) || mkpath(DATA)
write_rows(f, rows, head = nothing) = open(io -> (head === nothing || println(io, join(head, ",")); foreach(r -> println(io, join(r, ",")), rows)), joinpath(DATA, f), "w")
function save_data(name, tab, K)
    DATA == "" && return
    write_rows(name * ".csv", zip(tab...), keys(tab)); write_rows(name * "_K.csv", eachrow(K))
end
function run_trials(tab, K, p, repeats, rng)
    f = form(p)
    paired_trials(:decomposed, repeats, rng) do method, algorithm
        drm(f, Gaussian(); data=tab, K, method, algorithm)
    end
end
rows = ["levels,rows,p,dataset,present_s,new_s,ratio,abs_loglik_gap,max_rel_se_gap,both_converged,new_loglik,finished,max_abs_theta_gap,ml_s,ml_loglik,ml_converged,present_rep,new_rep,ml_rep"]
rng = MersenneTwister(1)
cases = "--smoke" in ARGS ? ((20, 4, 2, 1, 2), (20, 4, 10, 1, 2)) :
    ((50, 4, 2, 10, 5), (100, 4, 2, 10, 5), (200, 4, 2, 10, 5), (50, 4, 10, 10, 5), (500, 4, 2, 1, 1))
for (G, m, p, nd, nr) in cases
    run_trials(make(20, 4, p, 1)..., p, 1, rng)
    r = Float64[]
    for k in 1:nd
        tab, K = make(G, m, p, 100G + k)
        name = "one_relmat_$(G)_p$(p)_$k"
        save_data(name, tab, K)
        result = run_trials(tab, K, p, nr, rng)
        (; a, b, ml, ratio, ll_gap, theta_gap, se_gap) = result
        isempty(DATA) || save_parameters(joinpath(DATA, name * "_julia.csv"), result,
                                         ["x$j" for j in 1:p-1], false)
        push!(r, ratio)
        push!(rows, join((G, G*m, p, k, a.total, b.total, ratio, abs(ll_gap), se_gap,
            a.fit.converged && b.fit.converged, b.fit.reml_loglik, b.engine, theta_gap,
            ml.total, loglikelihood(ml.fit), ml.fit.converged, a.rep, b.rep, ml.rep), ","))
    end
    write(ARGS[1], join(rows, "\n") * "\n")
    print("levels $G p $p: ")
    report_ratios(r)
end
