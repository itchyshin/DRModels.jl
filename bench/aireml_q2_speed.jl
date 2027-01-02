# Whole-fit time of REML models with two responses and one shared phylogenetic or relatedness effect:
# L-BFGS against the AI-REML loop, with ML as a separate timing control (#2065). 10 data sets x 5 repeats per size;
# engines in random order, after a warm-up at the same number of coefficients.
#   julia --project=<env with DRModels> bench/aireml_q2_speed.jl out.csv kind levels rows_per_level [--smoke]
using DRModels, LinearAlgebra, Random, Statistics
include("aireml_parity.jl")
const D = DRModels
function make(kind, G, m, seed)
    rng = MersenneTwister(seed); g = repeat(1:G, inner = m); n = G * m; x = randn(rng, n)
    if kind == "phylo"
        phy = random_balanced_tree(G; branch_length = 1 / log2(G)); Q, leaf, N = D.augmented_tree_precision(phy)
        Z = randn(rng, N, 2); F = cholesky(Symmetric(Q)); U = (F.UP \ Z)[leaf, :]; id = phy.leaf_names[g]; extra = (; tree = phy)
    else
        A = randn(rng, G, 2G); C = A * A' / 2G; s = sqrt.(diag(C)); K = Matrix(Symmetric(C ./ (s * s')))
        U = cholesky(Symmetric(K)).L * randn(rng, G, 2); id = g; extra = (; K = K)
    end
    Y = [0.5 .+ 0.3x -0.2 .+ 0.4x] + (U * [0.8 0.3; 0.0 0.6])[g, :] + randn(rng, n, 2) * [0.7 0.2; 0.0 0.6]
    return (; y1 = Y[:, 1], y2 = Y[:, 2], x, id), extra
end
forms = Dict("phylo" => (@formula(y1 ~ x + phylo(1 | id)), @formula(y2 ~ x + phylo(1 | id))),
             "relmat" => (@formula(y1 ~ x + relmat(1 | id)), @formula(y2 ~ x + relmat(1 | id))))
function q2_fit((tab, extra), kind)
    f1, f2 = forms[kind]
    form = bf(mu1 = f1, mu2 = f2, sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    return (method, algorithm) -> drm(form, Gaussian(); data = tab, method, algorithm, extra...)
end
# With AIREML_DATA set, the data go to that folder for bench/aireml_drmtmb_speed.R.
const DATA = get(ENV, "AIREML_DATA", "")
write_rows(f, rows, head = nothing) = open(io -> (head === nothing || println(io, join(head, ",")); foreach(r -> println(io, join(r, ",")), rows)), joinpath(DATA, f), "w")
function newick(phy)                              # an edge of length b is the entry -1/b of Q_topology
    Q = phy.Q_topology; name = Dict(zip(phy.leaf_indices, phy.leaf_names))
    function go(v, from)
        kids = [u for u in findall(!iszero, Q[:, v]) if u != v && u != from]
        body = isempty(kids) ? name[v] : "(" * join((go(u, v) for u in kids), ",") * ")"
        return from == 0 ? body : body * ":" * string(-1 / Q[v, from])
    end
    return go(phy.root_index, 0) * ";"
end
function save_data(name, tab, extra)
    DATA == "" && return
    write_rows(name * ".csv", zip(tab...), keys(tab))
    haskey(extra, :tree) ? write(joinpath(DATA, name * ".nwk"), newick(extra.tree)) : write_rows(name * "_K.csv", eachrow(extra.K))
end
function run_q2(args)
    BLAS.set_num_threads(1)
    out, kind, G, m = args[1], args[2], parse(Int, args[3]), parse(Int, args[4])
    haskey(forms, kind) || error("kind must be phylo or relmat")
    isempty(DATA) || mkpath(DATA)
    nd, nr = "--smoke" in args ? (1, 2) : (10, 5)
    rng = MersenneTwister(1)
    warm = make(kind, 16, 4, 1)
    paired_trials(q2_fit(warm, kind), :aireml, 1, rng)
    rows = ["kind,levels,rows,dataset,present_s,new_s,ratio,loglik_new_minus_present,max_rel_se_gap,finished,present_converged,new_converged,new_loglik,max_abs_theta_gap,ml_s,ml_loglik,ml_converged,present_rep,new_rep,ml_rep"]
    r = Float64[]
    for k in 1:nd
        d = make(kind, G, m, 100G + k)
        name = "two_$(kind)_$(G)_$k"
        save_data(name, d...)
        result = paired_trials(q2_fit(d, kind), :aireml, nr, rng)
        (; a, b, ml, ratio, ll_gap, theta_gap, se_gap) = result
        isempty(DATA) || save_parameters(joinpath(DATA, name * "_julia.csv"), result, ["x"], true)
        push!(r, ratio)
        push!(rows, join((kind, G, G*m, k, a.total, b.total, ratio, ll_gap, se_gap, b.engine,
            a.fit.converged, b.fit.converged, b.fit.reml_loglik, theta_gap, ml.total,
            loglikelihood(ml.fit), ml.fit.converged, a.rep, b.rep, ml.rep), ","))
        write(out, join(rows, "\n") * "\n")
    end
    report_ratios(r)
end

abspath(PROGRAM_FILE) == (@__FILE__) && run_q2(ARGS)
