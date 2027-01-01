# Default REML engine against `algorithm = :lbfgs` on random designs.
# julia bench/aireml_random_designs.jl <first seed> <last seed> <out.csv>
# `best_loglik` (two responses only) is the highest value known: both fits and the loop from 12 further random
# starts. `signal` is the smaller true share of variance due to the group effect.
using DRModels, LinearAlgebra, Random, Printf
BLAS.set_num_threads(1)
function design(seed)
    rng = MersenneTwister(seed); q = rand(rng, 1:2); small = rand(rng) < 0.3
    kind = rand(rng, q == 1 ? (:relmat, :animal, :spatial) : (:phylo, :relmat, :animal, :spatial))
    G = small ? rand(rng, 5:12) : rand(rng, 13:60); m = small ? rand(rng, 1:3) : rand(rng, 2:5); id = repeat(1:G, m)
    small || (keep = sort(union(1:G, findall(<(0.85), rand(rng, length(id))))); id = id[keep])     # unbalanced
    phy = nothing; xy = nothing
    K = if kind === :phylo
        G = 2^rand(rng, small ? (3:3) : (4:5)); id = repeat(1:G, m); phy = random_balanced_tree(G; branch_length = 1 / log2(G))
        Q, leaf, _ = DRModels.augmented_tree_precision(phy); inv(Matrix(Q))[leaf, leaf]
    elseif kind === :spatial
        xy = randn(rng, G, 2); DRModels._gaussian_spatial_sd_kernel(xy, G, :id)
    else
        A = randn(rng, G, rand(rng, (3, G, 3G))); C = A * A' + 1e-3I; s = sqrt.(diag(C)); C ./ (s * s')
    end
    n = length(id); x = randn(rng, n); L = [exp(randn(rng) - 0.5) 0; 0.7randn(rng) exp(randn(rng) - 1)]
    rand(rng) < 0.15 && (L[1, 1] = 0.0)                                  # no group effect on the first response
    D = [1 randn(rng); 0 0.6]; scale = rand(rng) < 0.2 ? 10.0^rand(rng, -3:3) : 1.0
    Y = scale .* ([0.4 .+ 0.3x -0.2 .+ 0.5x] + (cholesky(Symmetric(Matrix(K))).L * randn(rng, G, 2) * L')[id, :] + randn(rng, n, 2) * D)
    lab = kind === :phylo ? phy.leaf_names[id] : id
    kw = kind === :phylo ? (; tree = phy) : kind === :relmat ? (; K = Matrix(Symmetric(K))) : kind === :animal ? (; A = Matrix(Symmetric(K))) : (; coords = xy)
    share = [(L * L')[j, j] / ((L * L')[j, j] + (D' * D)[j, j]) for j in 1:q]
    return (; q, kind, G, n, signal = minimum(share), tab = (; y1 = Y[:, 1], y2 = Y[:, 2], x, id = lab), kw)
end
form1 = Dict(:relmat => @formula(y1 ~ x + relmat(1 | id)), :animal => @formula(y1 ~ x + animal(1 | id)),
             :spatial => @formula(y1 ~ x + spatial(1 | id)), :phylo => @formula(y1 ~ x + phylo(1 | id)))
form2 = Dict(:relmat => @formula(y2 ~ x + relmat(1 | id)), :animal => @formula(y2 ~ x + animal(1 | id)),
             :spatial => @formula(y2 ~ x + spatial(1 | id)), :phylo => @formula(y2 ~ x + phylo(1 | id)))
function fit(d, algorithm)
    form = d.q == 1 ? bf(form1[d.kind], @formula(sigma ~ 1)) : bf(mu1 = form1[d.kind], mu2 = form2[d.kind],
        sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    e = DRModels._REMLEngine(:fast)
    t = @elapsed f = try
        DRModels._with_reml_engine(() -> drm(form, Gaussian(); data = d.tab, method = :REML, algorithm, d.kw...), e)
    catch err
        err isa InterruptException && rethrow(); first(sprint(showerror, err), 80)
    end
    return f, t, e.finished
end
function best(d, fits)
    fits = [f for f in fits if !(f isa String)]; top = maximum((f.reml_loglik for f in fits if isfinite(f.reml_loglik)); init = -Inf)
    (d.q == 1 || isempty(fits)) && return NaN
    re = fits[1].ranef; X = [ones(d.n) d.tab.x]; Y = [d.tab.y1 d.tab.y2]; r = Y - X * (X \ Y); s = [norm(r[:, j]) / sqrt(d.n) for j in 1:2]
    p = DRModels._aireml_problem(re.Q_cond, re.prob.leaf_node, Y ./ s', X); shift = -(d.n - 2) * sum(log, s); rng = MersenneTwister(7)
    for _ in 1:12
        o = DRModels._aireml_search(p, 1.2 .* randn(rng, 6); lo = [-14.0, -Inf, -14.0, -Inf, -Inf, -7.5], hi = [Inf, Inf, Inf, Inf, Inf, 7.5])
        o.state === nothing || (top = max(top, shift - o.state.nll))
    end
    return top
end
val(f) = f isa String ? NaN : f.reml_loglik
ok(f) = !(f isa String) && f.converged
open(ARGS[3], "w") do io
    println(io, "seed,q,kind,levels,rows,new_loglik,lbfgs_loglik,new_converged,lbfgs_converged,engine,new_s,lbfgs_s,signal,best_loglik,new_error,lbfgs_error")
    for seed in parse(Int, ARGS[1]):parse(Int, ARGS[2])
        d = design(seed); a, ta, eng = fit(d, :auto); b, tb, _ = fit(d, :lbfgs)
        msg(f) = f isa String ? replace(f, r"[,\n\"]" => " ") : ""
        @printf(io, "%d,%d,%s,%d,%d,%.10f,%.10f,%s,%s,%s,%.4f,%.4f,%.3f,%.10f,%s,%s\n", seed, d.q, d.kind, d.G, d.n, val(a), val(b), ok(a), ok(b), eng, ta, tb, d.signal, best(d, (a, b)), msg(a), msg(b)); flush(io)
    end
end
