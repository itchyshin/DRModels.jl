# Generic Julia row driver: julia --project=<DRModels.jl> run_row.jl <rows.tsv> <row_id> <outdir> <datadir>
using DRModels, LinearAlgebra, Statistics, Random, SparseArrays
rowsf, id, outdir, datadir = ARGS[1], ARGS[2], ARGS[3], ARGS[4]
L = readlines(rowsf); hdr = split(L[1], '\t'); row = nothing
for l in L[2:end]
    f = split(l, '\t'; keepempty = true); f[1] == id && (global row = Dict(hdr[i] => (i <= length(f) ? String(f[i]) : "") for i in eachindex(hdr)))
end
io = open(joinpath(outdir, id * ".J.tsv"), "w")
emit(args...) = (println(io, join(string.(args), '\t')); flush(io))
cl(x) = replace(String(x), r"[\t\n\r]+" => " ")
function done(status, msg = "")
    emit("status", status, cl(first(msg, 600))); close(io); exit(0)
end
(row === nothing) && done("NOROW", id)
(row["jl_code"] in ("", "NA")) && done("NOCODE", "no Julia call for this row")
function rdcsv(path)
    Ls = readlines(path); hd = split(Ls[1], ','); rs = [split(l, ','; keepempty = true) for l in Ls[2:end]]
    cols = Pair{Symbol,Any}[]
    for (j, h) in enumerate(hd)
        v = String[r[j] for r in rs]
        if all(s -> s == "NA" || tryparse(Int, s) !== nothing, v) && !any(==("NA"), v)
            push!(cols, Symbol(h) => parse.(Int, v))
        elseif all(s -> s == "NA" || tryparse(Float64, s) !== nothing, v)
            push!(cols, Symbol(h) => Float64[s == "NA" ? NaN : parse(Float64, s) for s in v])
        else
            push!(cols, Symbol(h) => v)
        end
    end
    (; cols...)
end
d = (row["data"] in ("", "none")) ? nothing : rdcsv(joinpath(datadir, row["data"] * ".csv"))
nd = rdcsv(joinpath(datadir, "newdata.csv"))
tree = strip(read(joinpath(datadir, "tree.nwk"), String))
Kl = readlines(joinpath(datadir, "K.csv")); Kmat = Matrix{Float64}(reduce(hcat, [parse.(Float64, split(l, ',')[2:end]) for l in Kl[2:end]])')
A = Kmat
cl_ = readlines(joinpath(datadir, "coords.csv")); coords = Matrix{Float64}(reduce(hcat, [parse.(Float64, split(l, ',')[2:3]) for l in cl_[2:end]])')
global fit = nothing; global OUT = nothing
t0 = time()
msg = nothing
try
    Core.eval(Main, Meta.parse("begin\n" * row["jl_code"] * "\nend"))
catch e
    global msg = sprint(showerror, e)
end
emit("runtime", time() - t0)
(msg !== nothing) && done("ERROR", msg)
fit = Main.fit; OUT = Main.OUT
if fit !== nothing && row["kind"] == "fit"
    try
        nm = String[]; for (blk, ns) in fit.coefnames, n in ns; push!(nm, string(blk) * ":" * n); end
        co = coef(fit); se = try stderror(fit) catch; fill(NaN, length(co)) end
        for i in eachindex(co); emit("coef", i <= length(nm) ? nm[i] : "p$i", co[i], i <= length(se) ? se[i] : NaN); end
    catch e; emit("warn", "coef extraction: " * cl(sprint(showerror, e))); end
    try
        rs = re_sd(fit)
        for (k, v) in rs; emit("resd", string(k), join(vec(v), ";")); end
    catch e; end
    try emit("loglik", loglik(fit)) catch; end
    try emit("marginal", string(fit.marginal)) catch; end
    # phylo SD scale: non-Gaussian / non-ultrametric phylo routes report the raw branch-length SD
    # (:covariance); drmTMB reports the tip-correlation SD = raw * sqrt(tree height). Emit the factor
    # so compare.py puts both sides on drmTMB's scale (documented in `re_sd` `scale = :drmtmb`, #732).
    try
        if occursin("phylo(", row["jl_code"]) && fit.phylo_scale === :covariance
            emit("phylo_sd_factor", sqrt(phylo_tree_height(augmented_phy(tree))))
        end
    catch; end
    try emit("converged", string(is_converged(fit))) catch; end
    try emit("nobs", nobs(fit)) catch; end
end
function emitval(nm, v)
    if v isa AbstractString || v isa Symbol; emit("txt", nm, cl(string(v))); return; end
    if v isa Union{NamedTuple,AbstractDict}
        for (k, x) in pairs(v); emitval(nm * "." * string(k), x); end; return
    end
    v isa Bool && (v = Float64(v))
    vv = try vec(collect(Float64.(v))) catch; (emit("txt", nm, cl(string(v))); return) end
    if length(vv) == 1; emit("val", nm, vv[1]) else for i in eachindex(vv); emit("val", "$(nm)[$i]", vv[i]); end end
end
if OUT !== nothing
    for (k, v) in pairs(OUT); emitval(string(k), v); end
end
done("ok")
