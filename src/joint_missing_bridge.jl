# Primitive transport for the shared joint model. R retains formula preparation;
# only generated design matrices, masks, names and row IDs enter this boundary.
function _joint_bridge_dict(value, label)
    value isa AbstractDict || throw(ArgumentError("joint bridge: $label must be a dictionary"))
    all(k -> k isa Symbol || k isa AbstractString, keys(value)) ||
        throw(ArgumentError("joint bridge: $label keys must be strings or symbols"))
    out = Dict(String(k) => v for (k,v) in value)
    length(out) == length(value) || throw(ArgumentError("joint bridge: duplicate $label keys"))
    return out
end

function _joint_bridge_mask(value, n, label)
    value isa AbstractVector && length(value) == n ||
        throw(ArgumentError("joint bridge: $label has wrong length"))
    all(v -> v isa Bool || (v isa Integer && v in (0,1)), value) ||
        throw(ArgumentError("joint bridge: $label must contain nonmissing Boolean values"))
    return Bool.(value)
end

_joint_bridge_string(value) = value isa AbstractString && !isempty(value) && !occursin('\0',value)

function _joint_bridge_names(value, n, label)
    names = value isa AbstractString ? [String(value)] :
        value isa AbstractVector && all(v -> v isa AbstractString, value) ? String.(value) :
        throw(ArgumentError("joint bridge: $label must contain strings"))
    length(names) == n && all(_joint_bridge_string, names) && allunique(names) ||
        throw(ArgumentError("joint bridge: $label has invalid or duplicate names"))
    return names
end

# A finite Real can overflow when narrowed to the engine's Float64 storage.
# Check the converted value as well, before it reaches a design or likelihood.
function _joint_bridge_number(value, label)
    value isa Real && isfinite(value) ||
        throw(ArgumentError("joint bridge: $label must contain finite numbers"))
    number = try
        Float64(value)
    catch err
        err isa InterruptException && rethrow()
        throw(ArgumentError("joint bridge: $label cannot be represented as Float64"))
    end
    isfinite(number) || throw(ArgumentError("joint bridge: $label exceeds Float64 range"))
    return number
end

function _joint_bridge_design(value, n, label)
    value isa AbstractMatrix && size(value,1) == n ||
        throw(ArgumentError("joint bridge: $label must be a matrix with $n rows"))
    result = Matrix{Float64}(undef,size(value))
    for (i,v) in enumerate(value)
        result[i] = _joint_bridge_number(v,label)
    end
    return result
end

function _joint_bridge_rows(value, n)
    n > 0 || throw(ArgumentError("joint bridge: empty payload"))
    value isa AbstractVector && length(value) == n ||
        throw(ArgumentError("joint bridge: original_row must have one ID per row"))
    rows = Vector{Int}(undef,n)
    for (i,v) in enumerate(value)
        v isa Real && !(v isa Bool) && isfinite(v) && isinteger(v) && 1 <= v <= typemax(Int) ||
            throw(ArgumentError("joint bridge: original_row must contain positive integer IDs"))
        rows[i] = Int(v)
    end
    allunique(rows) || throw(ArgumentError("joint bridge: duplicate original_row IDs"))
    return rows
end

function _joint_bridge_tolerance(value)
    options = _joint_bridge_dict(value,"options")
    all(==("g_tol"),keys(options)) || throw(ArgumentError("joint bridge: unsupported options"))
    raw = get(options,"g_tol",1e-8)
    raw isa Bool && throw(ArgumentError("joint bridge: invalid gradient tolerance"))
    g_tol = _joint_bridge_number(raw,"g_tol")
    g_tol > 0 || throw(ArgumentError("joint bridge: invalid gradient tolerance"))
    return g_tol
end

function _prepare_joint_bridge(payload)
    d = _joint_bridge_dict(payload,"payload")
    schema = get(d,"schema",nothing)
    schema isa AbstractString || throw(ArgumentError("joint bridge: unknown schema"))
    schema == "joint_missing_two_gaussian_v1" && return _prepare_two_joint_bridge(d)
    schema == "joint_missing_finite_v1" && return _prepare_finite_joint_bridge(d)
    required = Set(["schema","predictor","variable","y","x","observed_y","observed_x",
        "X_mu","X_sigma","X_predictor","mu_col","mu_names","sigma_names","predictor_names","original_row","options"])
    Set(keys(d)) == required || throw(ArgumentError("joint bridge: payload fields differ from joint_missing_v1"))
    schema == "joint_missing_v1" || throw(ArgumentError("joint bridge: unknown schema"))
    d["predictor"] isa AbstractString && d["predictor"] in ("gaussian","bernoulli") ||
        throw(ArgumentError("joint bridge: predictor family not admitted"))
    variable = d["variable"]
    _joint_bridge_string(variable) || throw(ArgumentError("joint bridge: invalid variable name"))
    y,x = d["y"],d["x"]
    y isa AbstractVector && x isa AbstractVector && length(y)==length(x) ||
        throw(ArgumentError("joint bridge: x and y must be equal-length vectors"))
    n=length(y);original_row=_joint_bridge_rows(d["original_row"],n)
    oy=_joint_bridge_mask(d["observed_y"],n,"observed_y");ox=_joint_bridge_mask(d["observed_x"],n,"observed_x")
    response=[oy[i] ? _joint_bridge_number(y[i],"observed y") : missing for i in 1:n]
    predictor=[ox[i] ? _joint_bridge_number(x[i],"observed x") : missing for i in 1:n]
    if d["predictor"] == "bernoulli"
        all(i -> !ox[i] || x[i] in (0,1),1:n) ||
            throw(ArgumentError("joint bridge: observed Bernoulli predictors must be zero or one"))
    end
    Xmu=_joint_bridge_design(d["X_mu"],n,"X_mu")
    Xsigma=_joint_bridge_design(d["X_sigma"],n,"X_sigma")
    Xpredictor=_joint_bridge_design(d["X_predictor"],n,"X_predictor")
    k=size(Xmu,2);col=d["mu_col"]
    col isa Integer && !(col isa Bool) && 1<=col<=k || throw(ArgumentError("joint bridge: invalid mi column"))
    col=Int(col)
    all(i -> !ox[i] || isapprox(Xmu[i,col],predictor[i];rtol=1e-12,atol=1e-12),1:n) ||
        throw(ArgumentError("joint bridge: observed predictor and marked design column disagree"))
    mu_names=_joint_bridge_names(d["mu_names"],k,"mu_names")
    sigma_names=_joint_bridge_names(d["sigma_names"],size(Xsigma,2),"sigma_names")
    predictor_names=_joint_bridge_names(d["predictor_names"],size(Xpredictor,2),"predictor_names")
    g_tol=_joint_bridge_tolerance(d["options"])
    fixed=setdiff(collect(1:k),[col])
    model=prepared_joint_model(response,predictor,Xmu[:,fixed],Xsigma,Xpredictor;
        predictor=Symbol(d["predictor"]),mu_names=mu_names[fixed],sigma_names=sigma_names,
        predictor_names=predictor_names,original_row=original_row)
    # The prepared engine appends the missing-predictor slope. Restore native
    # R model-matrix order for *both* theta and covariance before transport.
    mean_permutation=[j==col ? k : j<col ? j : j-1 for j in 1:k]
    permutation=vcat(mean_permutation,collect((k+1):_joint_ntheta(model)))
    return (;model,permutation,mu_names,sigma_names,predictor_names,variable=String(variable),g_tol)
end

"""
    drm_bridge_joint(payload)

Fit the shared prepared Gaussian-response joint likelihood from a versioned
primitive payload. R owns formula parsing and exogenous-design validation.
Observation masks, not working placeholder values, identify missing data.
The result retains native design-column order, raw covariance coordinates,
original row IDs and conditional imputation uncertainty. This internal bridge
does not add new family, weighting, REML, profile or bootstrap admissions.
"""
function drm_bridge_joint(payload)
    prepared=_prepare_joint_bridge(payload)
    prepared.model isa PreparedTwoJointGaussianModel && return _fit_two_joint_bridge(prepared)
    prepared.model isa PreparedFiniteJointModel && return _fit_finite_joint_bridge(prepared)
    fit=fit_prepared_joint(prepared.model;g_tol=prepared.g_tol)
    out=_bridge_flatten(fit.fit;family="gaussian")
    k=length(prepared.mu_names);r=length(prepared.sigma_names);q=length(prepared.predictor_names)
    blocks=vcat(fill("mu",k),fill("sigma",r),fill("mi_"*prepared.variable,q))
    terms=vcat(prepared.mu_names,prepared.sigma_names,prepared.predictor_names)
    if prepared.model.predictor===:gaussian
        push!(blocks,"logsd_mi_"*prepared.variable);push!(terms,"log_sd")
    end
    names=blocks.*"_".*terms
    values=fit.fit.theta[prepared.permutation]
    out["schema"]="joint_missing_result_v1"
    out["coef_names"]=names;out["coefficients"]=values;out["coef"]=Dict(names .=> values)
    out["vcov"]=fit.fit.vcov[prepared.permutation,prepared.permutation];out["vcov_names"]=names
    out["coefficient_blocks"]=blocks;out["coefficient_terms"]=terms
    out["optimizer_status"]=String(fit.metadata.optimizer_status)
    out["covariance_status"]=String(fit.metadata.covariance_status)
    table=_imputed_joint(fit,Symbol(prepared.variable);rows=:all)
    imputation=Dict{String,Any}(String(key)=>collect(value) for (key,value) in pairs(table))
    imputation["std_error"]=[ismissing(v) ? NaN : v for v in table.std_error]
    imputation["se_available"]=.!ismissing.(table.std_error)
    out["imputation"]=imputation
    out["original_row"]=copy(prepared.model.original_row)
    out["observed_y"]=copy(prepared.model.observed_y)
    out["observed_x"]=copy(prepared.model.observed_x)
    return out
end

# The two-predictor schema keeps all predictor-indexed fields in explicit order.
# It is separate from v1 so old callers cannot silently misread matrices as vectors.
function _prepare_two_joint_bridge(d)
    required = Set(["schema","predictor","variable","y","x","observed_y","observed_x",
        "X_mu","X_sigma","X_predictor","mu_col","mu_names","sigma_names","predictor_names","original_row","options"])
    Set(keys(d)) == required || throw(ArgumentError("joint bridge: payload fields differ from joint_missing_two_gaussian_v1"))
    d["schema"] isa AbstractString && d["schema"] == "joint_missing_two_gaussian_v1" ||
        throw(ArgumentError("joint bridge: unknown two-predictor schema"))
    d["predictor"] isa AbstractString && d["predictor"] == "gaussian" ||
        throw(ArgumentError("joint bridge: two predictors require Gaussian families"))
    variables = _joint_bridge_names(d["variable"],2,"variable")
    y,x = d["y"],d["x"]
    y isa AbstractVector || throw(ArgumentError("joint bridge: y must be a vector"))
    n=length(y);original_row=_joint_bridge_rows(d["original_row"],n)
    x isa AbstractMatrix && size(x)==(n,2) || throw(ArgumentError("joint bridge: x must be n by 2"))
    ox=d["observed_x"]
    ox isa AbstractMatrix && size(ox)==(n,2) || throw(ArgumentError("joint bridge: observed_x must be n by 2"))
    observed_x=(_joint_bridge_mask(ox[:,1],n,"observed_x[1]"),_joint_bridge_mask(ox[:,2],n,"observed_x[2]"))
    oy=_joint_bridge_mask(d["observed_y"],n,"observed_y")
    response=[oy[i] ? _joint_bridge_number(y[i],"observed y") : missing for i in 1:n]
    predictor=[observed_x[j][i] ? _joint_bridge_number(x[i,j],"observed x") : missing for i in 1:n,j in 1:2]
    xp=d["X_predictor"]
    (xp isa Tuple || xp isa AbstractVector) && length(xp)==2 ||
        throw(ArgumentError("joint bridge: X_predictor must contain two design matrices"))
    Xmu=_joint_bridge_design(d["X_mu"],n,"X_mu")
    Xsigma=_joint_bridge_design(d["X_sigma"],n,"X_sigma")
    Xp1=_joint_bridge_design(xp[1],n,"X_predictor[1]")
    Xp2=_joint_bridge_design(xp[2],n,"X_predictor[2]")
    k=size(Xmu,2);cols=d["mu_col"]
    cols isa AbstractVector && length(cols)==2 &&
        all(c -> c isa Integer && !(c isa Bool) && 1<=c<=k,cols) && allunique(cols) ||
        throw(ArgumentError("joint bridge: mu_col must contain two distinct integer columns"))
    cols=Int.(cols)
    for j in 1:2
        all(i -> !observed_x[j][i] || isapprox(Xmu[i,cols[j]],predictor[i,j];rtol=1e-12,atol=1e-12),1:n) ||
            throw(ArgumentError("joint bridge: observed predictor and marked design column disagree"))
    end
    mu_names=_joint_bridge_names(d["mu_names"],k,"mu_names")
    sigma_names=_joint_bridge_names(d["sigma_names"],size(Xsigma,2),"sigma_names")
    pn=d["predictor_names"]
    (pn isa Tuple || pn isa AbstractVector) && length(pn)==2 ||
        throw(ArgumentError("joint bridge: predictor_names must contain two name vectors"))
    predictor_names=(_joint_bridge_names(pn[1],size(Xp1,2),"predictor_names[1]"),
        _joint_bridge_names(pn[2],size(Xp2,2),"predictor_names[2]"))
    g_tol=_joint_bridge_tolerance(d["options"])
    fixed=setdiff(collect(1:k),cols)
    model=prepared_joint_model(response,predictor,Xmu[:,fixed],Xsigma,(Xp1,Xp2);
        predictor_variables=Tuple(Symbol.(variables)),mu_names=mu_names[fixed],sigma_names=sigma_names,
        predictor_names=predictor_names,original_row=original_row)
    # Prepared mean order is fixed columns followed by the two predictor slopes.
    # invperm restores the caller's entire design, including non-monotonic mi_col.
    permutation=vcat(invperm(vcat(fixed,cols)),collect((k+1):_two_joint_ntheta(model)))
    return (;model,permutation,mu_names,sigma_names,predictor_names,variable=variables,g_tol)
end

function _fit_two_joint_bridge(prepared)
    fit=fit_prepared_joint(prepared.model;g_tol=prepared.g_tol)
    out=_bridge_flatten(fit.fit;family="gaussian")
    blocks=vcat(fill("mu",length(prepared.mu_names)),fill("sigma",length(prepared.sigma_names)))
    terms=vcat(prepared.mu_names,prepared.sigma_names)
    for j in 1:2
        append!(blocks,fill("mi_"*prepared.variable[j],length(prepared.predictor_names[j])))
        append!(terms,prepared.predictor_names[j])
        push!(blocks,"logsd_mi_"*prepared.variable[j]);push!(terms,"log_sd")
    end
    names=blocks.*"_".*terms
    allunique(names) || throw(ArgumentError("joint bridge: generated coefficient names are ambiguous"))
    values=fit.fit.theta[prepared.permutation]
    out["schema"]="joint_missing_two_gaussian_result_v1"
    out["coef_names"]=names;out["coefficients"]=values;out["coef"]=Dict(names .=> values)
    out["vcov"]=fit.fit.vcov[prepared.permutation,prepared.permutation];out["vcov_names"]=names
    out["coefficient_blocks"]=blocks;out["coefficient_terms"]=terms
    out["optimizer_status"]=String(fit.metadata.optimizer_status)
    out["covariance_status"]=String(fit.metadata.covariance_status)
    imputation=Dict{String,Any}()
    for variable in prepared.variable
        table=imputed(fit;variable=variable,rows=:all)
        columns=Dict{String,Any}(String(key)=>collect(value) for (key,value) in pairs(table))
        columns["std_error"]=[ismissing(v) ? NaN : v for v in table.std_error]
        columns["se_available"]=.!ismissing.(table.std_error)
        imputation[variable]=columns
    end
    out["imputation"]=imputation
    out["original_row"]=copy(prepared.model.original_row)
    out["observed_y"]=copy(prepared.model.observed_y)
    out["observed_x"]=hcat(prepared.model.observed_x...)
    out["conditional_covariance"]=copy(fit.metadata.conditional_covariance)
    return out
end
