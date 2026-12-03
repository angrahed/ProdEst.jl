# The user-facing entry point.

"""
    prodest(table, method = OP(); output, free, state, proxy, id, time,
            exit = nothing, controls = nothing, vce = Cluster())

Estimate a production function from a panel of firms. `table` is any Tables.jl table; the other
arguments name its columns. Output and inputs are in logs. `method` is [`OP`](@ref) (Olley and
Pakes), [`LP`](@ref) (Levinsohn and Petrin), [`ACF`](@ref) (Ackerberg, Caves and Frazer) or
[`BB`](@ref) (Blundell and Bond). The first three use a proxy for productivity. `BB` uses lags as
instruments and takes only `output`, `free`, `state`, `id`, `time` and `vce`.

- `output`: log value added, or log gross output when the intermediate input is among `free`.
- `free`: inputs chosen after productivity is observed (labour; materials, for gross output).
- `state`: inputs fixed before it is observed (capital; age). An input that is a linear combination of the
  others and the constant has no coefficient of its own, and is refused.
- `proxy`: the variable that reveals productivity: log investment for `OP`, a log intermediate
  input for `LP`, either for `ACF`. Several may be given. Rows where one is missing or not finite (the log of zero)
  drop out of the first step. Under `ACF` a proxy may also be one of the `free` inputs, which
  gives it a coefficient; see [`ACF`](@ref) for what that needs.
- `id`, `time`: firm and period. Periods are integers and one period apart for consecutive rows.
- `exit`: an indicator of exit, 1 in a firm's last period (see `timing` in [`OP`](@ref)). Giving
  it turns on the correction for attrition.
- `controls`: variables that shift output and enter linearly in every step, such as year dummies.
- `vce`: [`Cluster()`](@ref) for analytic standard errors clustered by firm, or
  [`Bootstrap()`](@ref).

Returns a [`ProductionModel`](@ref), from which [`productivity`](@ref), [`elasticity`](@ref),
[`markups`](@ref) and [`markdowns`](@ref) compute firm-level series, and
[`aggregate_markups`](@ref) and [`compare_markups`](@ref) statistics with standard errors.

# Example
```julia
data = simulate_panel(firms = 500, periods = 10)
vars = (; output = :y, free = :l, state = :k, id = :id, time = :year)
m = prodest(data, OP(); vars..., proxy = :i)        # investment as the proxy
m = prodest(data, LP(); vars..., proxy = :m)        # materials as the proxy
m = prodest(data, ACF(); vars..., proxy = :m)       # labour's coefficient from the last step
m = prodest(data, BB(); vars...)                    # no proxy; a firm effect in productivity
coeftable(m)
ω = productivity(m)
```
"""
function prodest(@nospecialize(table), method::Method = OP(); output, free, state, proxy = nothing, id, time,
                 exit = nothing, controls = nothing, vce::VarianceEstimator = Cluster())
    cols = Tables.columns(table)
    free, state, proxy, controls = symbols(free), symbols(state), symbols(proxy), symbols(controls)
    pb = Problem(Spec(method), cols, Symbol(output), free, state, proxy, Symbol(id), Symbol(time),
                 exit === nothing ? nothing : Symbol(exit), controls)
    f = Fit(pb)
    outcome = estimate!(f, pb, nothing, nothing)
    outcome === estimated || throw(failure(outcome))
    pb.moments && f.chosen == 0 &&
        @warn "The moment conditions have no root from the starting values tried. The estimate minimises their " *
              "criterion instead, and the analytic standard errors do not apply to it."
    roots, responses, chosen = copy(f.roots), copy(f.responses), f.chosen
    # The analytic contributions of the firms are kept whichever variance is reported: the
    # statistics computed from the model afterwards rest on them.
    V, nfirms, Ψ = clustervcov(pb, f)
    failed = 0
    vce isa Bootstrap && ((V, _, _, failed) = bootstrapvcov(pb, f, vce))
    inputs = String.(vcat(free, state))
    names = vcat(inputs, pb.nterm > 0 ? productnames(inputs) : String[], String.(controls))
    return ProductionModel(method, vce, coefficients(pb, f), V, names,
                           String(output), free, state, controls, proxy, pb.attrition,
                           Int(sum(pb.in1)), Int(sum(pb.insel)), length(pb.y2), nfirms, failed, f.Q,
                           series(pb, f)..., copy(f.θ), copy(f.γ), copy(f.markov.c), roots, responses, chosen,
                           inputlevels(pb), nothing, firmcodes(pb.panel), Ψ)
end

# The firm of each input row, 0 for rows left out of the panel.
function firmcodes(panel::Panel)
    out = zeros(Int, panel.ninput)
    out[panel.rows] .= panel.firm
    return out
end

# Blundell and Bond: the dynamic equation by system GMM, then the common factor restrictions.
function prodest(@nospecialize(table), method::BB; output, free = nothing, state = nothing, id, time, proxy = nothing,
                 exit = nothing, controls = nothing, vce::VarianceEstimator = Cluster())
    isempty(symbols(proxy)) || throw(ArgumentError("BB uses no proxy variable"))
    exit === nothing || throw(ArgumentError("BB does not correct for attrition; leave out exit"))
    isempty(symbols(controls)) ||
        throw(ArgumentError("BB takes no controls; timeeffects = true puts a dummy for each period in the equation"))
    cols = Tables.columns(table)
    free, state = symbols(free), symbols(state)
    inputs = vcat(free, state)
    sys = System(method, cols, Symbol(output), free, state, Symbol(id), Symbol(time))
    fit = fitsystem(sys, nothing; tests = true)
    fit === nothing && throw(ArgumentError("the instruments do not identify the dynamic equation: an input may be " *
                                           "collinear with its lag and the period effects, as a firm's age is"))
    θ, V, Q, converged = restrict(sys, fit)
    converged || error("the variance of the dynamic equation's coefficients is singular, so the common factor " *
                       "restrictions cannot be imposed")
    Ψ = influence(sys, fit, θ, V)
    failed = 0
    vce isa Bootstrap && ((V, failed) = bootstrapvcov(sys, vce))
    nx = sys.ninput
    tests = (; common_factor = (; statistic = Q, df = nx, p = chisqccdf(nx, Q)), fit.m1, fit.m2, fit.hansen, fit.sargan,
               fit.levels)
    levels = Int(sum(sys.level))
    dynamic = DynamicEquation(fit.b, fit.V, sys.names, String(output), levels, fit.rank, tests)
    tfp = series(sys, cols, Symbol(output), inputs, θ)
    return ProductionModel(method, vce, θ, V, vcat(String.(inputs), "ρ"), String(output), free, state, Symbol[], Symbol[],
                           false, levels, 0, length(sys.y) - levels, length(sys.firms), failed, Q, tfp, copy(tfp),
                           Float64[], Float64[], [θ[end]], Vector{Float64}[], Vector{Float64}[], 0, zeros(0, 0), dynamic,
                           firmcodes(sys.panel), Ψ)
end

# The variance of (β, ρ) over bootstrap replications of both steps.
function bootstrapvcov(sys::System, vce::Bootstrap)
    V, _, failed = bootstrap(() -> nothing, sys.firms, sys.panel.nfirms, sys.ninput + 1, vce) do out, _, counts
        replicate!(out, sys, counts)
    end
    return V, failed
end

# Productivity and residual output, back in the order of the input rows.
function series(pb::Problem, f::Fit)
    panel = pb.panel
    b = coefficients(pb, f)
    nf, ns, nt = pb.nfree, pb.nstate, pb.nterm
    omega = fill(NaN, panel.ninput)
    ω = f.φ .- pb.Sz * f.markov.β
    omega[panel.rows[pb.zrows]] .= ω
    resid = fill(NaN, panel.ninput)
    r = pb.Y .- pb.F * view(b, 1:nf) .- pb.S * view(b, nf+1:nf+ns)
    nt > 0 && (r .-= pb.T * view(b, nf+ns+1:nf+ns+nt))
    pb.ncontrol > 0 && (r .-= pb.C * view(b, nf+ns+nt+1:length(b)))
    resid[panel.rows] .= r
    return omega, resid
end

# The inputs in the order of the input rows, which a translog model keeps for its elasticities.
function inputlevels(pb::Problem)
    pb.nterm > 0 || return zeros(0, 0)
    out = fill(NaN, pb.panel.ninput, pb.nfree + pb.nstate)
    out[pb.panel.rows, :] .= hcat(pb.F, pb.S)
    return out
end
