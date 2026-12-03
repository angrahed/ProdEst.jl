# Output elasticities, markups after De Loecker and Warzynski (2012), and what is built on them:
# markdowns, aggregate markups and their decomposition, and the comparison of two inputs' markups.

# Place of `input` among the free inputs and states, which is also the place of its coefficient.
function inputindex(m::ProductionModel, input)
    name = Symbol(input)
    j = findfirst(==(name), vcat(m.free, m.state))
    j === nothing &&
        throw(ArgumentError(":$name is not an input of this model; its inputs are $(join(vcat(m.free, m.state), ", "))"))
    return j
end

# The same for an input that must be free, as the first-order condition behind a markup requires.
function freeindex(m::ProductionModel, input)
    j = inputindex(m, input)
    j <= length(m.free) ||
        throw(ArgumentError("a markup needs a freely adjusted input; :$input is not among the free inputs " *
                            "$(join(m.free, ", "))"))
    return j
end

# The elasticity of input j by input row, NaN where an input it depends on is missing.
function elasticities(m::ProductionModel, j::Int)
    θ = fill(m.coef[j], length(m.omega))
    istranslog(m.method) || return θ
    X = m.inputs
    nx = size(X, 2)
    for k in 1:nx
        b = (k == j ? 2 : 1) * m.coef[nx+productindex(j, k, nx)]
        @views @. θ += b * X[:, k]
    end
    return θ
end

# Add `scale` times the derivative, in the coefficients, of row i's elasticity of input j to `g`.
function addgradient!(g::AbstractVector{Float64}, m::ProductionModel, j::Int, i::Int, scale::Float64)
    g[j] += scale
    istranslog(m.method) || return g
    X = m.inputs
    nx = size(X, 2)
    @inbounds for k in 1:nx
        g[nx+productindex(j, k, nx)] += scale * (k == j ? 2 : 1) * X[i, k]
    end
    return g
end

# Derivative, in the coefficients, of the mean elasticity of input j over rows with every input observed.
function meangradient(m::ProductionModel, j::Int)
    g = zeros(length(m.coef))
    g[j] = 1.0
    istranslog(m.method) || return g
    X = m.inputs
    nx = size(X, 2)
    rows = [i for i in axes(X, 1) if rowsfinite(X, i)]
    for k in 1:nx
        g[nx+productindex(j, k, nx)] = (k == j ? 2 : 1) * sum(view(X, rows, k)) / length(rows)
    end
    return g
end

"""
A firm-level series `value` that depends on the coefficients through the elasticities of the
inputs `inputs`: `slopes[i, k]` is the derivative of row i's value in its elasticity of the k-th
of them. Rows where the series is undefined hold NaN.
"""
struct Series
    value::Vector{Float64}
    inputs::Vector{Int}
    slopes::Matrix{Float64}
end

# The derivative of row i's value in the coefficients.
function gradient!(g::Vector{Float64}, m::ProductionModel, s::Series, i::Int)
    fill!(g, 0.0)
    for (k, j) in enumerate(s.inputs)
        addgradient!(g, m, j, i, s.slopes[i, k])
    end
    return g
end

# The standard error of each row's value that the sampling error of the coefficients implies.
function rowerrors(m::ProductionModel, s::Series)
    se = fill(NaN, length(s.value))
    g = zeros(length(m.coef))
    @inbounds for i in eachindex(se)
        isfinite(s.value[i]) || continue
        gradient!(g, m, s, i)
        se[i] = sqrt(max(dot(g, m.vcov, g), 0.0))
    end
    return se
end

result(m::ProductionModel, s::Series, errors::Bool) =
    errors ? (; estimate = withmissing(s.value), stderror = withmissing(rowerrors(m, s))) : withmissing(s.value)

# A share as a number, NaN unless it is positive (or zero, with `zero`).
function usable(x, zero::Bool = false)
    x isa Real || return NaN
    v = Float64(x)
    return isfinite(v) && (v > 0 || (zero && v == 0)) ? v : NaN
end

function checklength(m::ProductionModel, v::AbstractVector, name::String)
    n = length(m.omega)
    length(v) == n ||
        throw(DimensionMismatch("$name has $(length(v)) elements; the model was estimated on a table of $n rows"))
    return n
end

"""
    elasticity(m, input; stderror = false)

The output elasticity of `input`, a free input or a state, for each row of the input table.

Under a Cobb–Douglas form it is the input's coefficient. Under a translog form
(`ACF(translog = true)`) it is the derivative of log output in the log input: for labour, with
capital the other input, `β_l + 2β_ll·l + β_lk·k`. It then differs across rows, and is `missing`
where an input is missing.

With `stderror = true` the result is a named tuple of the `estimate` and its `stderror`, each a
vector.
"""
function elasticity(m::ProductionModel, input; stderror::Bool = false)
    j = inputindex(m, input)
    θ = elasticities(m, j)
    return result(m, Series(θ, [j], ones(length(θ), 1)), stderror)
end

# What revenue in row i is divided by to take out the shock the firm had not seen, exp(ε̂): ε̂ is
# the first-step residual, `resid - omega`. A BB model has no first step and nothing to take out.
correction(m::ProductionModel, i::Int) = m.dynamic === nothing ? exp(m.resid[i] - m.omega[i]) : 1.0

# The markup of each row and its derivative in the elasticity of the input.
function markupseries(m::ProductionModel, share::AbstractVector, input, corrected::Bool, materials)
    n = checklength(m, share, "share")
    materials === nothing || checklength(m, materials, "materials")
    if input === nothing
        length(m.free) == 1 || throw(ArgumentError("name the input, one of $(join(m.free, ", "))"))
        input = m.free[1]
    end
    j = freeindex(m, input)
    θ = elasticities(m, j)
    μ, slope = fill(NaN, n), fill(NaN, n, 1)
    @inbounds for i in 1:n
        s = usable(share[i])
        scale = corrected ? correction(m, i) : 1.0
        if materials === nothing
            v, d = θ[i] / (s * scale), 1 / (s * scale)
        else                                    # marginal cost is the input's part plus materials
            v = 1 / (s * scale / θ[i] + usable(materials[i], true) * scale)
            d = v^2 * s * scale / θ[i]^2
        end
        isfinite(v) && isfinite(d) && ((μ[i], slope[i]) = (v, d))
    end
    return Series(μ, [j], slope)
end

"""
    markups(m, share; input, corrected = true, materials = nothing, stderror = false)

Price over marginal cost for each row of the input table, by the method of De Loecker and
Warzynski (2012).

A firm that minimises cost uses an input it can adjust freely until the input's output elasticity
equals the markup times the input's share of revenue. The markup is therefore

    μ = θ / (share · exp(ε̂)),

with θ the [`elasticity`](@ref) of the input and ε̂ the first-step residual of `m`.

- `share`: expenditure on the input divided by the firm's revenue, a number for each row of the
  table that `m` was estimated on (for labour, the wage bill over sales). Rows where it is
  missing, zero or negative give `missing`.
- `input`: the input, one of the free inputs of `m`. It can be left out when there is only one.
  A state such as capital does not qualify: its level was set earlier and adjusts at a cost, so
  its share does not reveal the markup.
- `corrected`: remove from revenue the part of output that the firm did not anticipate when it
  chose the input, ε̂, as the authors do. Observed revenue includes that shock (and measurement
  error), and the firm's choice does not reflect it. With `corrected = false`, μ = θ / share.
- `materials`: spending on materials divided by revenue, for a model of value added. A function
  of labour and capital alone is a production function when output needs materials in fixed
  proportion. A unit of output then costs the labour that makes it and the materials that go
  into it, and the markup is (De Loecker and Scott, 2016)

      μ = 1 / (share · exp(ε̂) / θ + materials · exp(ε̂)).

  Without `materials` the formula above leaves their cost out and overstates the markup. Leave
  it out for a gross-output model, in which materials are an input like any other.
- `stderror`: also return standard errors, in a named tuple of `estimate` and `stderror`. They
  carry the sampling error of the coefficients into each markup, and take the share and ε̂ as
  given. Under Cobb–Douglas every markup has the same relative error, that of the coefficient.

Any [`prodest`](@ref) model supplies θ. The authors use [`ACF`](@ref), with a translog form in
their main results; under Cobb–Douglas every difference in markups between firms comes from the
share. A [`BB`](@ref) model has no first step and so no ε̂: its markups are θ / share whatever
`corrected` says.

Most studies take the markup from materials in a gross-output function, since labour adjusts at
a cost and its price may be the firm's to set (see [`markdowns`](@ref)):

# Example
```julia
va = prodest(data, ACF(translog = true); output = :y, free = :l, state = :k, proxy = :m, id = :id, time = :year)
μ = markups(va, data.share)

go = prodest(data, ACF(); output = :q, free = [:l, :m], state = :k, proxy = :m, id = :id, time = :year)
μ = markups(go, data.mshare; input = :m)
```
"""
markups(m::ProductionModel, share::AbstractVector; input = nothing, corrected::Bool = true, materials = nothing,
        stderror::Bool = false) = result(m, markupseries(m, share, input, corrected, materials), stderror)

"""
    markdowns(m, share, flexible_share; input, flexible, stderror = false)

The marginal revenue product of `input` over its price, for each row of the input table: the
markdown of Yeh, Macaluso and Hershbein (2022), above one where the firm holds the wage below
what a worker adds to revenue.

For any input chosen freely, the elasticity over the share of revenue equals the markup times
the input's markdown. An input bought at a price the firm takes as given has a markdown of one,
so its ratio is the markup, and dividing the two leaves

    ν = (θ / share) / (θ_flexible / flexible_share).

- `share`, `flexible_share`: spending on `input` and on `flexible`, each over revenue, for each
  row of the table. Only their ratio enters, so spending in levels does as well, and the shock
  to output that [`markups`](@ref) removes from revenue cancels.
- `input`: the input whose market the firm may have power in, such as labour.
- `flexible`: the input bought competitively, such as materials. Both are free inputs of `m`,
  which is therefore a gross-output model.
- `stderror`: also return standard errors, as in [`markups`](@ref).

A wedge of any other kind in the choice of `input` (a cost of adjusting it, say) appears in ν as
well.
"""
function markdowns(m::ProductionModel, share::AbstractVector, flexible_share::AbstractVector; input, flexible,
                   stderror::Bool = false)
    n = checklength(m, share, "share")
    checklength(m, flexible_share, "flexible_share")
    j, f = freeindex(m, input), freeindex(m, flexible)
    j == f && throw(ArgumentError("input and flexible must be different inputs"))
    θ, θf = elasticities(m, j), elasticities(m, f)
    ν, slopes = fill(NaN, n), fill(NaN, n, 2)
    @inbounds for i in 1:n
        v = (θ[i] / usable(share[i])) / (θf[i] / usable(flexible_share[i]))
        isfinite(v) || continue
        ν[i], slopes[i, 1], slopes[i, 2] = v, v / θ[i], -v / θf[i]
    end
    return result(m, Series(ν, [j, f], slopes), stderror)
end

"""
The variance of a statistic of the fitted model, clustered by firm. `own[f]` is firm f's
contribution to the statistic with the coefficients held fixed, and `g` the derivative of the
statistic in the coefficients, whose sampling error each firm contributes to through
`m.influence`. The coefficients' own part is `g'Vg` with the variance the model reports.
"""
function clustervariance(m::ProductionModel, own::Vector{Float64}, firms::Vector{Int}, g::Vector{Float64})
    G = length(firms)
    G > 1 || return NaN
    c = G / (G - 1)
    total, cross = 0.0, zeros(length(g))
    @inbounds for f in firms
        total += own[f]^2
        for k in eachindex(g)
            cross[k] += own[f] * m.influence[f, k]
        end
    end
    return max(c * total + 2 * sqrt(c) * dot(cross, g) + dot(g, m.vcov, g), 0.0)
end

# The values of `by` in order, and the rows that hold each.
function groups(by, n::Int)
    by === nothing && return [nothing], [collect(1:n)]
    length(by) == n || throw(DimensionMismatch("by has $(length(by)) elements; the table has $n rows"))
    keys = sort!(unique(skipmissing(by)))
    position = Dict(k => g for (g, k) in enumerate(keys))
    rows = [Int[] for _ in keys]
    for i in 1:n
        ismissing(by[i]) || push!(rows[position[by[i]]], i)
    end
    return keys, rows
end

"""
    aggregate_markups(m, share; weights = nothing, by = nothing, input, corrected = true,
                      materials = nothing)

The average markup, over all rows or within each value of `by`, with standard errors.

- `weights`: a weight for each row, such as sales. Without it rows count equally.
- `by`: a value for each row, such as its year; one average is reported for each.
- `input`, `corrected`, `materials`: as in [`markups`](@ref), which supplies the markups.

Returns a column table with one row for each value of `by` (its `group`), holding the number of
`rows` and `firms` and two averages. `mean` is the weighted mean, `Σwμ / Σw`. `harmonic` is the
weighted harmonic mean, `Σw / Σ(w/μ)`. With sales as weights, `mean` is the aggregate markup of
De Loecker, Eeckhout and Unger (2020). `harmonic` is then total sales over total cost, where a
firm's cost is its sales over its markup: the cost-weighted mean that Edmond, Midrigan and Xu
(2023) show to be the wedge on aggregate output. It is the lower of the two, by more the more
markups differ.

`mean_se` and `harmonic_se` are clustered by firm. They treat the firms as a sample, and carry
the sampling error of the coefficients into the averages together with its covariance with the
firms drawn, using each firm's analytic contribution to the coefficients. The first-step
residual ε̂ is taken as given. A model fitted with `vce = Bootstrap()` supplies the coefficients'
own variance from its bootstrap.

Rows without a markup or a positive weight are left out.
"""
function aggregate_markups(m::ProductionModel, share::AbstractVector; weights = nothing, by = nothing, input = nothing,
                           corrected::Bool = true, materials = nothing)
    s = markupseries(m, share, input, corrected, materials)
    μ, slope = s.value, view(s.slopes, :, 1)
    n = length(μ)
    weights === nothing || checklength(m, weights, "weights")
    w = Float64[isfinite(μ[i]) && m.firm[i] > 0 ? (weights === nothing ? 1.0 : usable(weights[i])) : NaN for i in 1:n]
    keys, members = groups(by, n)
    ng, nc = length(keys), length(m.coef)
    nrows, nfirms = zeros(Int, ng), zeros(Int, ng)
    mean, mean_se, harmonic, harmonic_se = (fill(NaN, ng) for _ in 1:4)
    own, ownh = zeros(size(m.influence, 1)), zeros(size(m.influence, 1))
    g, gm, gh = zeros(nc), zeros(nc), zeros(nc)
    for (k, rows) in enumerate(members)
        rows = filter(i -> isfinite(w[i]), rows)
        nrows[k] = length(rows)
        isempty(rows) && continue
        W = sum(w[i] for i in rows)
        D = sum(w[i] / μ[i] for i in rows)
        A = sum(w[i] * μ[i] for i in rows) / W
        H = W / D
        firms = unique(m.firm[i] for i in rows)
        fill!(gm, 0.0); fill!(gh, 0.0)
        for i in rows
            f = m.firm[i]
            own[f] += w[i] * (μ[i] - A) / W
            ownh[f] += w[i] * (1 - H / μ[i]) / D
            gradient!(g, m, s, i)
            @. gm += w[i] / W * g
            @. gh += H^2 / W * w[i] / μ[i]^2 * g
        end
        mean[k], harmonic[k], nfirms[k] = A, H, length(firms)
        mean_se[k] = sqrt(clustervariance(m, own, firms, gm))
        harmonic_se[k] = sqrt(clustervariance(m, ownh, firms, gh))
        for f in firms
            own[f] = ownh[f] = 0.0
        end
    end
    table = (; rows = nrows, firms = nfirms, mean, mean_se, harmonic, harmonic_se)
    return by === nothing ? table : merge((; group = keys), table)
end

"""
    compare_markups(m, share, other_share; inputs, by = nothing, corrected = true)

Compare the markups that two free inputs of `m` imply, `inputs = (:l, :m)` with their shares of
revenue in that order. A firm has one markup, so if both inputs are chosen freely at given
prices the two series are the same up to error in the shares. Raval (2023) finds that they are
not, in every data set he examines. Returns a named tuple with the number of `rows` and `firms`
used and two statistics, each a named tuple of `estimate`, `stderror`, `z` and `p`:

- `difference`: the mean of the log of the first markup less the log of the second, which is
  the mean log [`markdown`](@ref markdowns) of the first input. `z` tests that it is zero.
- `slope`: the coefficient of a regression of the log of the first markup on the log of the
  second, with an effect for each value of `by` (a year, an industry-year) when it is given.
  `z` tests that it is one. Raval's estimates are negative: plants that spend a larger part of
  revenue on labour spend a smaller part on materials.

Standard errors are clustered by firm and allow for the sampling error of the coefficients, as
in [`aggregate_markups`](@ref). Under Cobb–Douglas the coefficients move only the level of each
markup, so the slope depends on the shares alone.
"""
function compare_markups(m::ProductionModel, share::AbstractVector, other_share::AbstractVector; inputs, by = nothing,
                         corrected::Bool = true)
    length(inputs) == 2 || throw(ArgumentError("inputs names two free inputs, as in inputs = (:l, :m)"))
    a = markupseries(m, share, inputs[1], corrected, nothing)
    b = markupseries(m, other_share, inputs[2], corrected, nothing)
    a.inputs == b.inputs && throw(ArgumentError("inputs must name two different inputs"))
    n = length(a.value)
    keys, members = groups(by, n)
    y, x = log.(max.(a.value, 0.0)), log.(max.(b.value, 0.0))       # a markup that is not positive has no log
    ok = [isfinite(y[i]) && isfinite(x[i]) && m.firm[i] > 0 for i in 1:n]
    members = [filter(i -> ok[i], rows) for rows in members]
    rows = reduce(vcat, members)
    firms = unique(m.firm[i] for i in rows)
    N, nc = length(rows), length(m.coef)
    N > 1 || throw(ArgumentError("fewer than two rows have both markups"))
    ga, gb = zeros(nc), zeros(nc)
    own = zeros(size(m.influence, 1))

    # The mean difference in logs.
    d = sum(y[i] - x[i] for i in rows) / N
    g = zeros(nc)
    for i in rows
        own[m.firm[i]] += (y[i] - x[i] - d) / N
        gradient!(ga, m, a, i); gradient!(gb, m, b, i)
        @. g += (ga / a.value[i] - gb / b.value[i]) / N
    end
    dse = sqrt(clustervariance(m, own, firms, g))

    # The slope, within the groups of `by`.
    yd, xd = copy(y), copy(x)
    for group in members
        isempty(group) && continue
        ȳ, x̄ = sum(y[i] for i in group) / length(group), sum(x[i] for i in group) / length(group)
        for i in group
            yd[i] -= ȳ
            xd[i] -= x̄
        end
    end
    Sxx = sum(abs2(xd[i]) for i in rows)
    slope = sum(xd[i] * yd[i] for i in rows) / Sxx
    fill!(own, 0.0); fill!(g, 0.0)
    for i in rows
        own[m.firm[i]] += xd[i] * (yd[i] - slope * xd[i]) / Sxx
        gradient!(ga, m, a, i); gradient!(gb, m, b, i)
        @. g += (xd[i] * ga / a.value[i] + (yd[i] - 2 * slope * xd[i]) * gb / b.value[i]) / Sxx
    end
    sse = sqrt(clustervariance(m, own, firms, g))
    function test(estimate, se, null)       # no test where the estimate has no sampling error beyond rounding
        z = se > 1e-10 * (1 + abs(estimate)) ? (estimate - null) / se : NaN
        return (; estimate, stderror = se, z, p = 2 * normccdf(abs(z)))
    end
    return (; rows = N, firms = length(firms), difference = test(d, dse, 0.0), slope = test(slope, sse, 1.0))
end

"""
    markup_decomposition(μ, weights; id, time)

The change in the aggregate markup from each period to the next, split as De Loecker, Eeckhout
and Unger (2020) split it (after Haltiwanger, 1997). `μ` holds a markup for each row, from
[`markups`](@ref); `weights` a weight for each row, such as sales; `id` and `time` its firm and
period. With `s` a firm's share of the period's weights and `M = Σ s·μ` the aggregate,

    ΔM = Σ s(t-1)·Δμ + Σ (μ(t-1) - M(t-1))·Δs + Σ Δμ·Δs
         + Σ entrants (μ(t) - M(t-1))·s(t) - Σ exiters (μ(t-1) - M(t-1))·s(t-1),

where the first three sums run over firms present in both periods. Returns a column table with a
row for each period: its `time`, the `aggregate`, its `change` from the period before and the
four parts, which add up to the change. `within` is the first sum, the change there would have
been at last period's shares. `market_share` and `cross` are the second and third; the authors
call their sum reallocation. `net_entry` is the last line. The first period has no change, and
`missing` in those columns.

Rows without a markup, a positive weight, a firm or a period are left out. A firm counts as an
entrant in the first period it has such a row and as an exiter after the last, so a row that
lacks a markup for one year makes the firm leave and return. The period before is the one that
precedes it in the data, whatever the gap between them.
"""
function markup_decomposition(μ::AbstractVector, weights::AbstractVector; id::AbstractVector, time::AbstractVector)
    n = length(μ)
    length(weights) == n && length(id) == n && length(time) == n ||
        throw(DimensionMismatch("μ, weights, id and time must have the same length"))
    ok = [isfinite(usable(weights[i])) && μ[i] isa Real && isfinite(μ[i]) && !absent(id[i]) && !absent(time[i]) for i in 1:n]
    periods = sort!(unique(time[i] for i in 1:n if ok[i]))
    isempty(periods) && throw(ArgumentError("no row has a markup, a positive weight, a firm and a period"))
    T = length(periods)
    place = Dict(t => k for (k, t) in enumerate(periods))
    cells = [Dict{Any,Tuple{Float64,Float64}}() for _ in 1:T]       # firm => (share, markup)
    totals = zeros(T)
    for i in 1:n
        ok[i] && (totals[place[time[i]]] += weights[i])
    end
    for i in 1:n
        ok[i] || continue
        k = place[time[i]]
        haskey(cells[k], id[i]) && throw(ArgumentError("firm $(id[i]) has more than one row in period $(time[i])"))
        cells[k][id[i]] = (weights[i] / totals[k], Float64(μ[i]))
    end
    aggregate = [sum(s * v for (s, v) in values(cell)) for cell in cells]
    change, within, market_share, cross, net_entry = (Vector{Union{Missing,Float64}}(missing, T) for _ in 1:5)
    for k in 2:T
        before, now, M = cells[k-1], cells[k], aggregate[k-1]
        parts = zeros(4)
        for (firm, (s, v)) in now
            if haskey(before, firm)
                s0, v0 = before[firm]
                parts[1] += s0 * (v - v0)
                parts[2] += (v0 - M) * (s - s0)
                parts[3] += (v - v0) * (s - s0)
            else
                parts[4] += (v - M) * s
            end
        end
        for (firm, (s0, v0)) in before
            haskey(now, firm) || (parts[4] -= (v0 - M) * s0)
        end
        change[k] = aggregate[k] - M
        within[k], market_share[k], cross[k], net_entry[k] = parts
    end
    return (; time = periods, aggregate, change, within, market_share, cross, net_entry)
end
