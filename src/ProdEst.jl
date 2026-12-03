"""
    ProdEst

Production function and productivity estimation from firm panels. [`prodest`](@ref) fits the
proxy-variable estimators of Olley and Pakes (1996), [`OP`](@ref), of Levinsohn and Petrin (2003),
[`LP`](@ref), and of Ackerberg, Caves and Frazer (2015), [`ACF`](@ref), and the dynamic panel estimator of Blundell and Bond (2000), [`BB`](@ref), with
analytic standard errors clustered by firm ([`Cluster`](@ref)) or a bootstrap over firms
([`Bootstrap`](@ref)); [`productivity`](@ref) returns firm-level productivity, and
[`markups`](@ref) the markups of De Loecker and Warzynski (2012), from which
[`aggregate_markups`](@ref), [`markup_decomposition`](@ref), [`markdowns`](@ref) and
[`compare_markups`](@ref) follow.
"""
module ProdEst

using LinearAlgebra
using LinearAlgebra: BLAS
using Printf: @printf, @sprintf
using Random: Xoshiro
using StatsAPI
using StatsAPI: coef, vcov, stderror, coefnames, confint, coeftable, nobs, responsename, residuals
using StatsBase: CoefTable
using StatsFuns: normcdf, normccdf, normpdf, normlogcdf, normlogpdf, norminvcdf, logistic, logit, log1pexp, chisqccdf
using Tables
using PrecompileTools: @compile_workload, @setup_workload

export prodest, OP, LP, ACF, BB, Cluster, Bootstrap, ProductionModel, productivity, returns_to_scale, moment_roots,
       elasticity, markups, markdowns, aggregate_markups, compare_markups, markup_decomposition, unrestricted,
       diagnostics, simulate_panel
export coef, vcov, stderror, coefnames, confint, coeftable, nobs, responsename, residuals

include("panel.jl")
include("linalg.jl")
include("basis.jl")
include("binary.jl")
include("markov.jl")
include("methods.jl")
include("estimate.jl")
include("vce.jl")
include("dynamic.jl")
include("model.jl")
include("markups.jl")
include("api.jl")
include("simulate.jl")

@setup_workload begin
    data = simulate_panel(firms = 120, periods = 6, seed = 1, exit = true, age = true, βa = -0.01, missing_proxy = 0.05)
    data = merge(data, (; trend = Float64.(data.year)))
    labelled = merge(data, (; id = string.(data.id), year = Float64.(data.year)))
    vars = (; output = :y, free = :l, proxy = :i, id = :id, time = :year)
    gross = simulate_panel(firms = 150, periods = 6, seed = 1, βl = 0.3, βk = 0.2, βm = 0.5, σm = 0.3, ρl = 0.5)
    @compile_workload begin
        # One and two state variables, with and without the correction for attrition,
        # for integer and for string firm identifiers.
        for d in (data, labelled), state in (:k, [:k, :age])
            m = prodest(d, OP(); vars..., state)
            sprint(show, MIME"text/plain"(), m)
            productivity(m); residuals(m); returns_to_scale(m)
            prodest(d, OP(); vars..., state, exit = :exit)
            prodest(d, OP(attrition = true, link = :logit); vars..., state, controls = :trend)
        end
        # The bootstrap, the specifications of the Stata commands, and materials as the proxy.
        prodest(data, OP(); vars..., state = [:k, :age], exit = :exit, vce = Bootstrap(reps = 4))
        prodest(data, OP(:opreg); vars..., state = :k, exit = :exit)
        prodest(data, OP(:prodest); vars..., state = [:k, :age], vce = Bootstrap(reps = 4))
        for d in (data, labelled), state in (:k, [:k, :age])
            m = prodest(d, LP(); vars..., proxy = :m, state)
            sprint(show, MIME"text/plain"(), m)
            prodest(d, LP(); vars..., proxy = :m, state, exit = :exit)
        end
        prodest(data, LP(); vars..., proxy = :m, state = :k, vce = Bootstrap(reps = 4))
        for d in (data, labelled), state in (:k, [:k, :age])
            m = prodest(d, ACF(); vars..., proxy = :m, state)
            sprint(show, MIME"text/plain"(), m)
            moment_roots(m)
            prodest(d, ACF(degree = 2, innovation = :output); vars..., proxy = :m, state, exit = :exit)
        end
        prodest(data, ACF(:acfest); vars..., proxy = :m, state = :k, vce = Bootstrap(reps = 4))
        # Gross output, with materials an input as well as the proxy, and what follows from the shares.
        m = prodest(gross, ACF(); vars..., free = [:l, :m], proxy = [:m, :pm], state = :k)
        markups(m, gross.mshare; input = :m, stderror = true)
        markups(m, gross.share; input = :l, materials = gross.mshare)
        markdowns(m, gross.share, gross.mshare; input = :l, flexible = :m, stderror = true)
        aggregate_markups(m, gross.mshare; input = :m, by = gross.year)
        aggregate_markups(m, gross.mshare; input = :m, weights = gross.share)
        compare_markups(m, gross.share, gross.mshare; inputs = (:l, :m), by = gross.year)
        markup_decomposition(markups(m, gross.mshare; input = :m), gross.share; id = gross.id, time = gross.year)
        elasticity(m, :m; stderror = true)
        # Lags as instruments: one step and two, for integer and for string firm identifiers.
        dynamic = (; output = :y, free = :l, state = :k, id = :id, time = :year)
        for d in (data, labelled), method in (BB(), BB(twostep = true, collapse = true))
            m = prodest(d, method; dynamic...)
            sprint(show, MIME"text/plain"(), m)
            sprint(show, MIME"text/plain"(), unrestricted(m))
            productivity(m); diagnostics(m); returns_to_scale(m)
        end
        prodest(data, BB(lag = 2); dynamic..., vce = Bootstrap(reps = 4))
    end
end

end
