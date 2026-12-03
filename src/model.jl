# The fitted model and the usual accessors.

"""
    DynamicEquation

The first step of a [`BB`](@ref) model, as [`unrestricted`](@ref) returns it: the dynamic
equation with a free coefficient on every input, on every lagged input and on lagged output,
then the period effects and the constant. `coef`, `vcov`, `stderror`, `confint`, `coeftable` and
`nobs` apply.
"""
struct DynamicEquation <: StatsAPI.RegressionModel
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    coefnames::Vector{String}
    responsename::String
    nobs::Int                       # rows of the levels equations
    ninstruments::Int               # instruments, less those that are linear combinations of others
    tests::NamedTuple
end

"""
    ProductionModel

A fitted production function. `coef`, `vcov`, `stderror`, `confint`, `coeftable` and `nobs`
apply; [`productivity`](@ref), `residuals`, [`elasticity`](@ref), [`markups`](@ref) and
[`markdowns`](@ref) return firm-level series aligned with the rows of the input table, and
[`returns_to_scale`](@ref) sums the input elasticities. For a [`BB`](@ref) model [`unrestricted`](@ref) returns the dynamic
equation and [`diagnostics`](@ref) its specification tests.
"""
struct ProductionModel{M<:Method,V<:VarianceEstimator} <: StatsAPI.RegressionModel
    method::M
    vce::V
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    coefnames::Vector{String}
    responsename::String
    free::Vector{Symbol}
    state::Vector{Symbol}
    controls::Vector{Symbol}
    proxy::Vector{Symbol}
    attrition::Bool
    nobs::Int                       # rows in the first step
    nexit::Int                      # rows in the exit equation
    npairs::Int                     # consecutive firm-years in the last step
    nfirms::Int
    failed::Int                     # bootstrap replications that did not converge
    criterion::Float64
    omega::Vector{Float64}          # input-row order, NaN where undefined
    resid::Vector{Float64}
    firststage::Vector{Float64}
    exitcoef::Vector{Float64}
    markovcoef::Vector{Float64}
    roots::Vector{Vector{Float64}}  # roots of the moment conditions; empty under least squares
    responses::Vector{Vector{Float64}}
    chosen::Int
    inputs::Matrix{Float64}         # free inputs and states by input row, kept by a translog model
    dynamic::Union{Nothing,DynamicEquation}     # the first step of a BB model
    firm::Vector{Int}               # the firm of each input row, 0 for a row without a firm or a period
    influence::Matrix{Float64}      # each firm's contribution to the coefficients: analytic vcov = Ψ'Ψ
end

const Estimates = Union{ProductionModel,DynamicEquation}

StatsAPI.coef(m::Estimates) = m.coef
StatsAPI.vcov(m::Estimates) = m.vcov
StatsAPI.stderror(m::Estimates) = sqrt.(diag(m.vcov))
StatsAPI.coefnames(m::Estimates) = m.coefnames
StatsAPI.responsename(m::Estimates) = m.responsename
StatsAPI.nobs(m::Estimates) = m.nobs

function StatsAPI.confint(m::Estimates; level::Real = 0.95)
    z = norminvcdf(1 - (1 - level) / 2)
    se = stderror(m)
    return hcat(m.coef .- z .* se, m.coef .+ z .* se)
end

function StatsAPI.coeftable(m::Estimates; level::Real = 0.95)
    se = stderror(m)
    z = m.coef ./ se
    ci = confint(m; level)
    pct = isinteger(100level) ? Int(100level) : 100level
    return CoefTable(hcat(m.coef, se, z, 2 .* normccdf.(abs.(z)), ci),
                     ["Estimate", "Std. Error", "z", "Pr(>|z|)", "Lower $pct%", "Upper $pct%"], m.coefnames, 4, 3)
end

withmissing(v::Vector{Float64}) = Union{Missing,Float64}[isnan(x) ? missing : x for x in v]

"""
    productivity(m)

Log productivity ω̂ = φ̂ - s'β̂ₛ for each row of the input table: the fitted control function less
the contribution of the state variables (and, for [`ACF`](@ref), of the free inputs). It includes the constant of the production function and
excludes the shock to output that the firm did not anticipate. `missing` where the proxy, a state
or a control is missing.

A [`BB`](@ref) model has no first step to separate that shock, or measurement error, from
productivity. Its productivity is output less the contribution of the inputs, `y - x'β̂`, the same
series as `residuals`: the period effect, the firm effect, the persistent shock and the
measurement error together.
"""
productivity(m::ProductionModel) = withmissing(m.omega)

"""
    residuals(m)

Output less the estimated contribution of the inputs and controls, y - x'β̂, for each row of the
input table. Unlike [`productivity`](@ref) it is defined where the proxy is missing, and it
includes the unanticipated shock to output.
"""
StatsAPI.residuals(m::ProductionModel) = withmissing(m.resid)

"""
    returns_to_scale(m; inputs = [free; state])

The sum of the output elasticities of `inputs` and its standard error. Pass `inputs` when a state
variable is not a factor of production (age, for one).

Under a translog form the elasticities vary across rows. The estimate is then their sum at the
mean of each input, over the rows where every input is observed, and the standard error takes
those means as given.
"""
function returns_to_scale(m::ProductionModel; inputs = vcat(m.free, m.state))
    r = zeros(length(m.coef))
    for input in symbols(inputs)
        r .+= meangradient(m, inputindex(m, input))
    end
    return (; estimate = dot(r, m.coef), stderror = sqrt(dot(r, m.vcov, r)))
end

"""
    moment_roots(m)

The roots of the moment conditions that the search found for an [`ACF`](@ref) model, one named
tuple each: `coef`, the coefficients on the free inputs, the states and any translog terms; `response`, the
correlation of the innovation in productivity with each free input; and `selected`, whether it is
the root reported. A negative `response` marks a root at which "productivity" is the shock to the
firm's demand for that input. Empty for [`OP`](@ref) and [`LP`](@ref), whose last step minimises
a criterion.
"""
moment_roots(m::ProductionModel) =
    [(; coef = m.roots[k], response = m.responses[k], selected = k == m.chosen) for k in eachindex(m.roots)]

needsdynamic(m::ProductionModel) =
    m.dynamic === nothing ? throw(ArgumentError("defined for BB models; this one is $(methodname(m.method))")) : m.dynamic

"""
    unrestricted(m)

The first step of a [`BB`](@ref) model: the dynamic equation before the common factor
restrictions are imposed, as a [`DynamicEquation`](@ref). Its coefficients are those on the
inputs, on their lags (`l(t-1)`) and on lagged output, then the period effects and the constant.
`coeftable(unrestricted(m))` sets them out with their standard errors.
"""
unrestricted(m::ProductionModel) = needsdynamic(m)

"""
    diagnostics(m)

The specification tests of a [`BB`](@ref) model, a named tuple of named tuples with a
`statistic` and its p-value `p` (and `df` for a chi-squared test):

- `common_factor`: the minimum-distance test of the common factor restrictions, one for each
  input. A rejection says the dynamic equation is not a production function with first-order
  autoregressive productivity.
- `m1`, `m2`: the tests of Arellano and Bond (1991) for first- and second-order serial correlation
  in the differenced residuals, standard normal under the null. First-order correlation is
  expected. Second-order correlation rules out instruments dated `t - 2`; it is what measurement
  error produces, and `lag = 3` allows for it.
- `hansen`: Hansen's test of the overidentifying restrictions, the criterion of the two-step
  estimator. It is weak when the instruments are many.
- `sargan`: Sargan's test, the criterion of the one-step estimator scaled by the error variance.
  Many instruments do not weaken it, but it assumes homoskedastic errors.
- `levels`: the difference between Hansen's test and the same test without the lagged
  differences that instrument the levels equations. It tests the assumption that distinguishes
  this estimator from GMM on first differences alone.

A test of constant returns to scale follows from [`returns_to_scale`](@ref).
"""
diagnostics(m::ProductionModel) = needsdynamic(m).tests

vcename(::Cluster) = "analytic, clustered by firm"
vcename(v::Bootstrap) = "bootstrap over firms, $(v.reps) replications"

chisquared(t) = @sprintf("χ²(%d) = %.2f, p = %.3f", t.df, t.statistic, t.p)

function Base.show(io::IO, ::MIME"text/plain", m::ProductionModel{BB})
    d, lag, deepest = m.dynamic, m.method.lag, m.method.maxlag
    span(first) = deepest == 0 ? "t-$first and earlier" : "t-$first to t-$deepest"
    dated = allequal(lag) ? span(lag[1]) :
            "$(span(lag[1])) for output, $(span(lag[2])) for free inputs, $(span(lag[3])) for states"
    @printf(io, "%s production function\n", methodname(m.method))
    @printf(io, "  Output: %-22s Rows, levels equations:      %d\n", m.responsename, m.nobs)
    @printf(io, "  Firms:  %-22d Rows, differenced equations: %d\n", m.nfirms, m.npairs)
    println(io, "  Instruments: ", d.ninstruments, m.method.collapse ? ", collapsed" : "", "; levels dated ", dated)
    println(io, "  Standard errors: ", m.method.twostep ? "two-step, " : "one-step, ", vcename(m.vce),
            m.failed > 0 ? " ($(m.failed) failed)" : "")
    t = d.tests
    println(io, "  Common factor restrictions: ", chisquared(t.common_factor))
    @printf(io, "  Serial correlation in differences: order 1 z = %.2f, p = %.3f; order 2 z = %.2f, p = %.3f\n",
            t.m1.statistic, t.m1.p, t.m2.statistic, t.m2.p)
    println(io, "  Overidentification: Hansen ", chisquared(t.hansen),
            isfinite(t.levels.statistic) ? "; levels instruments " * chisquared(t.levels) : "")
    println(io)
    show(io, MIME"text/plain"(), coeftable(m))
end

function Base.show(io::IO, ::MIME"text/plain", d::DynamicEquation)
    println(io, "Dynamic equation for ", d.responsename, ", before the common factor restrictions")
    println(io, "  Rows, levels equations: ", d.nobs, "    Instruments: ", d.ninstruments)
    println(io)
    show(io, MIME"text/plain"(), coeftable(d))
end

function Base.show(io::IO, ::MIME"text/plain", m::ProductionModel)
    @printf(io, "%s production function\n", methodname(m.method))
    @printf(io, "  Output: %-22s Rows, first step:   %d\n", m.responsename, m.nobs)
    @printf(io, "  Proxy:  %-22s Rows, last step:    %d\n", join(m.proxy, ", "), m.npairs)
    @printf(io, "  Firms:  %-22d Attrition:          %s\n", m.nfirms,
            m.attrition ? "$(m.method.link), $(m.nexit) rows" : "not corrected")
    println(io, "  Standard errors: ", vcename(m.vce),
            m.failed > 0 ? " ($(m.failed) failed)" : "")
    length(m.roots) > 1 &&
        println(io, "  Moment conditions: ", length(m.roots), " roots found; see moment_roots")
    if istranslog(m.method)
        means = (dot(meangradient(m, j), m.coef) for j in 1:length(m.free)+length(m.state))
        println(io, "  Mean elasticities: ", join((@sprintf("%s %.4f", n, θ) for (n, θ) in zip(m.coefnames, means)), ", "))
    end
    println(io)
    show(io, MIME"text/plain"(), coeftable(m))
end

Base.show(io::IO, m::ProductionModel) =
    print(io, methodname(m.method), " production function: ",
          join(("$n = $(round(b; sigdigits = 4))" for (n, b) in zip(m.coefnames, m.coef)), ", "))
