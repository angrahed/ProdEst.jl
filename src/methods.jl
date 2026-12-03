# The estimators and their options.

abstract type Method end

"""
What the three steps need to know, whichever estimator asks. `objective` is the criterion of the
last step: least squares (`:nls`, `:lp`), or moment conditions on the innovation in productivity
(`:gmm`) or on that innovation plus the shock to output (`:gmmy`). Under the moment conditions
the free inputs enter the control function and their coefficients come from the last step.
"""
struct Spec
    degree::Int
    markov_degree::Int
    attrition::Union{Nothing,Bool}
    link::Symbol
    timing::Symbol
    objective::Symbol
    restrict::Bool
    lagfirst::Bool          # the first step uses only rows with a previous period
    start::Vector{Float64}  # where the search for a root of the moment conditions begins; empty for the default
    translog::Bool          # squares and products of the inputs enter the production function
    instruments::Symbol     # instruments for the translog terms: :products or :prodest
end

usesmoments(s::Spec) = s.objective === :gmm || s.objective === :gmmy

function validated(degree::Int, markov_degree::Int, attrition::Union{Nothing,Bool}, link::Symbol, timing::Symbol,
                   objective::Symbol, restrict::Union{Nothing,Bool})
    checkseries(degree, markov_degree, link, timing)
    objective in (:nls, :lp) || throw(ArgumentError("objective must be :nls or :lp"))
    objective === :lp && restrict === false &&
        throw(ArgumentError("objective = :lp needs restrict = true: it uses the first-step fit in both periods"))
    return Spec(degree, markov_degree, attrition, link, timing, objective, something(restrict, objective === :lp), false,
                Float64[], false, :products)
end

function checkseries(degree::Int, markov_degree::Int, link::Symbol, timing::Symbol)
    1 <= degree <= 8 || throw(ArgumentError("degree must be between 1 and 8"))
    1 <= markov_degree <= 8 || throw(ArgumentError("markov_degree must be between 1 and 8"))
    link in (:probit, :logit) || throw(ArgumentError("link must be :probit or :logit"))
    timing in (:current, :lagged) || throw(ArgumentError("timing must be :current or :lagged"))
    return nothing
end

"""
    OP(; degree = 3, markov_degree = 3, attrition = nothing, link = :probit,
         timing = :current, objective = :nls, restrict = false)
    OP(:opreg; ...)
    OP(:prodest; ...)

The estimator of Olley and Pakes (1996), with investment as the proxy for productivity.

- `degree`: degree of the polynomial in the proxy and the state variables that stands in for the
  control function, in the first step and in the exit equation.
- `markov_degree`: degree of the polynomial in lagged productivity (and the exit propensity) that
  stands in for expected productivity.
- `attrition`: correct for selection through exit. By default the correction is made when
  `prodest` is given an `exit` column. With `attrition = true` and no column, a firm is taken to
  exit after its last row unless that row falls in the panel's final period.
- `link`: `:probit` or `:logit`, for the exit equation.
- `timing`: `:current` relates exit after period t to the state in t, which is the propensity the
  model calls for when `exit` marks a firm's last period; rows in the panel's final period are
  left out of the exit equation, because survival beyond the panel is not observed. `:lagged`
  relates `exit` in t to the state in t-1, as Stata's `opreg` and `prodest` do.
- `objective`: the criterion of the last step. `:nls` is non-linear least squares of output, net
  of the free inputs, on the states and the series in lagged productivity. `:lp` is the criterion
  of Levinsohn and Petrin (2003), which Stata's `prodest` also uses for this estimator: the series
  is fitted to current productivity, and the residual is measured on output.
- `restrict`: use in the last step only rows that also enter the first, as the Stata commands do
  and as `objective = :lp` requires. The default for `:nls` keeps rows with a missing proxy,
  which avoids selecting on current investment.

`OP(:opreg)` and `OP(:prodest)` set these options to reproduce the two Stata commands; further
keywords override the preset.
"""
struct OP <: Method
    degree::Int
    markov_degree::Int
    attrition::Union{Nothing,Bool}
    link::Symbol
    timing::Symbol
    objective::Symbol
    restrict::Bool
end

"""
    LP(; degree = 3, markov_degree = 3, attrition = nothing, link = :probit,
         timing = :current, objective = :lp)
    LP(:levpet; ...)
    LP(:prodest; ...)

The estimator of Levinsohn and Petrin (2003) for a value-added production function, with an
intermediate input (materials, electricity, fuel) as the proxy for productivity. Firms that
invest nothing drop out of [`OP`](@ref); nearly all firms buy intermediate inputs.

The options are those of [`OP`](@ref). The last step defaults to the authors' criterion,
`objective = :lp`: for candidate state coefficients, productivity is the fitted control function
less the contribution of the states; a polynomial in its lag is fitted to it; and the coefficients
minimise the squared difference between output, net of the free inputs and the states, and that
fit. `prodest` accepts one proxy or several.

`LP(:levpet)` and `LP(:prodest)` reproduce Stata's `levpet` (its default, value-added form) and
`prodest, method(lp) valueadded`. Without a correction for attrition both equal `LP()`; they
differ from each other in the exit equation, which `levpet` lacks.

The proxy has no coefficient here. For a gross-output function, in which the intermediate input
is an input like the others, use [`ACF`](@ref) and name it among the free inputs as well; the
form of `levpet, revenue`, which estimates the proxy's coefficient with the states', is not
implemented.
"""
struct LP <: Method
    degree::Int
    markov_degree::Int
    attrition::Union{Nothing,Bool}
    link::Symbol
    timing::Symbol
    objective::Symbol
    restrict::Bool
end

for (T, objective) in ((:OP, :(:nls)), (:LP, :(:lp)))
    @eval begin
        function $T(; degree = 3, markov_degree = 3, attrition = nothing, link = :probit, timing = :current,
                    objective = $objective, restrict = nothing)
            s = validated(degree, markov_degree, attrition, link, timing, objective, restrict)
            return $T(s.degree, s.markov_degree, s.attrition, s.link, s.timing, s.objective, s.restrict)
        end
        Spec(m::$T) = Spec(m.degree, m.markov_degree, m.attrition, m.link, m.timing, m.objective, m.restrict, false,
                           Float64[], false, :products)
    end
end

function OP(preset::Symbol; kwargs...)
    defaults = if preset === :opreg
        (; degree = 2, markov_degree = 2, attrition = true, link = :probit, timing = :lagged, objective = :nls,
           restrict = true)
    elseif preset === :prodest
        (; attrition = false, link = :logit, timing = :lagged, objective = :lp)
    else
        throw(ArgumentError("unknown preset :$preset; use :opreg or :prodest"))
    end
    return OP(; merge(defaults, kwargs)...)
end

function LP(preset::Symbol; kwargs...)
    defaults = if preset === :levpet
        (; attrition = false)
    elseif preset === :prodest
        (; attrition = false, link = :logit, timing = :lagged)
    else
        throw(ArgumentError("unknown preset :$preset; use :levpet or :prodest"))
    end
    return LP(; merge(defaults, kwargs)...)
end

"""
    ACF(; degree = 3, markov_degree = 3, translog = false, attrition = nothing, link = :probit,
          timing = :current, innovation = :productivity, lagfirst = false, start = nothing)
    ACF(:prodest; ...)
    ACF(:acfest; ...)

The estimator of Ackerberg, Caves and Frazer (2015), for value added or for gross output.

In [`OP`](@ref) and [`LP`](@ref) the coefficient on a free input comes from the first step, which
needs the input to vary independently of the proxy and the states. When labour is chosen with
knowledge of productivity it is itself a function of them, and that variation may not exist. Here
the free inputs enter the control function, so the first step only separates expected output
from the shock to output, and every coefficient comes from the last step:

1. Regress output on a polynomial of degree `degree` in the free inputs, the states and the
   proxy (and on any controls). The fit is expected output, Φ̂.
2. For candidate coefficients β, productivity is ω(β) = Φ̂ - x'β. Regress it on a polynomial of
   degree `markov_degree` in its own lag (and in the exit propensity under `attrition`); the
   residual is the innovation in productivity, ξ(β).
3. Choose β so that ξ(β) is uncorrelated with the states and with the lagged free inputs: one
   moment condition for each coefficient.

The proxy is an intermediate input or investment, as in `prodest(table, ACF(); proxy = :m, ...)`.

A proxy that is also named among the free inputs has a coefficient of its own, which makes the
function one of gross output: `prodest(table, ACF(); output = :q, free = [:l, :m], state = :k,
proxy = :m, ...)`. It enters the polynomial of step 1 once, and its lag is its instrument in
step 3. That instrument has something to work with only if the input varies for a reason of its
own, apart from productivity and the other inputs, that lasts from one period to the next: a
price that differs between firms, say. The estimator assumes at the same time that the proxy
reveals productivity given everything else in the polynomial, so whatever moves the input must
be in the polynomial too, as a second proxy (`proxy = [:m, :pm]`). Without such a variable the
coefficient is not identified (Ackerberg, Caves and Frazer, 2015; Gandhi, Navarro
and Rivers, 2020); with one that the polynomial leaves out, the estimate is biased. Investment
as the proxy avoids the second problem: `free = [:l, :m], proxy = :i`.

The moment conditions usually have several roots. One of them makes "productivity" the shock to
the firm's labour demand (its wage, say), with a labour coefficient near one and a capital
coefficient near zero. The search starts from several multiples of the OLS coefficients and
collects the roots it reaches; [`moment_roots`](@ref) lists them. The estimate is the root
closest to OLS among those at which no free input falls when productivity rises unexpectedly,
which the labour-shock root violates.

- `translog`: add the squares and products of the inputs (free inputs and states) to the
  production function, as De Loecker and Warzynski (2012) do. The output elasticity of an input
  then varies across firms and years; see [`elasticity`](@ref). The instrument for each added
  term is the same term with the free inputs lagged: for labour and capital, l(t-1)², l(t-1)·k(t)
  and k(t)². The search also starts from each root of the Cobb–Douglas moment conditions. With
  three inputs there are nine coefficients, and on simulated gross-output panels the search
  often ends at the wrong root; compare the mean elasticities with the Cobb–Douglas estimates.
- `innovation`: `:productivity` puts the moment conditions on ξ, as the authors do. `:output`
  puts them on ξ plus the shock to output, replacing Φ̂ by output in step 2, as Stata's `acfest`
  does.
- `lagfirst`: estimate the first step only on rows whose previous period is observed, as
  `acfest` does.
- `start`: coefficients at which to start a single search, in the order of `coefnames` (the free
  inputs, the states, then any translog terms). The root reached from there is reported,
  whatever its properties.
- `degree`, `markov_degree`, `attrition`, `link`, `timing`: as in [`OP`](@ref).

`ACF(:prodest)` reproduces `prodest, acf valueadded` and `ACF(:acfest)` reproduces
`acfest, va nodum`. `ACF(:prodest; translog = true)` uses the instruments of `prodest, acf
translog`, which differ from the ones above: l(t-1)², l(t-1)²·k(t) and k(t-1)², defined for one
free input and one state.
"""
struct ACF <: Method
    degree::Int
    markov_degree::Int
    attrition::Union{Nothing,Bool}
    link::Symbol
    timing::Symbol
    innovation::Symbol
    lagfirst::Bool
    start::Vector{Float64}
    translog::Bool
    instruments::Symbol
    function ACF(degree::Int, markov_degree::Int, attrition::Union{Nothing,Bool}, link::Symbol, timing::Symbol,
                 innovation::Symbol, lagfirst::Bool, start::Vector{Float64}, translog::Bool, instruments::Symbol)
        checkseries(degree, markov_degree, link, timing)
        innovation in (:productivity, :output) ||
            throw(ArgumentError("innovation must be :productivity or :output"))
        instruments in (:products, :prodest) || throw(ArgumentError("instruments must be :products or :prodest"))
        all(isfinite, start) || throw(ArgumentError("start must be finite"))
        return new(degree, markov_degree, attrition, link, timing, innovation, lagfirst, start, translog, instruments)
    end
end

ACF(; degree = 3, markov_degree = 3, translog = false, attrition = nothing, link = :probit, timing = :current,
      innovation = :productivity, lagfirst = false, start = nothing, instruments = :products) =
    ACF(degree, markov_degree, attrition, link, timing, innovation, lagfirst,
        start === nothing ? Float64[] : collect(Float64, start), translog, instruments)

function ACF(preset::Symbol; kwargs...)
    defaults = if preset === :prodest
        (; attrition = false, link = :logit, timing = :lagged, instruments = :prodest)
    elseif preset === :acfest
        (; attrition = false, innovation = :output, lagfirst = true)
    else
        throw(ArgumentError("unknown preset :$preset; use :prodest or :acfest"))
    end
    return ACF(; merge(defaults, kwargs)...)
end

Spec(m::ACF) = Spec(m.degree, m.markov_degree, m.attrition, m.link, m.timing,
                    m.innovation === :productivity ? :gmm : :gmmy, true, m.lagfirst, m.start, m.translog, m.instruments)

"""
    BB(; lag = 3, maxlag = nothing, collapse = false, twostep = false, weights = :joint,
         timeeffects = true)

The estimator of Blundell and Bond (2000): system GMM on the dynamic form of the production
function. It uses no proxy for productivity, and allows a firm effect that [`OP`](@ref),
[`LP`](@ref) and [`ACF`](@ref) rule out.

Log output is `y = x'β + γ(t) + α + v + m`: a period effect γ, a firm effect α that may be
correlated with the inputs, productivity `v = ρ·v(t-1) + e`, and measurement error `m`.
Subtracting ρ times the previous period leaves an error that is the firm effect plus a term the
past does not predict:

    y = x'β - ρ·x(t-1)'β + ρ·y(t-1) + γ*(t) + (1 - ρ)·α + w,    w = e + m - ρ·m(t-1).

Estimation takes two steps.

1. Estimate that equation with a free coefficient on every input, every lagged input and lagged
   output, by the generalised method of moments. The equation in first differences is free of α,
   and its instruments are the levels of output and the inputs dated `t - lag` and earlier. The
   equation in levels keeps α, and its instruments are their first differences dated
   `t - lag + 1`, which are uncorrelated with α once a firm is old enough for its starting point
   not to matter. Period effects instrument themselves in the levels equations.
2. Impose the common factor restrictions, that the coefficient on each lagged input is minus ρ
   times the coefficient on the input, by minimum distance: (β, ρ) bring (β, -ρβ, ρ) as close to
   the estimates of step 1 as their variance allows.

`prodest(table, BB(); output, free, state, id, time)` takes the free inputs and the states as
`x` and needs no `proxy`. `coef` returns β followed by ρ. [`unrestricted`](@ref) returns step 1 and
[`diagnostics`](@ref) the specification tests; [`productivity`](@ref) is `y - x'β̂`.

- `lag`: the most recent lag used as an instrument. `lag = 2` suits variables measured
  without error. `lag = 3`, the default and the specification Blundell and Bond prefer, allows for
  measurement error, which makes `w` a first-order moving average. A named tuple sets the lag by
  kind of variable: `lag = (output = 3, free = 2, state = 1)` is the timing the proxy-variable
  estimators assume, in which only output is mismeasured, a free input responds to `e` and a
  state was fixed before `e` was known.
- `maxlag`: the deepest lag used in the differenced equations; by default every lag the panel has.
- `collapse`: one instrument for each variable and lag, where the default has one for each
  variable, lag and period. The number of instruments then grows with the length of the panel,
  not with its square (Roodman, 2009b).
- `twostep`: the two-step estimator, whose weight matrix comes from the residuals of the first
  step, with the correction of Windmeijer (2005) to its standard errors. The default is the
  one-step estimator, which Blundell and Bond report.
- `weights`: the weight matrix of the first step, the inverse of the sum over firms of `Z'HZ`.
  `:identity` sets `H = I`. `:separate` takes the errors in levels to be uncorrelated with a
  common variance, which gives the differenced equations 2 on the diagonal of `H` and -1 beside
  it, and treats the two sets of equations as unrelated. `:joint`, the default, also fills in the
  covariances between a differenced equation and the two levels equations it is made of. They
  are `h(1)`, `h(2)` and `h(3)` of Stata's `xtabond2`.
- `timeeffects`: put a dummy for each period in the equation.

Standard errors are clustered by firm; the variance of step 1 is carried into (β, ρ).

`BB()` on output `y`, labour `l` and capital `k` gives the first step of Stata's
`xtabond2 y L.y l L.l k L.k yr*, gmm(y l k, lag(3 .)) iv(yr*, eq(level)) robust`, where `yr*` are
year dummies.

Controls other than period effects, a correction for attrition and a translog form are not
implemented.
"""
struct BB <: Method
    lag::NTuple{3,Int}      # most recent lag used as an instrument: output, free inputs, states
    maxlag::Int             # deepest lag in the differenced equations; 0 for every lag
    collapse::Bool
    twostep::Bool
    weights::Symbol
    timeeffects::Bool
    function BB(lag::NTuple{3,Int}, maxlag::Int, collapse::Bool, twostep::Bool, weights::Symbol, timeeffects::Bool)
        lag[1] >= 2 || throw(ArgumentError("the lag for output must be at least 2: output a period back is in the equation's error"))
        all(>=(1), lag) || throw(ArgumentError("lag must be at least 1"))
        maxlag == 0 || maxlag >= maximum(lag) || throw(ArgumentError("maxlag must be at least lag"))
        weights in (:joint, :separate, :identity) ||
            throw(ArgumentError("weights must be :joint, :separate or :identity"))
        return new(lag, maxlag, collapse, twostep, weights, timeeffects)
    end
end

function BB(; lag = 3, maxlag = nothing, collapse::Bool = false, twostep::Bool = false, weights::Symbol = :joint,
            timeeffects::Bool = true)
    lags = if lag isa Integer
        (Int(lag), Int(lag), Int(lag))
    elseif lag isa NamedTuple && issubset(keys(lag), (:output, :free, :state))
        full = merge((; output = 3, free = 3, state = 3), lag)
        (Int(full.output), Int(full.free), Int(full.state))
    else
        throw(ArgumentError("lag must be an integer or a named tuple with the keys output, free and state"))
    end
    return BB(lags, maxlag === nothing ? 0 : Int(maxlag), collapse, twostep, weights, timeeffects)
end

istranslog(::Method) = false
istranslog(m::ACF) = m.translog

methodname(::OP) = "Olley–Pakes"
methodname(::LP) = "Levinsohn–Petrin"
methodname(::ACF) = "Ackerberg–Caves–Frazer"
methodname(::BB) = "Blundell–Bond"
